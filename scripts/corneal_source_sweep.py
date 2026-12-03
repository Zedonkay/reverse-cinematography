"""Train single-portrait estimators on a controlled POLAR source-width and fill sweep."""

import argparse
from pathlib import Path

import numpy as np
from scipy.spatial import SphericalVoronoi
import torch
from torch import nn
from torch.nn import functional as F

from reverse_cinematography.io import file_hash, product, read_json, workspace_lock, write_json
from reverse_cinematography.metrics import match
from reverse_cinematography.sphere import RGB, angular, unit, xyz
from scripts import cornea_tasks_data as eyes
from scripts.lighting_ambiguity_physics import model_for, template_kernel
from scripts.lighting_ambiguity_trials import eye_maps
from scripts.paper_scale_lightmatch_data import partition
from scripts.polar_calibration_audit import robust_rotation, target, trace

DATA = Path("/data/ishayu/datasets")
PORTRAITS = DATA / "reverse-cinematography-localized-source-full/portraits"
PANORAMAS = DATA / "reverse-cinematography-paper-scale/panoramas"
RIG = DATA / "reverse-cinematography-lighting-ambiguity/protocol.json"
IMAGE_SIZE = 56
WIDTHS = (18, 30, 42, 54)
SEPARATIONS = (27, 49, 72)
RATIOS = (0., .06, .12, .25, .50)
MODES = ("portrait", "raw", "rays", "portrait-raw", "portrait-rays")
BATCH = 128
EPOCHS = 24
MATCH_DEG = 15.


def angular_grid(directions):
    distances = angular(directions[:, None], directions[None])
    areas = SphericalVoronoi(directions).calculate_areas()
    return distances, areas


def layouts(distances, areas, directions, degrees):
    eligible = np.flatnonzero((abs(degrees[:, 0]) <= 64) & (degrees[:, 1] >= -18)
                              & (degrees[:, 1] <= 45))
    families = {}
    for center in eligible:
        candidates = [eligible[abs(distances[center, eligible] - gap) <= 6]
                      for gap in SEPARATIONS]
        if any(len(options) == 0 for options in candidates):
            continue
        sources = []
        for width in WIDTHS:
            sigma = width / (2 * np.sqrt(2 * np.log(2)))
            weights = np.exp(-.5 * (distances[center] / sigma) ** 2) * areas
            weights[distances[center] > 2.5 * sigma] = 0.
            weights /= weights.sum()
            measured_center = unit(weights @ directions)
            variance = weights @ angular(directions, measured_center) ** 2 / 2
            equivalent = 2 * np.sqrt(2 * np.log(2) * variance)
            sources.append((weights, measured_center, equivalent))
        families[int(center)] = sources, candidates
    return families


def balanced_blocks(families, degrees, people):
    blocks = [[] for _ in range(5)]
    for elevation in sorted(set(degrees[list(families), 1])):
        ring = [index for index in families if degrees[index, 1] == elevation]
        ordered = sorted(ring, key=lambda index: degrees[index, 0])
        offset = int(eyes.rng("sweep-ring", elevation).integers(len(blocks)))
        for index, center in enumerate(ordered):
            blocks[(index + offset) % len(blocks)].append(center)
    person_blocks = np.array_split(eyes.rng("sweep-people").permutation(sorted(people)), 5)
    return blocks, person_blocks


def trial_plan(fold, partitions, scenes, sky, directions, families, blocks, person_blocks, distances):
    rows, weights = [], []
    settings = {"test": [fold], "val": [(fold + 1) % 5]}
    settings["train"] = sorted(set(range(5)) - set(settings["test"] + settings["val"]))
    for split in ("train", "val", "test"):
        indices = settings[split]
        people = np.concatenate([person_blocks[i] for i in indices])
        keys = np.concatenate([blocks[i] for i in indices])
        possible = np.flatnonzero(np.asarray(partitions) == split)
        order = eyes.rng("sweep-panorama-order", fold, split).permutation(possible)
        for ordinal, scene in enumerate(order):
            rng = eyes.rng("sweep-trial", fold, scenes[scene]["id"])
            person = str(people[ordinal % len(people)])
            key = int(keys[(ordinal // len(people) + ordinal % len(people)) % len(keys)])
            sources, alternatives = families[key]
            width_index = int(rng.integers(len(WIDTHS)))
            separation_index = int(rng.integers(len(SEPARATIONS)))
            fill = int(rng.choice(alternatives[separation_index]))
            key_power = float(np.exp(rng.uniform(np.log(.75), np.log(2.5))))
            exposure = float(rng.uniform(.60, .93)) / (sky[scene].sum(axis=0).max() + 1.5 * key_power)
            base = sky[scene] * exposure
            # Single-key images carry the width supervision. Multi-light images use
            # the same compact key and exposure across the entire matched ratio sweep.
            for ratio, width in [(None, width_index), *((ratio, 0) for ratio in RATIOS)]:
                key_weights, key_direction, width_deg = sources[width]
                lighting = base + (key_power * exposure * key_weights[:, None])
                if ratio:
                    lighting[fill] += key_power * exposure * ratio
                rows.append({"person": person, "family": key, "environment": scenes[scene]["id"],
                             "catalog": scenes[scene]["catalog"], "split": split,
                             "key": key_direction.tolist(), "width": float(width_deg),
                             "width_bin": WIDTHS[width], "ratio": ratio,
                             "fill": directions[fill].tolist(),
                             "separation": float(distances[key, fill]),
                             "separation_bin": SEPARATIONS[separation_index]})
                weights.append(lighting)
    return rows, np.asarray(weights, dtype=np.float32)


def reduced_portraits(person, device):
    original = np.load(PORTRAITS / f"{person}.npy", mmap_mode="r")
    lamps = original.shape[1]
    size = int(np.sqrt(original.shape[-1]))
    blocks = []
    for start in range(0, lamps, 24):
        frames = np.asarray(original[:, start:start + 24], dtype=np.float32)
        images = torch.from_numpy(frames.reshape(3, -1, size, size))
        reduced = F.adaptive_avg_pool2d(images, (IMAGE_SIZE, IMAGE_SIZE))
        blocks.append(reduced.reshape(3, -1, IMAGE_SIZE ** 2))
    return torch.cat(blocks, dim=1).to(device)


def render(fold, rows, radiance, directions, geometry, rotation, directory, device):
    n = len(rows)
    fields = {"portrait": (3, IMAGE_SIZE, IMAGE_SIZE),
              "raw": (6, eyes.GRID, eyes.GRID), "rays": (6, eyes.GRID, eyes.GRID),
              "optical": (len(directions),)}
    outputs = {name: np.lib.format.open_memmap(directory / f"{name}.npy", "w+",
                                               dtype=np.float16, shape=(n, *shape))
               for name, shape in fields.items()}
    for person in sorted(geometry):
        selected = np.flatnonzero([row["person"] == person for row in rows])
        if not len(selected):
            continue
        portrait = reduced_portraits(person, device)
        models = [model_for(person, side, geometry, rotation) for side in range(2)]
        kernels = [template_kernel(directions, eye.directions, 8) for eye in models]
        supports = [kernel.max(axis=1) >= np.exp(-.5) for kernel in kernels]
        visible = np.logical_or.reduce(supports)
        for index in selected:
            row = rows[index]
            row["key_supported"] = bool(visible[np.argmax(directions @ row["key"])])
            row["fill_supported"] = bool(visible[np.argmax(directions @ row["fill"])])
        for start in range(0, len(selected), 192):
            ids = selected[start:start + 192]
            light = radiance[ids]
            light_tensor = torch.from_numpy(light).to(device)
            linear = (light_tensor.permute(2, 0, 1) @ portrait).permute(1, 0, 2).clamp_(0, 1)
            srgb = torch.where(linear <= .0031308, 12.92 * linear,
                               1.055 * linear.pow(1 / 2.4) - .055)
            outputs["portrait"][ids] = srgb.reshape(-1, *fields["portrait"]).cpu().numpy()
            optical = np.zeros((len(ids), len(directions)), dtype=np.float32)
            for side, (model, kernel) in enumerate(zip(models, kernels, strict=True)):
                values = np.einsum("clp,nlc->npc", model.data, light, optimize=True).clip(0, 1) @ RGB
                features, contrast = eye_maps(values, model)
                for name, maps in zip(("raw", "rays"), features, strict=True):
                    outputs[name][ids, 3 * side:3 * (side + 1)] = maps.reshape(-1, 3, eyes.GRID, eyes.GRID)
                optical += (contrast @ kernel.T) / np.maximum(kernel.sum(axis=1), 1)
            outputs["optical"][ids] = optical
        print(f"Fold {fold + 1}, person {person}, {len(selected):,} rendered portraits", flush=True)
    for output in outputs.values():
        output.flush()


def stage(root, folds, device):
    protocol = read_json(RIG)
    degrees = np.asarray(protocol["lamp_degrees"])
    directions = xyz(*np.deg2rad(degrees.T))
    distances, areas = angular_grid(directions)
    families = layouts(distances, areas, directions, degrees)
    geometry, glints = read_json(eyes.GEOMETRY), read_json(eyes.GLINTS)
    blocks, person_blocks = balanced_blocks(families, degrees, geometry)
    observed, valid = trace(glints, geometry, "limbus")
    truth = target(glints)
    panorama_file = PANORAMAS / "panoramas.json"
    scenes = read_json(panorama_file)
    splits = partition(scenes)
    smooth = np.exp(-.5 * (distances / 40.) ** 2) * areas[:, None]
    smooth /= smooth.sum(axis=0)
    sky = np.einsum("ij,njc->nic", smooth.astype(np.float32), np.load(PANORAMAS / "weights.npy"),
                    optimize=True)
    sky /= ((sky.sum(axis=1) @ RGB)[:, None, None])
    spec = {"geometry": file_hash(eyes.GEOMETRY), "glints": file_hash(eyes.GLINTS),
            "panoramas": file_hash(panorama_file), "panorama_weights": file_hash(PANORAMAS / "weights.npy"),
            "rig": file_hash(RIG), "portrait_basis": file_hash(PORTRAITS / "provenance.json"),
            "widths": list(WIDTHS), "separations": list(SEPARATIONS), "ratios": list(RATIOS),
            "directions": directions.tolist(), "panorama_count": len(scenes),
            "key_families": blocks, "person_folds": [b.tolist() for b in person_blocks],
            "portrait_size": IMAGE_SIZE, "ambient_smoothing_sigma_degrees": 40.,
            "stage_protocol": "1"}
    write_json(root / "protocol.json", spec)
    for fold in folds:
        rows, weights = trial_plan(fold, splits, scenes, sky, directions, families, blocks,
                                   person_blocks, distances)
        training_people = {row["person"] for row in rows if row["split"] == "train"}
        held_out_centers = set(blocks[fold] + blocks[(fold + 1) % 5])
        excluded_lamps = {protocol["lamp_names"][i] for i in held_out_centers}
        keep = valid & np.array([row["person"] in training_people and row["lamp"] not in excluded_lamps
                                 for row in glints])
        rotation = robust_rotation(observed[keep], truth[keep])
        directory = root / "trials" / f"fold-{fold + 1}"
        with product(directory, {**spec, "fold": fold + 1}) as tmp:
            if tmp is not None:
                render(fold, rows, weights, directions, geometry, rotation, tmp, device)
                write_json(tmp / "rows.json", rows)


class ImageEncoder(nn.Sequential):
    def __init__(self, channels):
        super().__init__(nn.Conv2d(channels, 16, 5, stride=2, padding=2), nn.GroupNorm(4, 16),
                         nn.GELU(), nn.Conv2d(16, 24, 3, stride=2, padding=1), nn.GroupNorm(4, 24),
                         nn.GELU(), nn.Conv2d(24, 32, 3, stride=2, padding=1), nn.GroupNorm(4, 32),
                         nn.GELU(), nn.AdaptiveAvgPool2d(4), nn.Flatten(),
                         nn.Linear(512, 128), nn.LayerNorm(128), nn.GELU())


class SourceEstimator(nn.Module):
    def __init__(self, mode, lamps):
        super().__init__()
        self.inputs = mode.split("-")
        self.encoders = nn.ModuleDict({name: ImageEncoder(3 if name == "portrait" else 6)
                                       for name in self.inputs})
        self.head = nn.Sequential(nn.Linear(128 * len(self.inputs), 128), nn.LayerNorm(128),
                                  nn.GELU(), nn.Dropout(.10), nn.Linear(128, 2 * lamps + 2))
        self.lamps = lamps

    def forward(self, inputs):
        features = [self.encoders[name](inputs[name]) for name in self.inputs]
        output = self.head(torch.cat(features, dim=1)).float()
        key, fill, presence, width = output.split((self.lamps, self.lamps, 1, 1), dim=1)
        return key, fill, presence[:, 0], width[:, 0].sigmoid() * 65 + 3


def target_distribution(vectors, directions):
    distance = angular(vectors[:, None], directions[None])
    values = np.exp(-.5 * (distance / 9) ** 2)
    return (values / values.sum(axis=1, keepdims=True)).astype(np.float32)


def learning_targets(rows, directions, device):
    array = lambda value: torch.as_tensor(value, dtype=torch.float32, device=device)
    return {"key": array(target_distribution(np.array([r["key"] for r in rows]), directions)),
            "fill": array(target_distribution(np.array([r["fill"] for r in rows]), directions)),
            "presence": array([bool(r["ratio"]) for r in rows]),
            "width": array([r["width"] for r in rows]),
            "width_valid": array([r["ratio"] is None for r in rows])}


def features(folder, name, device):
    values = np.load(folder / f"{name}.npy")
    if name == "portrait":
        values = (values - np.float16(.40)) * np.float16(3.)
    else:
        values[:, [0, 3]] *= np.float16(3.)
        values[:, [1, 4]] *= np.float16(30.)
    return torch.from_numpy(values).to(device)


def source_loss(prediction, target, ids):
    key, fill, presence, width = prediction
    key_loss = -(key.log_softmax(1) * target["key"][ids]).sum(1)
    fill_loss = -(fill.log_softmax(1) * target["fill"][ids]).sum(1) * target["presence"][ids]
    presence_loss = F.binary_cross_entropy_with_logits(presence, target["presence"][ids], reduction="none")
    width_loss = F.smooth_l1_loss(width / 12, target["width"][ids] / 12, reduction="none")
    return (key_loss + fill_loss + presence_loss + width_loss * target["width_valid"][ids]).mean()


def local_centroids(scores, directions, distances, degrees=19.):
    peaks = scores.argmax(axis=1)
    keep = distances[peaks] <= degrees
    scaled = np.exp(np.where(keep, scores - scores.max(axis=1, keepdims=True), -np.inf))
    return unit(scaled @ directions)


def predictions(model, inputs, target, ids, directions, distances, device):
    all_outputs = []
    losses = []
    model.eval()
    with torch.inference_mode():
        for indexes in np.array_split(ids, (len(ids) + BATCH - 1) // BATCH):
            block = {name: values[indexes].float() for name, values in inputs.items()}
            with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
                output = model(block)
            losses.append((len(indexes), float(source_loss(output, target, indexes))))
            all_outputs.append([tensor.cpu().numpy() for tensor in output])
    key, fill, presence, width = [np.concatenate(v) for v in zip(*all_outputs, strict=True)]
    values = np.column_stack((local_centroids(key, directions, distances),
                              local_centroids(fill, directions, distances), presence, width))
    return values, sum(n * loss for n, loss in losses) / len(ids)


def fit_model(mode, inputs, target, parts, directions, distances, root, fold, seed, device):
    torch.manual_seed(seed)
    model = SourceEstimator(mode, len(directions)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0005)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, EPOCHS, eta_min=.00006)
    validation_loss = float("inf")
    best_epoch, best_weights = 0, None
    updates = 0
    history = []
    for epoch in range(EPOCHS):
        model.train()
        order = eyes.rng("sweep-train", fold, seed, epoch).permutation(parts["train"])
        for start in range(0, len(order), BATCH):
            ids = order[start:start + BATCH]
            block = {name: values[ids].float() for name, values in inputs.items()}
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
                output = model(block)
            loss = source_loss(output, target, ids)
            loss.backward()
            optimizer.step()
            updates += 1
        schedule.step()
        _, value = predictions(model, inputs, target, parts["val"], directions, distances, device)
        history.append(value)
        if value < validation_loss:
            validation_loss = value
            best_epoch = epoch + 1
            best_weights = {name: v.cpu().clone() for name, v in model.state_dict().items()}
    if best_weights is None:
        raise ValueError("Training did not yield a finite validation loss")
    model.load_state_dict(best_weights)
    val, _ = predictions(model, inputs, target, parts["val"], directions, distances, device)
    test, _ = predictions(model, inputs, target, parts["test"], directions, distances, device)
    np.save(root / "validation.npy", val)
    np.save(root / "test.npy", test)
    torch.save(best_weights, root / "weights.pt")
    write_json(root / "training.json", {"epochs": EPOCHS, "updates": updates, "seed": seed,
                                        "best_epoch": best_epoch, "validation_loss": history})
    print(f"Fold {fold}, {mode}, seed {seed}, {updates:,} updates, best epoch {best_epoch}", flush=True)


def optical_predictions(values, directions, distances):
    values = np.maximum(values - np.median(values, axis=1, keepdims=True), 0)
    primary = values.argmax(axis=1)
    secondary_values = np.where(distances[primary] >= 22., values, 0)
    secondary = secondary_values.argmax(axis=1)
    peak = values[np.arange(len(values)), primary]
    fill_peak = secondary_values[np.arange(len(values)), secondary]
    local = np.where((distances[primary] <= 34.) & (values >= .5 * peak[:, None]), values, 0)
    spread = (local * distances[primary] ** 2).sum(axis=1) / np.maximum(local.sum(axis=1), 1e-8)
    width = 2 * np.sqrt(np.log(2) * spread)
    return np.column_stack((directions[primary], directions[secondary],
                            fill_peak / np.maximum(peak, 1e-8), width))


def folds_parts(rows):
    parts = {split: np.flatnonzero([row["split"] == split for row in rows])
             for split in ("train", "val", "test")}
    for field in ("person", "family", "environment"):
        groups = [{rows[i][field] for i in ids} for ids in parts.values()]
        if len(set.union(*groups)) != sum(map(len, groups)):
            raise ValueError(f"{field} overlaps across train, validation and test")
    return parts


def train(root, folds, modes, seeds, device):
    protocol = read_json(root / "protocol.json")
    directions = np.asarray(protocol["directions"])
    distances, _ = angular_grid(directions)
    for fold in folds:
        folder = root / "trials" / f"fold-{fold + 1}"
        rows = read_json(folder / "rows.json")
        parts = folds_parts(rows)
        target = learning_targets(rows, directions, device)
        tensors = {name: features(folder, name, device) for name in
                   sorted({name for mode in modes for name in mode.split("-")})}
        for mode in modes:
            inputs = {name: tensors[name] for name in mode.split("-")}
            for seed in seeds:
                out = root / "runs" / folder.name / mode / f"seed-{seed}"
                spec = {"code": file_hash(__file__), "data": file_hash(folder / "provenance.json"),
                        "mode": mode, "seed": seed, "device": device}
                with product(out, spec) as temp:
                    if temp is not None:
                        fit_model(mode, inputs, target, parts, directions, distances, temp, fold + 1, seed, device)
        del tensors, target


def score_trials(predictions, cutoff, rows):
    output = []
    for pred, row in zip(predictions, rows, strict=True):
        present = row["ratio"] is not None and row["ratio"] > 0
        emitted = pred[6] > cutoff
        proposed = [pred[:3]]
        if emitted:
            proposed.append(pred[3:6])
        refs = [row["key"], row["fill"]] if present else [row["key"]]
        pairs = match(proposed, refs, MATCH_DEG)
        found = {reference for _, reference, _ in pairs}
        output.append({"direction_error": float(angular(pred[:3], row["key"])),
                       "width_error": abs(float(pred[7]) - row["width"]),
                       "fill_found": int(present and 1 in found),
                       "detections": len(proposed), "matched": len(found),
                       "weighted_recall": (int(0 in found) + (row["ratio"] * int(1 in found) if present else 0))
                                          / (1 + (row["ratio"] if present else 0)),
                       "second_reported": int(emitted)})
    return output


def rule_on_validation(predictions, rows):
    null = np.asarray([row["ratio"] == 0 for row in rows])
    return float(np.quantile(predictions[null, 6], .90, method="higher"))


def split_summary(data):
    return {"trials": len(data), "direction_error": float(np.mean([d["direction_error"] for d in data])),
            "width_error": float(np.mean([d["width_error"] for d in data])),
            "fill_recall": float(np.mean([d["fill_found"] for d in data])),
            "weighted_recall": float(np.mean([d["weighted_recall"] for d in data])),
            "precision": sum(d["matched"] for d in data) / sum(d["detections"] for d in data),
            "second_reported": float(np.mean([d["second_reported"] for d in data]))}


def summarize(root, folds):
    protocol = read_json(root / "protocol.json")
    directions = np.asarray(protocol["directions"])
    distances, _ = angular_grid(directions)
    all_scores, thresholds = {}, {}
    for fold in folds:
        folder = root / "trials" / f"fold-{fold + 1}"
        rows = read_json(folder / "rows.json")
        parts = folds_parts(rows)
        validation, test = [[rows[i] for i in parts[tag]] for tag in ("val", "test")]
        optical = np.load(folder / "optical.npy").astype(np.float32)
        controls = {"optical": [optical_predictions(optical[parts[split]], directions, distances)
                                for split in ("val", "test")]}
        for path in sorted((root / "runs" / folder.name).glob("*/*/training.json")):
            mode = path.parent.parent.name
            suffix = path.parent.name
            controls[f"{mode}/{suffix}"] = [np.load(path.with_name(f"{split}.npy"))
                                            for split in ("validation", "test")]
        for name, (val, pred) in controls.items():
            cutoff = rule_on_validation(val, validation)
            thresholds.setdefault(name, {})[folder.name] = cutoff
            rows_scored = score_trials(pred, cutoff, test)
            all_scores.setdefault(name, []).extend({**row, **score, "fold": fold + 1}
                                                   for row, score in zip(test, rows_scored, strict=True))
    report = {"matching_tolerance_deg": MATCH_DEG, "validation_false_alarm_target": .10,
              "thresholds": thresholds, "methods": {}}
    for name, data in all_scores.items():
        method = {"folds": sorted({x["fold"] for x in data}),
                  "single": split_summary([x for x in data if x["ratio"] is None]),
                  "width": {str(w): split_summary([x for x in data if x["ratio"] is None and x["width_bin"] == w])
                            for w in WIDTHS},
                  "fill": {}}
        for gap in (*SEPARATIONS, "all"):
            method["fill"][str(gap)] = {}
            for ratio in RATIOS:
                picked = [x for x in data if x["ratio"] == ratio and (gap == "all" or x["separation_bin"] == gap)]
                method["fill"][str(gap)][str(ratio)] = split_summary(picked)
        report["methods"][name] = method
    write_json(root / "test-trials.json", all_scores)
    write_json(root / "report.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("action", choices=("stage", "train", "report"))
    parser.add_argument("--folds", type=int, nargs="+", choices=range(1, 6), default=range(1, 6))
    parser.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    parser.add_argument("--seeds", type=int, nargs="+", default=(0,))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    folds = [i - 1 for i in args.folds]
    with workspace_lock(args.root):
        if args.action == "stage":
            stage(args.root, folds, args.device)
        elif args.action == "train":
            train(args.root, folds, args.modes, args.seeds, args.device)
        else:
            summarize(args.root, folds)


if __name__ == "__main__":
    main()
