"""Check layout ranking on uncomposited single-lamp POLAR photographs."""

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import torch

from reverse_cinematography.io import file_hash, read_json, srgb_to_linear, workspace_lock, write_json
from reverse_cinematography.sphere import xyz
from scripts import cornea_tasks_data as eyes
from scripts import lighting_modalities as lighting
from scripts.lighting_ambiguity_physics import accuracy, fit_fusion, raw_templates, template_kernel, trial_margins
from scripts.lighting_ambiguity_study import CandidateRanker, SEEDS, fit, score
from scripts.polar_calibration_audit import robust_rotation, target, trace, upright
from scripts.train_native_laval import aggregate_native_patches, encode, native_encoder


@torch.inference_mode()
def masked_observations(root, protocol):
    arch, revision, _ = lighting.BACKBONES["small"]
    location = lighting.snapshot_download(f"timm/{arch}.lvd1689m", revision=revision,
                                          allow_patterns=["model.safetensors"], local_files_only=True)
    encoder = native_encoder(Path(location)/"model.safetensors").eval()
    takes = read_json(eyes.ASSETS)["polar"]["subjects"]
    lamp_ids = sorted({lamp for fold in protocol["folds"] for lamp in fold["test"]["families"]})
    observations, contrast = {}, {}
    lookup = srgb_to_linear(np.arange(256, dtype=np.float32)/255)
    people = sorted({person for fold in protocol["folds"] for person in fold["test"]["people"]})
    for person in people:
        roster = Path(takes[person]["path"])
        face_mask = np.load(root/"face-basis"/f"{person}-mask.npy")
        selected = [np.asarray(upright(roster/protocol["lamp_names"][i]))[face_mask] for i in lamp_ids]
        photometry = np.load(root/"face-pooling"/f"{person}.npy")[lamp_ids]
        linear = np.asarray(lookup[selected], dtype=np.float64).reshape(len(selected), -1)
        gram = linear @ linear.T
        magnitude = np.diag(gram)
        difference = (magnitude[:, None] + magnitude[None, :] - 2.*gram).clip(min=0)
        normalizer = (magnitude[:, None] + magnitude[None, :] + 2.*gram)/4.
        rms = np.sqrt(difference/normalizer.clip(min=1e-12))
        contrast[person] = {(lamp_ids[i], lamp_ids[j]): float(rms[i, j])
                            for i, j in combinations(range(len(lamp_ids)), 2)}
        mask = torch.from_numpy(face_mask).cuda()
        for start in range(0, len(lamp_ids), 16):
            pixels = selected[start:start+16]
            full = torch.zeros((len(pixels), *face_mask.shape, 3), dtype=torch.uint8, device="cuda")
            full[:, mask] = torch.from_numpy(np.stack(pixels)).cuda()
            blocks = aggregate_native_patches(full)
            with lighting.autocast("cuda"):
                features = encode(encoder, blocks, "full").to(torch.float16).cpu().numpy()
            for offset, feature in enumerate(features, start):
                observations[person, lamp_ids[offset]] = feature, photometry[offset].reshape(-1)
    return observations, contrast


def paired_intervals(values, rows, seed):
    """Resample both endpoints and the subject because each exposure appears in many pairs."""
    _, person = np.unique([row["person"] for row in rows], return_inverse=True)
    _, lamp = np.unique(np.asarray([row["lamps"] for row in rows]).ravel(), return_inverse=True)
    lamp = lamp.reshape(-1, 2)
    rng = np.random.default_rng(seed)
    p = person.max()+1
    n = lamp.max()+1
    p_weight = rng.multinomial(p, np.full(p, 1./p), 8000)
    l_weight = rng.multinomial(n, np.full(n, 1./n), 8000)
    weight = p_weight[:, person]*l_weight[:, lamp[:, 0]]*l_weight[:, lamp[:, 1]]
    mass = weight.sum(axis=1)
    supported = mass > 0
    estimates = (weight[supported] @ values)/mass[supported]
    return {"delta":float(values.mean()), "ci95":np.quantile(estimates, [.025, .975]).tolist()}


def measured_fold(root, fold, roster, directions, geometry, rotation, observations, contrast):
    rows = []
    for part, members in roster.items():
        for person in sorted(members["people"]):
            for pair in combinations(sorted(members["families"]), 2):
                rows.append({"split":part, "person":person, "lamps":list(pair), "fold":fold,
                             "face_rms":contrast[person][pair]})
    groups = {part:np.flatnonzero([row["split"] == part for row in rows]) for part in roster}
    count = len(directions)
    queries = np.eye(count, dtype=np.float32)[[row["lamps"] for row in rows]]
    features = [[observations[row["person"], lamp] for lamp in row["lamps"]] for row in rows]
    values = {
        "face":torch.from_numpy(np.asarray([[f for f, _ in pair] for pair in features])).cuda(),
        "shading":torch.from_numpy(np.asarray([[s for _, s in pair] for pair in features])).cuda(),
        "candidates":torch.from_numpy(queries @ template_kernel(directions, directions, 8)).cuda(),
    }
    test_ids = groups["test"]
    val_count = len(groups["val"])
    held_out = np.r_[groups["val"], test_ids]
    rows_held_out = [rows[i] for i in held_out]
    rows_test = [rows[i] for i in test_ids]
    model = CandidateRanker("face", count, values["face"].shape[-1]).cuda()
    outputs = {"masked face trained on measured lamps":[], "masked face transferred from composites":[]}
    for seed in SEEDS:
        state = fit(values, "face", groups, seed, 20)
        model.load_state_dict(state["weights"])
        outputs["masked face trained on measured lamps"].append(score(model, values, "face", held_out, "native")[1])
        path = root/"runs"/f"fold-{fold}"/f"face-{seed}.pt"
        state = torch.load(path, map_location="cpu", weights_only=True)
        model.load_state_dict(state["weights"])
        outputs["masked face transferred from composites"].append(score(model, values, "face", held_out, "native")[1])
    available = ~np.isin(np.arange(count), roster["val"]["families"]+roster["test"]["families"])
    templates = raw_templates(roster["train"]["people"], geometry, rotation, directions, available)
    selected = queries[held_out]
    # One-hot selection recovers the individual unaltered native eye responses from the capture.
    native = np.broadcast_to(selected[..., None], (*selected.shape, 3))
    by_view = trial_margins(rows_held_out, selected, native, geometry,
                            roster["val"]["people"]+roster["test"]["people"], rotation, directions, templates, fold)
    by_view["native"].update({mode:np.mean(values, axis=0) for mode, values in outputs.items()})
    masked_face = by_view["native"]["masked face trained on measured lamps"]
    optical = by_view["native"]["physical rays"]
    fitted = fit_fusion(masked_face[:val_count], optical[:val_count])
    by_view["native"]["masked face + optical score"] = fitted[0]*masked_face + fitted[1]*optical
    threshold = float(np.quantile([rows[i]["face_rms"] for i in groups["val"]], 1/3))
    for row in rows_test:
        row["in_validation_similarity_tertile"] = row["face_rms"] <= threshold
    print(f"Fold {fold}: {len(test_ids)} measured pairs, validation threshold {threshold:.1%}", flush=True)
    return rows_test, {view:{mode:accuracy(values[val_count:]).tolist() for mode, values in methods.items()}
                       for view, methods in by_view.items()}, threshold, fitted.tolist()


def run(root):
    protocol = read_json(root/"protocol.json")
    geometry = read_json(eyes.GEOMETRY)
    directions = xyz(*np.deg2rad(np.asarray(protocol["lamp_degrees"]).T))
    glints = read_json(eyes.GLINTS)
    reflected, valid = trace(glints, geometry, "limbus")
    truth = target(glints)
    output = root/"measured"
    with workspace_lock(output):
        observations, contrast = masked_observations(root, protocol)
        rows, predictions, thresholds, fusion = [], {}, [], []
        for number, roster in enumerate(protocol["folds"], 1):
            withheld = {protocol["lamp_names"][i] for part in ("val", "test") for i in roster[part]["families"]}
            keep = valid & np.array([row["person"] in roster["train"]["people"] and row["lamp"] not in withheld
                                     for row in glints])
            rotation = robust_rotation(reflected[keep], truth[keep])
            trial, predicted, threshold, fitted = measured_fold(root, number, roster, directions, geometry,
                                                                rotation, observations, contrast)
            rows.extend(trial)
            thresholds.append(threshold)
            fusion.append(fitted)
            for view, methods in predicted.items():
                for mode, values in methods.items():
                    predictions.setdefault(view, {}).setdefault(mode, []).extend(values)
        settings = {"all":np.ones(len(rows), dtype=bool),
                    "validation low face contrast":np.array([row["in_validation_similarity_tertile"] for row in rows])}
        results = {}
        for group, include in settings.items():
            subset = [row for row, use in zip(rows, include, strict=True) if use]
            if not subset:
                continue
            metrics = {view:{mode:float(np.asarray(scored)[include].mean()) for mode, scored in methods.items()}
                       for view, methods in predictions.items()}
            native = predictions["native"]
            most_relevant = ("raw templates", "shuffled physics", "masked face trained on measured lamps")
            results[group] = {
                "pairs":len(subset), "native_exposures":len({(row["person"], lamp) for row in subset
                                                           for lamp in row["lamps"]}),
                "people":len({row["person"] for row in subset}),
                "median_face_rms":float(np.median([row["face_rms"] for row in subset])),
                "accuracy":metrics,
                "paired":{mode:paired_intervals((np.asarray(native["physical rays"])-native[mode])[include],
                                               subset, 617) for mode in most_relevant},
                "fusion_vs_masked_face":paired_intervals((np.asarray(native["masked face + optical score"]) -
                                                          native["masked face trained on measured lamps"])[include],
                                                         subset, 617),
            }
        write_json(output/"report.json", {"code":file_hash(__file__), "thresholds":thresholds,
                                         "validation_fusion_weights":fusion, "results":results})
        write_json(output/"predictions.json", {"rows":rows, "accuracy":predictions})
        print(results, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    run(args.study.resolve())


if __name__ == "__main__":
    main()
