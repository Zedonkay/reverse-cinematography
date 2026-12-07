"""Build held-out POLAR lighting pairs with three levels of facial ambiguity."""

import argparse
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, minimize
import torch

from reverse_cinematography.io import file_hash, product, read_json, workspace_lock, write_json
from reverse_cinematography.sphere import RGB, xyz
from scripts import cornea_tasks_data as eyes
from scripts import lighting_modalities as lighting
from scripts.polar_calibration_audit import lamp_table, robust_rotation, target, trace
from scripts.train_native_laval import aggregate_native_patches, encode, native_encoder


EYE_STUDY = Path("/data/ishayu/datasets/reverse-cinematography-cornea-tasks")
LEVELS = ("unmatched", "sh-matched", "face-matched")
VIEWS = ("native", "quarter", "occluded")


def feasible_families(degrees, directions):
    active = np.flatnonzero((np.abs(degrees[:, 0]) <= 90) & (degrees[:, 1] >= -30) & (degrees[:, 1] <= 60))
    uv = directions[active]
    x, y, z = uv.T
    harmonics = np.stack([np.ones(len(uv)), x, y, z, x*y, x*z, y*z, x*x-y*y, 3*z*z-1])
    n = len(uv)
    equal = np.r_[np.c_[harmonics, -harmonics], np.r_[np.ones(n), np.zeros(n)][None]]
    target_power = np.r_[np.zeros(9), 1.]
    families = {}
    eligible = (np.abs(degrees[active, 0]) <= 63) & np.isin(degrees[active, 1], [0, 15, 30, 45])
    for j in np.flatnonzero(eligible):
        away = (uv @ uv[j]) <= np.cos(np.deg2rad(19.5))
        upper = np.r_[np.full(n, .60), np.where(away, .60, 0.)]
        objective = np.zeros(2*n)
        objective[j] = -1.
        lower = np.zeros(2*n)
        max_key = linprog(objective, A_eq=equal, b_eq=target_power, bounds=list(zip(lower, upper)), method="highs")
        if not max_key.success or max_key.x[j] < .15:
            continue
        fixed = .6 * max_key.x[j]
        lower[j] = upper[j] = fixed
        # Vary the other LEDs without using face or eye images.
        objective = eyes.rng("ambiguity-sh-layout", int(j)).normal(size=2*n)
        nominal = linprog(objective, A_eq=equal, b_eq=target_power, bounds=list(zip(lower, upper)), method="highs")
        if not nominal.success:
            raise ValueError(f"No SH-only pair for {j}")
        families[int(active[j])] = (j, fixed, lower, upper, nominal.x)
    if len(families) < 20:
        raise ValueError("Too few feasible lighting families")
    return families, active, equal, target_power


def make_layouts(families, active, equal, power, grams, degrees, directions):
    layouts = {}
    n = len(active)
    uv = directions[active]
    matrix = grams[np.ix_(active, active)]
    for anchor, (local, fixed, lower, upper, sh) in families.items():
        def loss(weights):
            difference = weights[:n] - weights[n:]
            error = matrix @ difference
            return difference @ error + 1e-6*(weights @ weights), 2*np.r_[error, -error] + 2e-6*weights
        solution = minimize(loss, sh, jac=True, method="SLSQP", bounds=Bounds(lower, upper),
                            constraints=LinearConstraint(equal, power, power),
                            options={"maxiter": 350, "ftol": 1e-10})
        if not solution.success or np.max(np.abs(equal @ solution.x - power)) > 1e-6:
            raise ValueError(f"Face-matching solver failed for anchor {anchor}: {solution.message}")
        # Opposite-side alternative at the same elevation, with the same power and common fill.
        alternative = np.argmin(np.abs(degrees[active, 0] + degrees[anchor, 0])
                                + 4*np.abs(degrees[active, 1] - degrees[anchor, 1])
                                + 1000*((uv @ directions[anchor]) > np.cos(np.deg2rad(36))))
        common = sh.reshape(2, n).mean(axis=0)
        common[local] = common[alternative] = 0
        common *= (1-fixed) / common.sum()
        easy = np.stack((common, common))
        easy[0, local] += fixed
        easy[1, alternative] += fixed
        for level, pair in zip(LEVELS, (easy, sh.reshape(2, n), solution.x.reshape(2, n)), strict=True):
            result = np.zeros((2, len(directions)), dtype=np.float32)
            result[:, active] = np.maximum(pair, 0)
            np.testing.assert_allclose(result.sum(axis=1), 1, atol=1e-6)
            layouts[anchor, level] = result
    return layouts


def folds_for(people, families):
    person_blocks = np.array_split(eyes.rng("ambiguity-people").permutation(sorted(people)), 5)
    family_blocks = np.array_split(eyes.rng("ambiguity-families").permutation(sorted(families)), 5)
    for i in range(5):
        val = (i + 1) % 5
        train = [j for j in range(5) if j not in (i, val)]
        splits = {"train": train, "val": [val], "test": [i]}
        yield {split: {"people": np.concatenate([person_blocks[j] for j in indexes]).tolist(),
                       "families": np.concatenate([family_blocks[j] for j in indexes]).tolist()}
               for split, indexes in splits.items()}


def trials(fold_index, roster, layouts, environments):
    records, rgb, queries = [], [], []
    for split, subset in roster.items():
        scenes = [row for row in environments if row["partition"] == split]
        for person in sorted(subset["people"]):
            for anchor in sorted(subset["families"]):
                random = eyes.rng("ambiguity-ambient", fold_index, person, anchor)
                for draw, env_index in enumerate(random.choice(len(scenes), 4 if split != "val" else 2, replace=False)):
                    env = scenes[env_index]
                    ambient = env["weights"][draw]
                    strength = float(random.uniform(.85, 2.15))
                    exposure = .82 / (ambient.sum(axis=0).max() + strength)
                    for level in LEVELS:
                        pair = layouts[anchor, level]
                        records.append({"person": person, "split": split, "family": anchor, "level": level,
                                        "scene": env["id"], "rotation_index": draw, "strength": strength})
                        rgb.append(((ambient + strength * pair[..., None]) * exposure).astype(np.float32))
                        queries.append(pair)
    return records, np.asarray(rgb), np.asarray(queries)


def stop_eye(eye):
    kept = eye.pixels[:, 0] >= np.median(eye.pixels[:, 0])
    pixels = eye.pixels[kept]
    aperture = np.zeros_like(eye.aperture)
    aperture[tuple(pixels.T)] = True
    projections = []
    for matrix, _ in (eye.raw_map, eye.ray_map):
        sub = matrix[:, kept]
        area = np.asarray(sub.sum(axis=1)).reshape(-1)
        projections.append((sub.multiply((1/np.maximum(area, 1e-6))[:, None]).tocsr(), area > 0))
    return kept, replace(eye, aperture=aperture, pixels=pixels, directions=eye.directions[kept],
                         raw_map=projections[0], ray_map=projections[1])


def quarter_sample(values, eye):
    # Integrate native pixels into 4×4 blocks, keeping only samples from the aperture.
    y, x = (eye.pixels // 4).T
    cells = np.ravel_multi_index((y, x), ((eye.aperture.shape[0]+3)//4, (eye.aperture.shape[1]+3)//4))
    counts = np.bincount(cells)
    return np.stack([(np.bincount(cells, weights=row, minlength=len(counts)) /
                      np.maximum(counts, 1))[cells] for row in values]).astype(np.float32)


def eye_maps(values, eye):
    contrast, _ = eyes.native_contrast(values, eye)
    inputs = np.stack((values, np.maximum(contrast, 0)), axis=1)
    maps = []
    for matrix, support in (eye.raw_map, eye.ray_map):
        pixels = (matrix @ inputs.reshape(-1, inputs.shape[-1]).T).T.reshape(len(values), 2, -1)
        maps.append(np.concatenate((pixels, np.broadcast_to(support, (len(values), 1, eyes.GRID**2))), axis=1))
    return maps, np.maximum(contrast, 0)


def populate_eyes(records, selection, queries, rgb, geometry, rotation, directions, arrays, optical):
    person = records[selection[0]]["person"]
    condition = records[selection[0]]["split"]
    diagnostics = np.zeros((len(selection), 2), dtype=np.float32)
    coverage = []
    for side, model in enumerate(geometry[person]["eyes"]):
        basis = np.load(EYE_STUDY / "native-basis" / f"{person}-{side}.npy")
        eye = eyes.eye_model(geometry[person], model, rotation, basis)
        weights = rgb[selection].reshape(-1, len(directions), 3)
        values = np.clip(np.einsum("clp,nlc->npc", eye.data, weights, optimize=True), 0, 1) @ RGB
        views = {"native": (values, eye)}
        if condition == "test":
            kept, occluded = stop_eye(eye)
            views.update(quarter=(quarter_sample(values, eye), eye), occluded=(values[:, kept], occluded))
        for name, (pixels, model) in views.items():
            (raw, ray), contrast = eye_maps(pixels, model)
            for mode, values_grid in (("raw", raw), ("ray", ray)):
                arrays[f"{mode}-{name}"][selection, :, 3*side:3*side+3] = values_grid.reshape(
                    len(selection), 2, 3, eyes.GRID, eyes.GRID)
            if name != "native":
                continue
            shuffled = ray.reshape(len(selection), 2, 3, -1).copy()
            support = np.flatnonzero(model.ray_map[1])
            for local, sample in enumerate(selection):
                permutation = eyes.rng("ambiguity-shuffle", sample, side).permutation(support)
                shuffled[local][:, :2, support] = shuffled[local][:, :2, permutation]
            arrays["shuffle-native"][selection, :, 3*side:3*side+3] = shuffled.reshape(
                len(selection), 2, 3, eyes.GRID, eyes.GRID)

            # Physics baseline compares each candidate's expected glint pattern at the native samples.
            dot = directions @ model.directions.T
            kernel = np.exp((dot - 1) / np.deg2rad(8)**2)
            templates = queries[selection] @ kernel
            scale = np.linalg.norm(templates, axis=-1, keepdims=True) + 1e-7
            candidate_delta = (templates / scale)[:, 0] - (templates / scale)[:, 1]
            measured = contrast.reshape(len(selection), 2, -1)
            measured /= np.linalg.norm(measured, axis=-1, keepdims=True) + 1e-7
            diagnostics += np.einsum("nwp,np->nw", measured, candidate_delta)
            coverage.append(dot.max(axis=1) >= np.cos(np.deg2rad(8)))
    visible = np.logical_or.reduce(coverage)
    delta = np.abs(queries[selection, 0] - queries[selection, 1])
    fractions = (delta[:, visible].sum(axis=1) / delta.sum(axis=1)).tolist()
    for i, sample in enumerate(selection):
        records[sample]["within_eye_support"] = fractions[i]
    optical[selection] = diagnostics


@torch.inference_mode()
def populate_face(records, selection, rgb, basis_path, encoder, data):
    person = records[selection[0]]["person"]
    mask = torch.from_numpy(np.load(basis_path / f"{person}-mask.npy")).cuda()
    images = torch.from_numpy(np.load(basis_path / f"{person}-rgb.npy")).cuda().float()
    images = images.permute(2, 0, 1).contiguous()
    for start in range(0, len(selection), 8):
        ids = selection[start:start+8]
        weights = torch.from_numpy(rgb[ids].reshape(-1, rgb.shape[2], 3)).cuda().permute(2, 0, 1)
        masked = (weights @ images).permute(1, 2, 0).clamp(0, 1)
        left, right = masked[0::2].flatten(1), masked[1::2].flatten(1)
        contrast = ((left-right).norm(dim=1) / ((left+right)/2).norm(dim=1)).tolist()
        for i, sample in enumerate(ids):
            records[sample]["native_face_rms"] = contrast[i]
        display = torch.where(masked <= .0031308, 12.92*masked, 1.055*masked.pow(1/2.4)-.055)
        full = torch.zeros((len(masked), *mask.shape, 3), dtype=torch.uint8, device="cuda")
        full[:, mask] = (255*display).round().to(torch.uint8)
        blocks = aggregate_native_patches(full)
        with lighting.autocast("cuda"):
            tokens = encode(encoder, blocks, "full").to(torch.float16).cpu().numpy()
        data[ids] = tokens.reshape(len(ids), 2, lighting.GRID**2, -1)


def stage(root):
    path = root / "face-basis"
    geometry = read_json(eyes.GEOMETRY)
    lamps = lamp_table()
    degrees = np.asarray([row[1:] for row in lamps])
    directions = xyz(*np.deg2rad(degrees.T))
    families, active, equal, target_power = feasible_families(degrees, directions)
    environments = read_json(eyes.ENVIRONMENTS)
    eyes.ambient_weights(environments, directions)
    basis = {person: np.load(path / f"{person}-gram.npy").astype(float) for person in geometry}
    g = [value / (np.mean(value) + 1e-12) for value in basis.values()]
    grams = dict(zip(basis, g, strict=True))
    arch, revision, _ = lighting.BACKBONES["small"]
    location = lighting.snapshot_download(f"timm/{arch}.lvd1689m", revision=revision,
                                          allow_patterns=["model.safetensors"], local_files_only=True)
    weights = Path(location) / "model.safetensors"
    encoder = native_encoder(weights).eval()
    glints = read_json(eyes.GLINTS)
    reflected, valid = trace(glints, geometry, "limbus")
    truth = target(glints)
    settings = {"code": file_hash(__file__), "face_basis": file_hash(path / "provenance.json"),
                "native_eyes": file_hash(EYE_STUDY / "native-basis/provenance.json"), "dino": file_hash(weights),
                "environment_roster": file_hash(eyes.ENVIRONMENTS), "original_glints": file_hash(eyes.GLINTS),
                "geometry": file_hash(eyes.GEOMETRY), "eye_functions": file_hash(eyes.__file__),
                "portrait_functions": file_hash(aggregate_native_patches.__code__.co_filename),
                "lamp_names": [row[0] for row in lamps], "lamp_degrees": degrees.tolist(),
                "levels": LEVELS, "eye_views": VIEWS, "folds": list(folds_for(geometry, families))}
    write_json(root / "protocol.json", settings)
    for fold, roster in enumerate(settings["folds"], 1):
        with product(root / f"fold-{fold}", {"protocol": file_hash(root / "protocol.json"), "fold": fold}) as out:
            if out is None:
                continue
            design = np.mean([grams[p] for p in roster["train"]["people"]], axis=0)
            layouts = make_layouts(families, active, equal, target_power, design, degrees, directions)
            records, rgb, candidates = trials(fold, roster, layouts, environments)
            count = len(records)
            excluded_anchors = {lamps[index][0] for part in ("val", "test") for index in roster[part]["families"]}
            keep = valid & np.array([row["person"] in roster["train"]["people"] and row["lamp"] not in excluded_anchors
                                    for row in glints])
            rotation = robust_rotation(reflected[keep], truth[keep])
            face = np.lib.format.open_memmap(out / "face.npy", "w+", dtype=np.float16,
                                            shape=(count, 2, lighting.GRID**2, encoder.num_features))
            eye_arrays = {name: np.lib.format.open_memmap(out / f"{name}.npy", "w+", dtype=np.float16,
                                                         shape=(count, 2, 6, eyes.GRID, eyes.GRID))
                          for name in [f"{mode}-{view}" for mode in ("raw", "ray") for view in VIEWS] + ["shuffle-native"]}
            optical = np.zeros((count, 2), dtype=np.float32)
            for part, subset in roster.items():
                for person in sorted(subset["people"]):
                    selection = np.array([i for i, row in enumerate(records) if row["person"] == person])
                    populate_eyes(records, selection, candidates, rgb, geometry, rotation, directions, eye_arrays, optical)
                    populate_face(records, selection, rgb, path, encoder, face)
                    print(f"Fold {fold} {part} {person}: {len(selection)} native image pairs", flush=True)
            for arr in (face, *eye_arrays.values()):
                arr.flush()
            np.save(out / "layouts.npy", candidates)
            np.save(out / "radiance.npy", rgb)
            np.save(out / "optical.npy", optical)
            write_json(out / "rows.json", records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    cv2.setNumThreads(2)
    root = args.output.resolve()
    with workspace_lock(root):
        stage(root)


if __name__ == "__main__":
    main()
