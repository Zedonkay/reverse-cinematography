"""Reproject the same native eye pixels after fitting pose on reserved lamp captures."""

import argparse
from pathlib import Path

import numpy as np
import torch

from reverse_cinematography.io import read_json, write_json
from reverse_cinematography.optics import reflect
from reverse_cinematography.sphere import RGB, angular
from scripts import cornea_tasks_data as eyes, corneal_source_sweep as sweep
from scripts.cornea_pose_calibration import camera_rays, pose_seeds, refine_pose, spread_indices
from scripts.corneal_source_scale_compare import at_false_alarm_rate
from scripts.corneal_source_scale_train import Batches, LayoutEstimator
from scripts.lighting_ambiguity_physics import template_kernel
from scripts.lighting_ambiguity_trials import EYE_STUDY
from scripts.polar_calibration_audit import robust_rotation, target, trace


LAMP_BUDGET = 8


def projection_grid(grid, rays):
    near = template_kernel(grid, rays, 5)
    medium = template_kernel(grid, rays, 11)
    near_mass = np.maximum(near.sum(axis=1), 1)
    medium_mass = np.maximum(medium.sum(axis=1), 1)
    return near / near_mass[:, None], medium / medium_mass[:, None], near.max(axis=1), np.log1p(near_mass) / 6


def project(values, contrast, projection):
    near, medium, support, mass = projection
    shape = (len(values), len(support))
    return np.stack((values @ medium.T * 3, contrast @ near.T * 40, contrast @ medium.T * 40,
                     np.sqrt(contrast**2 @ near.T) * 35, np.broadcast_to(support, shape),
                     np.broadcast_to(mass, shape)), axis=-1)


def measure_eye(eye, view, basis, samples, known, check, registration, grid, light, budget):
    if len(known) < 4:
        return None
    intrinsics = np.asarray(view["K"])
    inverse = np.linalg.inv(intrinsics)
    position, axes = pose_seeds(eye)
    expected = target(samples)
    observed = np.asarray([r["pixel"] for r in samples])
    reserved = known[spread_indices(expected[known], LAMP_BUDGET)]
    chosen = reserved[:budget]
    fitted, _ = refine_pose(observed[chosen], expected[chosen], intrinsics, eye, registration, "joint")
    check_rays = camera_rays(observed[check], inverse)
    orig_glints, orig_valid = reflect(check_rays, position, axes[0])
    fit_glints, fit_valid = reflect(check_rays, *fitted)
    use = orig_valid & fit_valid
    pixels = np.asarray(eye["pixels_yx"])
    all_rays = camera_rays(pixels[:, ::-1] + eye["box"][:2], inverse)
    original, valid_original = reflect(all_rays, position, axes[0])
    calibrated, valid_calibrated = reflect(all_rays, *fitted)
    original, calibrated = registration.apply(original), registration.apply(calibrated)
    common = valid_original & valid_calibrated & (original[:, 2] >= 0) & (calibrated[:, 2] >= 0)
    if not common.any():
        raise ValueError("No pixel rays shared by the two poses")
    x0, y0, x1, y1 = eye["box"]
    kept = pixels[common]
    aperture = np.zeros((y1 - y0, x1 - x0), dtype=bool)
    aperture[tuple(kept.T)] = True
    maps = [[], []]
    proxy = eyes.Eye(kept, aperture, original[common], (), (), np.empty(0))
    grids = [projection_grid(grid, v[common]) for v in (original, calibrated)]
    for start in range(0, len(light), 192):
        rendered = np.einsum("lpc,nlc->npc", basis[:, common], light[start:start + 192], optimize=True)
        values = rendered.clip(0, 1) @ RGB
        contrast, _ = eyes.native_contrast(values, proxy)
        for batch, weights in zip(maps, grids, strict=True):
            batch.append(project(values, contrast, weights).astype(np.float16))
    reserved_names = [samples[i]["lamp"] for i in reserved]
    names = reserved_names[:budget]
    glint_error = {label: angular(registration.apply(values[use]), expected[check][use]).tolist()
                   for label, values in (("shared pose", orig_glints), ("personal pose", fit_glints))}
    return [np.concatenate(part) for part in maps], reserved_names, {
        "calibration_lamps": names, "reserved_lamps": reserved_names, "shared_pixels": len(kept), "glint_error": glint_error}


def optical_difference(scoped, rows, grid):
    null = {row["environment"]: i for i, row in enumerate(rows) if row["ratio"] == 0}
    positive = np.array([i for i, row in enumerate(rows) if row["ratio"]])
    before = [null[rows[i]["environment"]] for i in positive]
    key = np.asarray([rows[i]["key"] for i in positive])
    fill = np.asarray([rows[i]["fill"] for i in positive])
    acceptable = angular(fill[:, None], grid[None]) <= sweep.MATCH_DEG
    choices = angular(key[:, None], grid[None]) > 20
    for maps in scoped.values():
        choices &= (maps[positive][:, :, [4, 10]] >= np.exp(-.5 * (8 / 5)**2)).any(2)
    eligible = (choices & acceptable).any(1)
    people = np.asarray([rows[i]["person"] for i in positive])
    ratios = np.asarray([rows[i]["ratio"] for i in positive])
    summary = {}
    for name, maps in scoped.items():
        response = maps[:, :, [3, 9]].astype(np.float32).sum(2)
        evidence = {"one exposure": response[positive], "subtracted no-fill exposure": response[positive] - response[before]}
        results = {}
        for setting, values in evidence.items():
            prediction = np.where(choices, values, -np.inf).argmax(1)
            hit = eligible & acceptable[np.arange(len(positive)), prediction]
            results[setting] = {}
            for person in np.unique(people):
                counts = {}
                for ratio in np.unique(ratios):
                    keep = eligible & (people == person) & (ratios == ratio)
                    counts[str(ratio)] = {"attempts": int(keep.sum()), "correct": int(hit[keep].sum())}
                results[setting][person] = counts
        summary[name] = results
    return {"positive_trials": len(positive), "common_support": int(eligible.sum()), "results": summary}


def fold_registration(fold, geometry, glints, rig, grid, rows):
    distances, areas = sweep.angular_grid(grid)
    degrees = np.asarray(rig["lamp_degrees"])
    blocks, _ = sweep.balanced_blocks(sweep.layouts(distances, areas, grid, degrees), degrees, geometry)
    blocked = {rig["lamp_names"][i] for i in blocks[fold - 1] + blocks[fold % 5]}
    train = {row["person"] for row in rows if row["split"] == "train"}
    original, valid = trace(glints, geometry, "limbus")
    use = valid & np.asarray([r["person"] in train and r["lamp"] not in blocked for r in glints])
    return robust_rotation(original[use], target(glints)[use])


@torch.inference_mode()
def run(root, fold, output, budget, physical_only):
    folder = root / "trials" / f"fold-{fold}"
    run_folder = root / "runs" / f"fold-{fold}" / "seed-0"
    geometry = read_json(eyes.GEOMETRY)
    glints = read_json(eyes.GLINTS)
    rig = read_json(sweep.RIG)
    grid = np.asarray(read_json(folder / "provenance.json")["inputs"]["directions"])
    distances, _ = sweep.angular_grid(grid)
    rows = read_json(folder / "rows.json")
    groups = sweep.folds_parts(rows)
    registration = fold_registration(fold, geometry, glints, rig, grid, rows)
    test_ids = groups["test"]
    test = [rows[i] for i in test_ids]
    people = np.asarray([r["person"] for r in test])
    light = np.load(folder / "illumination.npy", mmap_mode="r")[test_ids].astype(np.float32)
    modes = ("portrait-rays", "rays")
    reference = np.load(folder / "rays.npy", mmap_mode="r")[test_ids]
    shared, personal = reference.copy(), reference.copy()
    retained = np.ones(len(test), dtype=bool)
    registration_details = {}
    for person in np.unique(people):
        at = np.flatnonzero(people == person)
        view = geometry[person]
        selected_lamps = set()
        registration_details[person] = []
        for side, eye in enumerate(view["eyes"]):
            samples = [r for r in glints if r["person"] == person and r["eye"] == side]
            known = np.flatnonzero([r["calibration_lamp"] for r in samples])
            check = np.flatnonzero([not r["calibration_lamp"] for r in samples])
            basis = np.load(EYE_STUDY / "native-basis" / f"{person}-{side}.npy")
            result = measure_eye(eye, view, basis, samples, known, check, registration, grid, light[at], budget)
            if result is None:
                registration_details[person].append({"calibration_lamps": [], "available": len(known)})
                continue
            (baseline_maps, fitted_maps), lamps, details = result
            selected_lamps.update(lamps)
            registration_details[person].append(details)
            shared[at, :, 6 * side:6 * (side + 1)] = baseline_maps
            personal[at, :, 6 * side:6 * (side + 1)] = fitted_maps
        for direction in ("key", "fill"):
            nearest = (np.asarray([test[i][direction] for i in at]) @ grid.T).argmax(1)
            retained[at] &= np.asarray([rig["lamp_names"][j] not in selected_lamps for j in nearest])
    selected = [r for r, keep in zip(test, retained, strict=True) if keep]
    summary = {"fold": fold, "known_lamps_per_eye_cap": budget, "rows": len(selected),
               "removed_calibration_direction_rows": int((~retained).sum()), "per_eye": registration_details,
               "optical_diagnostic_with_known_key": optical_difference(
                   {"same pixels, shared pose": shared[retained], "same pixels, calibrated personal pose": personal[retained]},
                   selected, grid)}
    if physical_only:
        write_json(output, summary)
        return

    spec = read_json(run_folder / "test-report.json")["protocol"]
    features = Batches(folder, rows, modes, "cuda")
    scoped = {"original trained input": reference, "same pixels, shared pose": shared,
              "same pixels, calibrated personal pose": personal}
    report = {}
    for mode in modes:
        model = LayoutEstimator(mode, grid).cuda()
        if model.has_photo:
            model.photo_encoder.to(memory_format=torch.channels_last)
        state = torch.load(run_folder / f"best-{mode}.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(state["state"])
        model.eval()
        report[mode] = {"checkpoint_epoch": state["epoch"]}
        for name, maps in scoped.items():
            pieces = []
            ids = np.flatnonzero(retained)
            for start in range(0, len(ids), spec["batch"]):
                at = ids[start:start + spec["batch"]]
                batch = features(test_ids[at])
                batch["rays"] = torch.as_tensor(maps[at], dtype=torch.float32, device="cuda")
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    pieces.append([x.cpu().numpy() for x in model(batch)])
            key, fill, confidence, width = (np.concatenate(x) for x in zip(*pieces, strict=True))
            estimate = np.column_stack((sweep.local_centroids(key, grid, distances),
                                        sweep.local_centroids(fill, grid, distances), confidence, width))
            cutoff = state["validation"]["cutoff"]
            score = sweep.score_trials(estimate, cutoff, selected)
            positives = [s["matched"] == 2 for r, s in zip(selected, score, strict=True) if r["ratio"]]
            nulls = [s["second_reported"] for r, s in zip(selected, score, strict=True) if r["ratio"] == 0]
            report[mode][name] = {**at_false_alarm_rate(estimate, selected),
                                  "fixed_cutoff_joint": float(np.mean(positives)),
                                  "fixed_cutoff_false_alarms": float(np.mean(nulls))}
    write_json(output, {**summary, "results": report})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--fold", type=int, choices=range(1, 6), default=1)
    parser.add_argument("--lamp-budget", type=int, choices=(4, 8), default=LAMP_BUDGET)
    parser.add_argument("--physical-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("high")
    run(args.root, args.fold, args.output, args.lamp_budget, args.physical_only)


if __name__ == "__main__":
    main()
