"""Summarize initialization effects and confirm development-selected gains."""

import argparse
from pathlib import Path

import numpy as np

from reverse_cinematography.io import read_json, workspace_lock, write_json
from scripts import corneal_source_sweep as sweep
from scripts import corneal_transfer_models as transfer

SOURCE = Path("work/corneal-source-scale")
STEREO = Path("work/corneal-stereo-study")
REFERENCE = {"stereo": "portrait", "joint": "portrait", "geometry": "left"}
CONTROLS = {("joint", "portrait-all-misaligned"): "portrait-all",
            ("geometry", "all-calibration-aug"): "all"}


def read_npz(path):
    with np.load(path) as data:
        return dict(data.items())


def lighting_masks(rows, ids, support, boundary):
    view = [rows[i] for i in ids]
    ratios = np.array([r["ratio"] for r in view], dtype=object)
    positive = np.array([bool(v) for v in ratios])
    masks = {"all two-light scenes": positive, "single-key scenes": ratios == None}
    for ratio in sorted(set(ratios[positive])):
        masks[f"fill at {ratio:.0%} of key"] = ratios == ratio
    for value in sorted({r["separation_bin"] for r in view}):
        masks[f"{value}° key–fill separation"] = positive & np.array([value == r["separation_bin"] for r in view])
    for value in sorted({r["width_bin"] for r in view}):
        masks[f"{value}° single key"] = (ratios == None) & np.array([value == r["width_bin"] for r in view])
    for value in sorted({r["catalog"] for r in view}):
        masks[f"{value} two-light scenes"] = positive & np.array([value == r["catalog"] for r in view])
    masks["high binocular match coverage"] = positive & (support[ids] > boundary[1])
    masks["low binocular match coverage"] = positive & (support[ids] <= boundary[0])
    return masks


def paired_value(a, b, support, eligible, key, direction):
    keep = support & eligible
    if not keep.any():
        return None
    v = direction * (a[key][keep].astype(float) - b[key][keep].astype(float))
    return {"count": int(keep.sum()), "gain": float(v.mean())}


def lighting_gains(a, b, rows, support, boundary):
    ids = a["ids"]
    if not np.array_equal(ids, b["ids"]):
        raise ValueError("Paired checkpoints do not have the same trial IDs")
    masks = lighting_masks(rows, ids, support, boundary)
    view = [rows[i] for i in ids]
    positive = np.array([bool(r["ratio"]) for r in view])
    single = np.array([r["ratio"] is None for r in view])
    definitions = {"joint_source_recovery": ("joint_recovery", positive, 1),
                   "key_error_deg": ("key_angular_error", single, -1)}
    if "radiance_relative_l1" in a:
        definitions["relative_radiance_error"] = ("radiance_relative_l1", np.ones(len(ids), bool), -1)
    result = {}
    for metric, (key, scope, sign) in definitions.items():
        values = {label: paired_value(a, b, group, scope, key, sign) for label, group in masks.items()}
        result[metric] = {k: v for k, v in values.items() if v is not None}
    return result


def geometry_gains(a, b):
    if not np.array_equal(a["ids"], b["ids"]) or not np.array_equal(a["rig"], b["rig"]):
        raise ValueError("Paired checkpoints do not have the same geometry scenes")
    r = a["rig"]
    regimes = {"all scenes": np.ones(len(r), dtype=bool)}
    # The geometry stage assigns these nominal pose-noise regimes by rig ID.
    regimes.update({f"{degrees}° calibration noise": r % 3 == i for i, degrees in enumerate((.35, 1.1, 2.25))})
    result = {"novel_rgb_psnr_db": {}, "metric_depth_error_mm": {}, "ordering_accuracy": {}}
    for label, keep in regimes.items():
        if not np.any(keep):
            continue
        result["novel_rgb_psnr_db"][label] = paired_value(a, b, keep, keep, "rgb_psnr_db", 1)
        result["metric_depth_error_mm"][label] = paired_value(a, b, keep, keep, "mae_mm", -1)
        if (keep & a["ordering_eligible"]).any():
            result["ordering_accuracy"][label] = paired_value(a, b, keep, a["ordering_eligible"], "ordering_correct", 1)
    for zone, label in (("near", "below 0.65 m"), ("mid", "0.65 to 1.5 m"), ("far", "1.5 m and beyond")):
        pixels = a[f"{zone}_pixels"]
        n = int((pixels > 0).sum())
        if n:
            loss = b[f"{zone}_error_sum"].astype(float) - a[f"{zone}_error_sum"].astype(float)
            result["metric_depth_error_mm"][label] = {"count": n, "gain": float(loss.sum() / pixels.sum())}
    return result


def selection(dev, test):
    locked = {}
    for name, values in dev.items():
        valid = {k: v for k, v in values.items() if v["count"] >= 32 and v["gain"] > 0}
        if valid:
            label = max(valid, key=lambda k: valid[k]["gain"])
            held_out = test[name].get(label)
            locked[name] = {"condition": label, "development": valid[label], "held_out": held_out,
                            "same_direction": None if held_out is None else held_out["gain"] > 0}
    return locked


def from_previous_development(folder, source_root, stereo_root):
    available = list(folder.glob("validation-*.npy"))
    if not available or not (folder / "history.json").is_file():
        return {}
    rows = read_json(source_root / "trials/fold-1/rows.json")
    indices = sweep.folds_parts(rows)["val"]
    scope = [rows[i] for i in indices]
    support = np.load(stereo_root / "stereo/fold-1/correspondence_support.npy")
    bounds = np.quantile(support[indices], [.25, .75])
    arrays = {}
    for path in available:
        values = np.load(path)
        cutoff = sweep.rule_on_validation(values, scope)
        scored = sweep.score_trials(values, cutoff, scope)
        arrays[path.stem.removeprefix("validation-")] = {
            "ids": indices, "joint_recovery": np.asarray([s["matched"] == 2 for s in scored]),
            "key_angular_error": np.asarray([s["direction_error"] for s in scored]),
        }
    return {k: lighting_gains(v, arrays["portrait"], rows, support, bounds) for k, v in arrays.items() if k != "portrait"}


def summarize(root, source_root, stereo_root):
    completed = {}
    for final in root.glob("*/*/fold-*/seed-*/test-report.json"):
        path = final.parent
        completed[tuple(path.relative_to(root).parts)] = path
    tables, comparisons = {}, {}
    for (task, mode, fold, seed), path in sorted(completed.items()):
        actual = read_json(path / "test-report.json")
        tables["/".join((task, mode, fold, seed))] = {
            "test": actual["test"], "fixed_final_budget": actual["fixed_final_budget"],
            "optimizer_updates_per_arm": actual["protocol"]["optimizer_updates_per_arm"]}
        if task == "geometry":
            gain = geometry_gains
        else:
            rows = read_json(source_root / "trials" / fold / "rows.json")
            indices = sweep.folds_parts(rows)["val"]
            support = np.load(stereo_root / "stereo" / fold / "correspondence_support.npy")
            boundary = np.quantile(support[indices], [.25, .75])

            def gain(a, b):
                return lighting_gains(a, b, rows, support, boundary)

        def compare(positive, negative, arm, arm_ref):
            dev = gain(read_npz(positive / f"validation-{arm}.npz"), read_npz(negative / f"validation-{arm_ref}.npz"))
            test = gain(read_npz(positive / f"test-{arm}.npz"), read_npz(negative / f"test-{arm_ref}.npz"))
            return {"development": dev, "all_test_strata": test, "development_selected": selection(dev, test)}

        heading = "/".join((task, mode, fold, seed))
        comparisons[f"{heading}/base-minus-scratch"] = compare(path, path, "base", "scratch")
        reference = CONTROLS.get((task, mode), REFERENCE[task])
        rival = completed.get((task, reference, fold, seed))
        if rival is not None and rival != path:
            for arm in transfer.INIT:
                comparisons[f"{heading}/{arm}-against-{reference}"] = compare(path, rival, arm, arm)
    planned = (len(transfer.STEREO) + len(transfer.JOINT)) * 5 * 2 + len(transfer.GEOMETRY) * 2
    write_json(root / "report.json", {"completed_pairs": len(completed), "planned_pairs": planned,
                                      "initializations": list(transfer.INIT),
                                      "development_policy": "One positive candidate per metric chosen on validation. "
                                                            "The condition and coverage quantiles are then applied within the same fold to held-out data.",
                                      "score_sign": "A positive gain always favors the first arm.",
                                      "paired_runs": tables, "conditional_comparisons": comparisons,
                                      "previous_stereo_development_only": from_previous_development(
                                          stereo_root / "runs/fold-1/seed-0", source_root, stereo_root)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--stereo", type=Path, default=STEREO)
    args = parser.parse_args()
    with workspace_lock(args.root / "report-lock"):
        summarize(args.root, args.source, args.stereo)


if __name__ == "__main__":
    main()
