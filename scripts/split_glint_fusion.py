"""Score sparse catadioptric correction on the staged SPLiT scene folds."""

import argparse
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import product as combinations
from pathlib import Path

import numpy as np
from PIL import Image

from reverse_cinematography import glints, optics
from reverse_cinematography.evaluate import fixed_fusion, scoring_config
from reverse_cinematography.io import file_hash, read_json, signature, srgb_to_linear, workspace_lock, write_json
from reverse_cinematography.metrics import luminance, peak_region
from reverse_cinematography.model import lock
from reverse_cinematography.sphere import angular


RULES = [(0, False, 0.)] + list(combinations((5, 10, 20), (False, True), (.25, .5, 1.)))


def measurements(portrait, annotations, fits, focal_ratio, mask_root, sample):
    with Image.open(portrait) as image:
        rgb = srgb_to_linear(np.asarray(image.convert("RGB"), dtype=np.float32) / 255)
    height, width = rgb.shape[:2]
    focal = focal_ratio * width
    k = np.array([[focal, 0, (width - 1) / 2], [0, focal, (height - 1) / 2], [0, 0, 1.]])
    result = {}
    for side, fit in fits.items():
        if fit["status"] != "fit passed":
            result[side] = {key: value for key, value in fit.items() if key in {"status", "reason"}}
            continue
        ann = annotations[side]
        bounds = ann["box"]
        x0, y0, x1, y1 = bounds
        with Image.open(mask_root / ann["mask"]) as image:
            aperture = np.asarray(image.convert("L")) > 127
        seed = int(signature([sample, side])[:16], 16)
        result[side] = glints.measure_glint(rgb[y0:y1, x0:x1], aperture, bounds, ann["limbus"], k,
                                            np.array(fit["normal_camera_xyz"]), seed)
    return result


def select_rule(development):
    def evaluate(rule):
        deltas = defaultdict(list)
        corrections = 0
        for row in development:
            corrected, status = glints.correct_direction(row["face"], row["eyes"], *rule)
            deltas[row["group"]].append(error(corrected, row["target"]) - row["face_error_deg"])
            corrections += status == "accepted"
        return float(np.mean([np.mean(group) for group in deltas.values()])), corrections

    ranked = [(rule, *evaluate(rule)) for rule in RULES]
    best, change, n = min(ranked, key=lambda item: item[1:])
    return {"rule": list(best), "validation_delta_deg_scene_weighted": change, "corrections": n,
            "rules": [{"rule": list(rule), "validation_delta_deg_scene_weighted": score, "corrections": corrections}
                      for rule, score, corrections in ranked]}


def error(prediction, target):
    return float(angular(prediction, target)) if prediction is not None else 180.


def score(row, rule):
    corrected, status = glints.correct_direction(row["face"], row["eyes"], *rule)
    return {**{key: row[key] for key in ("id", "group", "eligible", "face_error_deg")},
            "status": status, "correction_error_deg": error(corrected, row["target"])}


def summarize(rows):
    accepted = [row for row in rows if row["status"] == "accepted"]
    def mean(items, key):
        return float(np.mean([row[key] for row in items])) if items else None
    return {
        "n": len(rows), "accepted": len(accepted), "coverage": len(accepted) / len(rows),
        "face_error_deg": mean(rows, "face_error_deg"),
        "correction_error_deg": mean(rows, "correction_error_deg"),
        "accepted_face_error_deg": mean(accepted, "face_error_deg"),
        "accepted_correction_error_deg": mean(accepted, "correction_error_deg"),
    }


def run(output):
    """Keep the image-only measurements and validation rules separate from test scoring."""
    from split_full_inputs import DATASET, INTAKE, MEASURED, QUALIFIED, STUDY, dataset
    from split_full_optics import MAIN_FOCAL

    root, images = dataset()
    cohort = STUDY / "cohort"
    records = read_json(cohort / "records.json")
    fits = read_json(STUDY / "optics/fits.json")
    intake = read_json(INTAKE)["samples"]
    folds = read_json(cohort / "folds.json")
    metrics = scoring_config(STUDY / "metrics.json")
    baseline_dirs = {"indoor": MEASURED / "indoor/face/hemisphere", "outdoor": STUDY / "outdoor/hemisphere"}
    lock(output / "protocol.json", {
        "code": {str(path): file_hash(path) for path in (Path(__file__), Path(glints.__file__), Path(optics.__file__))},
        "inputs": {str(path): file_hash(path) for path in
                   (DATASET, INTAKE, cohort / "records.json", cohort / "folds.json", STUDY / "optics/fits.json")},
        "focal_ratio": MAIN_FOCAL, "rules": [list(rule) for rule in RULES], "metrics": metrics,
    })
    observed = {}
    for sample in sorted(records):
        if records[sample]["eye"] is not None and not records[sample]["baseline_failure"]:
            observed[sample] = measurements(root / images[sample]["files"]["image"], intake[sample]["eyes"],
                                            fits[sample]["eyes"], MAIN_FOCAL, QUALIFIED, sample)
    lock(output / "image-only-rays.json", observed)

    def top(rgb, valid=None):
        return peak_region(luminance(rgb, metrics["smoothing_deg"], valid), valid)[0]

    @lru_cache(maxsize=None)
    def load(sample):
        row = records[sample]
        face = np.load(baseline_dirs[images[sample]["scene"]] / f"{sample}.npy", allow_pickle=False)
        with np.load(cohort / "targets" / f"{row['reference_sha256']}.npz", allow_pickle=False) as data:
            target = top(data["yaw_0.0"])
        direction = top(face)
        if direction is None or target is None:
            raise ValueError(f"Expected face and reference directions for {sample}")
        return {"id": sample, "group": row["room"], "eligible": sample in observed,
                "face": direction, "target": target, "face_error_deg": error(direction, target),
                "eyes": list(observed.get(sample, {}).values())}

    def samples(groups):
        return [sample for sample, row in records.items() if row["room"] in groups and not row["baseline_failure"]]

    for fold in folds:
        if set(fold["val"]) & set(fold["test"]):
            raise ValueError("Validation/test scene overlap")
    selections = [select_rule([load(sample) for sample in samples(fold["val"])]) for fold in folds]
    lock(output / "validation-selected-rules.json", selections)

    held_out = []
    sweep = defaultdict(list)
    for index, (fold, selection) in enumerate(zip(folds, selections, strict=True), 1):
        alpha = read_json(STUDY / "runs" / f"fold-{index}" / "fixed-fusion/transfer-protocol.json")["alpha"]
        for sample in samples(fold["test"]):
            row = load(sample)
            result = score(row, selection["rule"])
            if row["eligible"]:
                with np.load(cohort / "maps" / f"{sample}.npz", allow_pickle=False) as data:
                    valid, cornea, face = data["valid"].astype(bool), data["cornea"], data["face"]
                result["dense_cornea_error_deg"] = error(top(cornea, valid), row["target"])
                result["fixed_fusion_error_deg"] = error(top(fixed_fusion(face, cornea, valid, alpha)), row["target"])
            held_out.append({**result, "fold": index})
            for rule in RULES[1:]:
                sweep[rule].append(score(row, rule))

    expected = {sample for sample, row in records.items() if not row["baseline_failure"]}
    if len(held_out) != len(expected) or {row["id"] for row in held_out} != expected:
        raise ValueError("Expected each portrait to be tested once")
    eligible = [row for row in held_out if row["eligible"]]
    fixed = float(np.mean([row["fixed_fusion_error_deg"] for row in eligible]))
    dense = float(np.mean([row["dense_cornea_error_deg"] for row in eligible]))
    report = {
        "full": summarize(held_out), "paired": summarize(eligible),
        "paired_fixed_fusion_error_deg": fixed, "paired_dense_cornea_error_deg": dense,
        "measurement_status": dict(Counter(eye["status"] for row in observed.values() for eye in row.values())),
        "rule_sweep": [{"rule": list(rule), **summarize(rows)} for rule, rows in sweep.items()],
        "by_fold": {str(i): summarize([row for row in held_out if row["fold"] == i])
                    for i in range(1, len(folds) + 1)},
    }
    write_json(output / "summary.json", report)
    write_json(output / "held-out.json", held_out)
    return report


def main():
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with workspace_lock(args.output):
        result = run(args.output)
    print(json.dumps({key: result[key] for key in ("full", "paired", "measurement_status")}, indent=2))


if __name__ == "__main__":
    main()
