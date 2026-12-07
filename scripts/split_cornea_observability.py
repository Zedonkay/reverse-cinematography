"""Replay both qualified eye fits and audit SPLiT reference-peak coverage."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from reverse_cinematography.io import read_json, srgb_to_linear, write_json
from reverse_cinematography.metrics import luminance, peak_region
from reverse_cinematography.sphere import AREA, DIRECTIONS, angular


def run(output):
    # These modules live alongside the approved SPLiT release and annotations.
    from split_full_inputs import INTAKE, STUDY, dataset
    from split_full_optics import MAIN_FOCAL, native_projection

    release, inventory = dataset()
    records = read_json(STUDY / "cohort/records.json")
    fits = read_json(STUDY / "optics/fits.json")
    gaze = read_json(STUDY / "optics/l2cs-gaze.json")
    intake = read_json(INTAKE)["samples"]
    smoothing = read_json(STUDY / "metrics.json")["smoothing_deg"]
    directions = DIRECTIONS.reshape(-1, 3)
    samples = []
    for sample, row in records.items():
        if row["eye"] is None or row.get("baseline_failure"):
            continue
        path = release / inventory[sample]["files"]["image"]
        with Image.open(path) as image:
            linear = srgb_to_linear(np.asarray(image.convert("RGB"), dtype=np.float32) / 255)
        with np.load(STUDY / "cohort/maps" / f"{sample}.npz", allow_pickle=False) as data:
            cornea, valid, target = data["cornea"], data["valid"].astype(bool), data["target"]
        peak, _ = peak_region(luminance(target, smoothing))
        if peak is None:
            raise ValueError(f"No directional reference peak for {sample}")
        cell = int(np.argmax(directions @ peak))
        estimate, _ = peak_region(luminance(cornea, smoothing, valid), valid)
        union = valid.copy()
        passed = [side for side, item in fits[sample]["eyes"].items() if item["status"] == "fit passed"]
        for side in passed:
            _, mask, _ = native_projection(linear, intake[sample]["eyes"][side], gaze[sample], MAIN_FOCAL)
            if side == row["eye"] and not np.array_equal(mask, valid):
                raise ValueError(f"Selected eye mask changed for {sample}")
            union |= mask
        samples.append({
            "id": sample, "group": row["room"], "passing_eyes": len(passed),
            "peak_in_selected": bool(valid.ravel()[cell]), "peak_in_either": bool(union.ravel()[cell]),
            "selected_area": float(AREA[valid].sum() / AREA.sum()),
            "union_area": float(AREA[union].sum() / AREA.sum()),
            "geometry_error_deg": float(angular(estimate, peak)) if estimate is not None else 180.,
        })
    by_support = {
        label: [row["geometry_error_deg"] for row in samples if row["peak_in_selected"] == supported]
        for label, supported in (("inside", True), ("outside", False))
    }
    write_json(output, {
        "portrait_count": len(samples),
        "two_passing_eyes": sum(row["passing_eyes"] == 2 for row in samples),
        "peak_in_selected_eye": sum(row["peak_in_selected"] for row in samples),
        "peak_in_either_eye": sum(row["peak_in_either"] for row in samples),
        "median_selected_area": float(np.median([row["selected_area"] for row in samples])),
        "median_union_area": float(np.median([row["union_area"] for row in samples])),
        "mean_geometry_error_deg_by_peak_support": {
            label: float(np.mean(errors)) if errors else None for label, errors in by_support.items()
        },
        "samples": samples,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)


if __name__ == "__main__":
    main()
