"""Test whether a development-calibrated stereo gate can preserve useful near depth."""

import argparse
from pathlib import Path

import numpy as np
import torch

from reverse_cinematography.io import write_json
from scripts import corneal_geometry_train as geometry

RANGES = (650, 900, 1250, 1500)
MARGINS = (.002, .007, .014, .025, .04, .06)


def decision(cost, levels, raw, valid, cutoff, margin):
    far = cost[:, levels >= cutoff].amin(dim=1)
    improvement = far - cost.amin(dim=1)
    return valid & (raw <= cutoff) & (improvement >= margin)


@torch.inference_mode()
def compute(batches, phase, prior, choices, size):
    count = len(batches.splits[phase]["rig"])
    totals = torch.zeros((len(choices), 13), device=batches.device, dtype=torch.float64)
    for index in range(0, count, size):
        images, truth, novel, _, rig, centers, origins = batches(phase, np.arange(index, min(index + size, count)))
        fits = [geometry.sweep(images, centers), geometry.sweep(images, centers, origins)]
        raw = [geometry.analytical(fit, prior) for fit in fits]
        for i, (method, cutoff, margin) in enumerate(choices):
            j = int(method == "noncentral")
            depth, rgb, valid = raw[j]
            if method == "prior":
                measured = torch.zeros_like(valid)
            else:
                measured = decision(fits[j][0], fits[j][1], depth, valid, cutoff, margin)
            estimate = torch.where(measured, depth, prior)
            projected = torch.where(measured[:, None], rgb, images[:, :3])
            values = geometry.measurements(estimate, projected, truth, novel, None, None, measured)
            numbers = torch.stack([values[key].float().sum() for key in (
                "mae_mm", "abs_rel", "rgb_psnr_db", "depth_coverage",
                "near_error_sum", "near_pixels", "mid_error_sum", "mid_pixels",
                "far_error_sum", "far_pixels", "ordering_correct", "ordering_eligible",
            )])
            totals[i, :12] += numbers
            totals[i, 12] += len(rig)
    return totals.cpu().numpy()


def report(total):
    n = total[-1]
    result = dict(zip(("mae_mm", "abs_rel", "rgb_psnr_db", "stereo_coverage"), (total[:4] / n).tolist(), strict=True))
    for i, key in enumerate(("near_mae_mm", "mid_mae_mm", "far_mae_mm", "ordering_accuracy")):
        a, b = total[4 + 2 * i:6 + 2 * i]
        if b:
            result[key] = float(a / b)
    return result


def run(root, device, size):
    batches = geometry.Batches(root / "dataset", device)
    prior = float(np.median(batches.splits["train"]["depth_mm"][::32].astype(np.float32)))
    choices = [(m, c, t) for m in ("central", "noncentral") for c in RANGES for t in MARGINS]
    val = compute(batches, "val", prior, choices, size)
    # Pick the relative-depth objective on development scenes and lock the
    # selected threshold before using any test scene.
    selected = int(np.argmin(val[:, 1] / val[:, 12]))
    baseline = ("prior", 0, 0.)
    test = compute(batches, "test", prior, [baseline, choices[selected]], size)
    write_json(root / "calibrated-depth-gate.json", {
        "selection": "Development relative-depth error. No held-out scenes are used.",
        "selected_geometry": choices[selected][0], "max_stereo_depth_mm": choices[selected][1],
        "minimum_photometric_improvement": choices[selected][2], "train_median_mm": prior,
        "validation": report(val[selected]), "test": {"median_prior": report(test[0]), "calibrated_gate": report(test[1])},
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--micro", type=int, default=32)
    args = parser.parse_args()
    torch.set_num_threads(4)
    run(args.root, args.device, args.micro)


if __name__ == "__main__":
    main()
