"""Test trained source estimators with controlled errors in the eye-ray registration."""

import argparse
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
import torch

from reverse_cinematography.io import read_json, write_json
from reverse_cinematography.sphere import angular
from scripts import corneal_source_sweep as sweep
from scripts.corneal_source_scale_compare import at_false_alarm_rate
from scripts.corneal_source_scale_train import Batches, LayoutEstimator


ANGLES = (-20., -10., -5., 5., 10., 20.)


def rotation_sample(directions, degrees):
    """Interpolate inverse-rotated ray directions on the spherical lamp triangulation."""
    hull = ConvexHull(directions)
    if np.any(hull.equations[:, 3] >= 0):
        raise ValueError("The lamp grid must enclose the camera origin")
    inverse = Rotation.from_euler("y", -degrees, degrees=True).apply(directions)
    denominator = inverse @ hull.equations[:, :3].T
    along = -hull.equations[:, 3] / np.where(denominator > 0, denominator, np.inf)
    first = np.where(along > 0, along, np.inf).argmin(axis=1)
    vertices = hull.simplices[first]
    intersection = inverse * along[np.arange(len(inverse)), first, None]
    weights = np.linalg.solve(directions[vertices].transpose(0, 2, 1), intersection[..., None])[..., 0]
    if np.min(weights) < -1.e-6 or not np.allclose(weights.sum(1), 1.):
        raise ValueError("Invalid spherical interpolation weights")
    return vertices, weights.clip(min=0)


def predict(model, features, ids, batch, rotations):
    result = {}
    for begin in range(0, len(ids), batch):
        inputs = features(ids[begin:begin + batch])
        rays = inputs["rays"]
        left, right = rays.clone(), rays.clone()
        left[..., 6:] = 0
        right[..., :6] = 0
        interventions = {"both eyes": rays, "left eye only": left, "right eye only": right}
        for name, (nodes, weights) in rotations.items():
            interventions[name] = (rays[:, nodes] * weights[None, :, :, None]).sum(dim=2)
        for name, values in interventions.items():
            with torch.autocast("cuda", dtype=torch.bfloat16):
                estimate = model({**inputs, "rays": values})
            result.setdefault(name, []).append([x.cpu().numpy() for x in estimate])
    return {name: [np.concatenate(x) for x in zip(*parts, strict=True)] for name, parts in result.items()}


@torch.inference_mode()
def run(root, fold, output):
    folder = root / "trials" / f"fold-{fold}"
    trained = root / "runs" / f"fold-{fold}" / "seed-0"
    spec = read_json(trained / "test-report.json")["protocol"]
    rows = read_json(folder / "rows.json")
    directions = np.asarray(read_json(folder / "provenance.json")["inputs"]["directions"])
    distances, _ = sweep.angular_grid(directions)
    ids = sweep.folds_parts(rows)["test"]
    selected = [rows[i] for i in ids]
    positive = np.asarray([bool(r["ratio"]) for r in selected])
    null = np.asarray([r["ratio"] == 0 for r in selected])
    truth = np.asarray([r["fill"] for r in selected])[positive]
    modes = ("portrait-rays", "rays")
    features = Batches(folder, rows, modes, "cuda")
    rotations = {}
    for angle in ANGLES:
        vertices, weights = rotation_sample(directions, angle)
        rotations[f"azimuth {angle:+g} degrees"] = (torch.as_tensor(vertices, device="cuda"),
                                                   torch.as_tensor(weights, device="cuda", dtype=torch.float32))
    methods = {}
    for mode in modes:
        model = LayoutEstimator(mode, directions).cuda()
        if model.has_photo:
            model.photo_encoder.to(memory_format=torch.channels_last)
        state = torch.load(trained / f"best-{mode}.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(state["state"])
        model.eval()
        cutoff = state["validation"]["cutoff"]
        results = {}
        for name, (key, fill, confidence, width) in predict(model, features, ids, spec["batch"], rotations).items():
            key = sweep.local_centroids(key, directions, distances)
            fill = sweep.local_centroids(fill, directions, distances)
            values = np.column_stack((key, fill, confidence, width))
            trials = sweep.score_trials(values, cutoff, selected)
            joint = np.asarray([r["matched"] == 2 for r in trials])
            results[name] = {"fixed_threshold_joint": float(joint[positive].mean()),
                             "fixed_threshold_false_alarms": float((confidence[null] > cutoff).mean()),
                             "median_fill_error_deg": float(np.median(angular(fill[positive], truth))),
                             "at_matched_false_alarms": at_false_alarm_rate(values, selected)}
        methods[mode] = {"checkpoint_epoch": state["epoch"], "conditions": results}
    write_json(output, {"fold": fold, "positive_trials": int(positive.sum()), "no_fill_trials": int(null.sum()),
                        "scope": "Inference-only interventions on held-out rays. Portrait pixels stay fixed.",
                        "methods": methods})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--fold", type=int, choices=range(1, 6), default=1)
    args = parser.parse_args()
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("high")
    run(args.root, args.fold, args.output)


if __name__ == "__main__":
    main()
