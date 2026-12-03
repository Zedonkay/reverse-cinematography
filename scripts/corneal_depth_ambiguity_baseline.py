"""Measure whether two-view photometric matching resolves the paired depth ambiguity."""

import argparse
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
import torch
from torch.nn import functional as F

from reverse_cinematography.io import write_json
from scripts import corneal_depth_ambiguity as experiment
from scripts import corneal_geometry_data as data
from scripts import corneal_geometry_train as geometry


def scores(rgb, eye):
    device = rgb.device
    rows = (torch.arange(data.SIZE, device=device) + .5) / data.SIZE * 2 - 1
    v, u = torch.meshgrid(rows, rows, indexing="ij")
    direction = torch.stack([(data.EXTENT * u).tan(), -(data.EXTENT * v).tan(), torch.ones_like(u)], dim=-1)
    difference, observed = [], []
    for depth in experiment.PLANES:
        samples = []
        for side in range(2):
            from_eye = depth * direction - eye[:, side, None, None]
            xy = from_eye[..., :2] / from_eye[..., 2:3].clamp_min(1)
            grid = xy.atan() * torch.tensor([1., -1.], device=device) / data.EXTENT
            samples.append(F.grid_sample(rgb[:, side * 4:side * 4 + 4], grid, align_corners=False))
        a, b = samples
        valid = (a[:, 3] > .85) & (b[:, 3] > .85)
        colors = (a[:, :3] / a[:, 3:].clamp_min(.1), b[:, :3] / b[:, 3:].clamp_min(.1))
        difference.append((colors[0] - colors[1]).abs().mean(1))
        observed.append(valid)
    measured = observed[0] & observed[1]
    return torch.stack([(e * measured).sum((-1, -2)) / measured.sum((-1, -2)).clamp_min(1)
                        for e in difference], dim=1)


def known_rays():
    maps = {}
    for key in range(28, 32):
        rig, _ = data.rig_for(key)
        views = []
        for (origins, directions, _), layouts in zip(rig.views, rig.projections, strict=True):
            weights, support = layouts[0]
            field = weights @ np.concatenate([origins, directions], axis=1)
            views.append((field, np.flatnonzero(support)))
        (left, measured_l), (right, measured_r) = views
        warped = []
        for depth in experiment.PLANES:
            source = experiment.hit(left[measured_l, :3], left[measured_l, 3:], depth)
            target = experiment.hit(right[measured_r, :3], right[measured_r, 3:], depth)
            distance, neighbors = cKDTree(source).query(target, k=4)
            mass = 1 / np.maximum(distance, .01) ** 2
            weight = mass / mass.sum(1, keepdims=True)
            valid = distance[:, 0] < depth * .048
            warped.append((measured_l[neighbors], weight.astype(np.float32), valid))
        maps[key] = measured_r, warped
    return maps


def true_ray_scores(rgb, ids, maps):
    observed = np.zeros((len(rgb), 2), dtype=np.float32)
    rgb = rgb.reshape(len(rgb), 16, -1).transpose(0, 2, 1)
    for i in np.unique(ids):
        keep = ids == i
        right, warps = maps[i]
        usable = warps[0][2] & warps[1][2]
        target = rgb[keep][:, right[usable], 4:7]
        for j, (source, weight, _) in enumerate(warps):
            ref = np.einsum("bnkc,nk->bnc", rgb[keep][:, source[usable], :3], weight[usable], optimize=True)
            observed[keep, j] = abs(ref - target).mean((1, 2))
    return observed


def summary(score_delta):
    near, far = np.asarray(score_delta).reshape(-1, 2).T
    ordinal = float(np.mean((far > near) + .5 * (abs(far - near) < 1e-9)))
    classification = float(np.mean((near < 0) + (far > 0).astype(float)) / 2)
    return {"paired_accuracy": ordinal, "equal_prior_depth_class_accuracy": classification}


@torch.inference_mode()
def run(root, batch):
    ds = geometry.Batches(root / "dataset", "cpu")
    count = len(ds.splits["test"]["rig"])
    score_delta, exact_delta = [], []
    maps = known_rays()
    for start in range(0, count, batch):
        rgb, _, _, _, rig, eye, _ = ds("test", np.arange(start, min(count, start + batch)))
        out = scores(rgb, eye)
        score_delta.extend((out[:, 0] - out[:, 1]).numpy())
        exact = true_ray_scores(rgb.numpy(), rig.numpy(), maps)
        exact_delta.extend(exact[:, 0] - exact[:, 1])
    write_json(root / "physics-depth-order.json", {
        "held_out_pairs": count // 2, "known_depth_hypotheses_mm": experiment.PLANES,
        "single_eye_paired_accuracy": .5, "estimated_central": summary(score_delta),
        "reference_noncentral_rays": summary(exact_delta),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--batch", type=int, default=64)
    cfg = parser.parse_args()
    torch.set_num_threads(3)
    run(cfg.root, cfg.batch)


if __name__ == "__main__":
    main()
