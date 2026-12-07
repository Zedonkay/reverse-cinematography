"""Measure color recovery from two RGB views given unknown or known depth."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from reverse_cinematography.io import write_json
from scripts import corneal_geometry_data as data
from scripts import corneal_geometry_train as geometry


def from_depth(x, depth, centers):
    h = x.shape[-2]
    cells = (torch.arange(h, device=x.device) + .5) / h * 2 - 1
    v, u = torch.meshgrid(cells, cells, indexing="ij")
    d = torch.stack([(data.EXTENT * u).tan(), -(data.EXTENT * v).tan(), torch.ones_like(u)], dim=-1)
    points = depth[..., None] * d
    warped = []
    for side in range(2):
        directions = points - centers[:, side, None, None]
        values = directions[..., :2] / directions[..., 2:].clamp_min(.1)
        values = values.atan() * torch.tensor([1., -1.], device=x.device) / data.EXTENT
        warped.append(F.grid_sample(x[:, side * 4:side * 4 + 4], values, align_corners=False))
    return combine(*warped)


def combine(a, b):
    support = a[:, 3:] + b[:, 3:]
    return (a[:, :3] + b[:, :3]) / support.clamp_min(.1), support[:, 0] > .8


@torch.inference_mode()
def run(root, device, batch):
    batches = geometry.Batches(root / "dataset", device)
    count = len(batches.splits["test"]["rig"])
    stats = {}
    for start in range(0, count, batch):
        x, depth, truth, _, _, centers, _ = batches("test", np.arange(start, min(start + batch, count)))
        prior = torch.full_like(depth, 1000)
        methods = {"left_only": (x[:, :3], x[:, 3] > 0),
                   "two_view_average": combine(x[:, :4], x[:, 4:8]),
                   "fixed_one_meter": from_depth(x, prior, centers),
                   "reference_depth_warp": from_depth(x, depth, centers)}
        for name, (rgb, support) in methods.items():
            filled = torch.where(support[:, None], rgb, x[:, :3])
            mse = (filled - truth).square().mean((1, 2, 3))
            metric = torch.stack([(-10 * mse.clamp_min(1e-9).log10()).sum(), support.float().mean((1, 2)).sum()])
            stats.setdefault(name, np.zeros(2))
            stats[name] += metric.cpu().numpy()
    report = {name: {"psnr_db": float(v[0] / count), "support": float(v[1] / count)} for name, v in stats.items()}
    write_json(root / "novelview-limits.json", {"test_scenes": count, "test": report,
                                              "reference_depth_warp": "Uses withheld true depth only for this diagnostic."})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--micro", type=int, default=64)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(3)
    run(args.root, args.device, args.micro)


if __name__ == "__main__":
    main()
