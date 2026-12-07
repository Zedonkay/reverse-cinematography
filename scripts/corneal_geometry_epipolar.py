"""Score classic paper-style matching and ray triangulation on known scenes."""

import argparse
from pathlib import Path

import numpy as np
import torch

from reverse_cinematography import corneal_stereo as stereo
from reverse_cinematography.io import write_json
from reverse_cinematography.sphere import angular, RGB
from scripts import corneal_geometry_data as data
from scripts import corneal_geometry_train as geometry


def estimate(images, rig_maps, ids, prior):
    left, right = [images[:, i:i + 4].transpose(0, 2, 3, 1) for i in (8, 12)]
    luma_a, luma_b = left[..., :3] @ RGB, right[..., :3] @ RGB
    shift, _, a = stereo.correspond(luma_a, luma_b, left[..., 3] > 0, right[..., 3] > 0, 10)
    back, _, b = stereo.correspond(luma_b, luma_a, right[..., 3] > 0, left[..., 3] > 0, 10)
    close = np.clip(np.arange(data.SIZE) + shift, 0, data.SIZE - 1)
    a &= np.take_along_axis(b, close, axis=2) & (abs(shift + np.take_along_axis(back, close, axis=2)) <= 1)
    sample, row, col = np.where(a)
    other = close[sample, row, col]
    v = rig_maps[ids[sample], 0, row, col]
    w = rig_maps[ids[sample], 1, row, other]
    p, gap, ranges = stereo.triangulate(v[:, :3], v[:, 3:], w[:, :3], w[:, 3:])
    keep = ((ranges.min(1) > 0) & (gap < 15) & (angular(v[:, 3:], w[:, 3:]) > 1)
            & (p[:, 2] >= 230) & (p[:, 2] < 4350))
    sample, row, col, p = sample[keep], row[keep], col[keep], p[keep]
    chart = np.arctan(p[:, :2] / p[:, 2:])
    ix = np.floor((1 + chart[:, 0] / data.EXTENT) * data.SIZE / 2).astype(int)
    iy = np.floor((1 - chart[:, 1] / data.EXTENT) * data.SIZE / 2).astype(int)
    use = (np.minimum(ix, iy) >= 0) & (np.maximum(ix, iy) < data.SIZE)
    # Resolve collisions by the front surface before writing color or depth.
    at = np.ravel_multi_index((sample[use], iy[use], ix[use]), (len(images), *data.SHAPE))
    nearest = np.argsort(p[use, 2], kind="stable")
    _, first = np.unique(at[nearest], return_index=True)
    pick = nearest[first]
    destination = at[pick]
    depth = np.full((len(images), *data.SHAPE), prior, dtype=np.float32)
    support = np.zeros_like(depth, dtype=bool)
    rgb = images[:, :3].transpose(0, 2, 3, 1).copy()
    depth.ravel()[destination] = p[use, 2][pick]
    support.ravel()[destination] = True
    rgb.reshape(-1, 3)[destination] = left[sample[use], row[use], col[use], :3][pick]
    return torch.from_numpy(depth), torch.from_numpy(rgb.transpose(0, 3, 1, 2)), torch.from_numpy(support)


def run(root, size):
    batches = geometry.Batches(root / "dataset", "cpu")
    prior = float(np.median(batches.splits["train"]["depth_mm"][::32].astype(np.float32)))
    rig_maps = [data.rig_for(i, epipolar_rays=True)[0].epipolar_rays for i in range(28, 32)]
    maps = np.asarray(rig_maps)
    ids, measurements = [], {}
    observed_errors, observed_relative = [], []
    count = len(batches.splits["test"]["rig"])
    for k in range(0, count, size):
        image, truth, target, _, rig, _, _ = batches("test", np.arange(k, min(count, k + size)))
        d, rgb, support = estimate(image.numpy(), maps, rig.numpy() - 28, prior)
        values = geometry.measurements(d, rgb, truth, target, None, None, support)
        err = (d[support] - truth[support]).abs()
        observed_errors.extend(err.numpy())
        observed_relative.extend((err / truth[support]).numpy())
        ids.extend(rig.tolist())
        for key, val in values.items():
            measurements.setdefault(key, []).append(val.numpy())
    result = geometry.aggregate({k: np.concatenate(x) for k, x in measurements.items()}, np.asarray(ids))
    result["observed_pixels"] = len(observed_errors)
    if observed_errors:
        result["observed_pixel_mae_mm"] = float(np.mean(observed_errors))
        result["observed_pixel_abs_rel"] = float(np.mean(observed_relative))
    write_json(root / "paper-epipolar-baseline.json", {"method": "Mutual epipolar matching and ray triangulation",
                                                     "missing_depth_mm": prior, "test": result})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--micro", type=int, default=48)
    args = p.parse_args()
    torch.set_num_threads(3)
    run(args.root, args.micro)


if __name__ == "__main__":
    main()
