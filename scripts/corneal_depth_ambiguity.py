"""Test a depth ambiguity that is deliberately identical in the left corneal image."""

import argparse
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from reverse_cinematography.io import file_hash, product, read_json, write_json
from scripts import corneal_geometry_data as data

PLANES = (450., 1350.)


def hit(origin, rays, depth):
    forward = np.maximum(rays[:, 2], .025)
    travel = (depth - origin[:, 2]) / forward
    return (origin + rays * travel[:, None])[:, :2]


def interpolation(reference, target):
    distance, neighbors = cKDTree(reference).query(target, k=4)
    weight = 1 / np.maximum(distance, .005) ** 2
    return neighbors, weight / weight.sum(axis=1, keepdims=True)


def interpolate(rgb, mapping):
    ids, weights = mapping
    return np.einsum("bnkc,nk->bnc", rgb[:, ids], weights, optimize=True)


def setup(rig, origin, depth):
    left_origin, left_dir, _ = rig.views[0]
    right_origin, right_dir, _ = rig.views[1]
    admitted = np.flatnonzero(left_dir[:, 2] > .025)
    surface = hit(left_origin[admitted], left_dir[admitted], depth)
    right = interpolation(surface, hit(right_origin, right_dir, depth))
    virtual = interpolation(surface, hit(origin[None], rig.center_dirs, depth))
    relative = (depth - origin[2]) / rig.center_dirs[:, 2]
    return admitted, right, virtual, relative.reshape(data.SHAPE)


def pair(rng, rig, projections, pairs):
    directions = rig.views[0][1]
    x, y = np.arctan2(directions[:, :2], np.maximum(directions[:, 2:], .05)).T
    center = rng.uniform(.18, .78, size=(pairs, 1, 3))
    phase = rng.uniform(0, 2 * np.pi, size=(pairs, 1, 3))
    frequency = rng.uniform(.6, 1.6, size=(pairs, 1, 3))
    pattern = (.18 * np.sin((24 * x[:, None] + 17 * y[:, None]) * frequency + phase)
               + .13 * np.sin((-33 * x[:, None] + 24 * y[:, None]) * frequency - phase)
               + .07 * np.cos((41 * x[:, None] + 42 * y[:, None]) * frequency + 2 * phase))
    reference = np.asarray(np.clip(center + pattern, 0, 1), dtype=np.float32)
    mix = rng.uniform(.04, .25, (pairs, 1, 1)).astype(np.float32)
    noise = [rng.normal(0, .01, (pairs, len(v[2]), 3)).astype(np.float32) for v in rig.views]

    def native(color, side):
        value = (1 - mix) * color + mix * rig.views[side][2][None, :, None] + noise[side]
        return np.round(np.clip(value, 0, 1) * 255).astype(np.float32) / 255

    left = [data.raster(native(reference, 0), layout) for layout in rig.projections[0]]
    fields, truth, novel = [], [], []
    for admitted, right, virtual, depth in projections:
        right_rgb = native(interpolate(reference[:, admitted], right), 1)
        right_images = [data.raster(right_rgb, layout) for layout in rig.projections[1]]
        fields.append(np.concatenate([left[0], right_images[0], left[1], right_images[1]], axis=1))
        rgba = interpolate(reference[:, admitted], virtual)
        novel.append(rgba.reshape(-1, *data.SHAPE, 3).transpose(0, 3, 1, 2))
        truth.append(np.broadcast_to(depth, (pairs, *data.SHAPE)))
    # For every adjacent pair both exposures reuse the exact left raster.
    rgb = np.rint(np.stack(fields, axis=1).reshape(-1, 16, *data.SHAPE) * 255).astype(np.uint8)
    target = np.stack(truth, axis=1).reshape(-1, *data.SHAPE).astype(np.float16)
    color = np.rint(np.stack(novel, axis=1).reshape(-1, 3, *data.SHAPE) * 255).astype(np.uint8)
    assert np.array_equal(rgb[::2, :4], rgb[1::2, :4])
    assert np.array_equal(rgb[::2, 8:12], rgb[1::2, 8:12])
    return rgb, target, color


def stage(root):
    counts = (data.TRAIN, data.VAL, data.TEST)
    spec = {"code": file_hash(__file__), "rig_generator": file_hash(data.__file__), "split_sizes": counts,
            "planes_mm": PLANES, "pair_design": "Different physical planes with the same left-eye RGB and support.",
            "ground_truth": "Metric forward depth and novel midpoint RGB."}
    with product(root / "dataset", spec) as out:
        if out is None:
            return
        rigs = [data.rig_for(i) for i in range(32)]
        np.save(out / "eye_centers.npy", [rig.origins for rig, _ in rigs])
        np.save(out / "noncentral_origins.npy", [rig.raster_maps for rig, _ in rigs])
        for phase, count, indices in zip(("train", "val", "test"), counts, (range(24), range(24, 28), range(28, 32)), strict=True):
            target = out / phase
            target.mkdir()
            names = ("rgb", "depth_mm", "novel_rgb", "surface_id", "rig")
            dimensions = ((count, 16, *data.SHAPE), (count, *data.SHAPE), (count, 3, *data.SHAPE),
                          (count, *data.SHAPE), (count,))
            dtypes = (np.uint8, np.float16, np.uint8, np.uint8, np.uint8)
            arrays = [np.lib.format.open_memmap(target / f"{key}.npy", "w+", dtype=dt, shape=shape)
                      for key, dt, shape in zip(names, dtypes, dimensions, strict=True)]
            labels = np.repeat(np.resize(list(indices), count // 2), 2)
            arrays[-1][:] = labels
            arrays[-2][:] = 0
            for rig_id in indices:
                rig, origin = rigs[rig_id]
                mappings = [setup(rig, origin, depth) for depth in PLANES]
                order = np.flatnonzero(labels == rig_id).reshape(-1, 2)
                rng = np.random.default_rng([831560, rig_id])
                for start in range(0, len(order), 24):
                    images = order[start:start + 24]
                    for array, values in zip(arrays[:3], pair(rng, rig, mappings, len(images)), strict=True):
                        array[images.ravel()] = values
                print(f"{phase} rig {rig_id}: {len(order):,} identical-left pairs", flush=True)
            for array in arrays:
                array.flush()
        write_json(out / "protocol.json", spec)


def evaluate(root, output, run):
    import torch
    from scripts import corneal_geometry_train as geo
    from scripts import corneal_transfer_models as transfer

    torch.set_num_threads(4)
    data_set = geo.Batches(root / "dataset", "cuda")
    run_spec = read_json(run / "protocol.json")
    count = len(data_set.splits["test"]["rig"])
    report = {}
    for arm in transfer.INIT:
        net = transfer.Scene(run_spec["mode"], "scratch").cuda().eval()
        weights = torch.load(run / f"best-{arm}.pt", map_location="cpu", weights_only=True)
        net.load_state_dict(weights["model"])
        values = []
        with torch.inference_mode():
            for start in range(0, count, 16):
                image, _, _, _, _, centers, origins = data_set("test", np.arange(start, min(start + 16, count)))
                features = transfer.scene_features(image, centers, origins, run_spec["mode"])
                values.extend(net(features)[0].exp().mean((-1, -2)).cpu().tolist())
        pairs = np.asarray(values).reshape(-1, 2)
        larger = pairs[:, 1] > pairs[:, 0] + 1e-6
        tie = abs(pairs[:, 1] - pairs[:, 0]) <= 1e-6
        report[arm] = {"paired_order_accuracy": float(larger.mean() + .5 * tie.mean()),
                       "equal_predictions": float(tie.mean()), "held_out_pairs": len(pairs)}
    write_json(output, {"selected_checkpoint": report, "planes_mm": PLANES})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("geometry", type=Path)
    parser.add_argument("--run", type=Path)
    args = parser.parse_args()
    if args.run is None:
        stage(args.geometry)
    else:
        evaluate(args.geometry, args.run / "depth-order-report.json", args.run)


if __name__ == "__main__":
    main()
