"""Stage 224-pixel recovered geometry views with exact simulated metric targets."""

import argparse
from pathlib import Path

import numpy as np

from reverse_cinematography.io import file_hash, product, workspace_lock, write_json
from scripts import corneal_geometry_data as scenes

ROOT = Path("work/corneal-hires-geometry")
SIZE = 224
COUNTS = (4096, 512, 1024)


def stage(root, counts):
    spec = {"code": file_hash(__file__), "render": file_hash(scenes.__file__),
            "grid": [SIZE, SIZE], "native_eye_camera_focal_scale": 2.25,
            "parts": dict(zip(("train", "val", "test"), counts, strict=True)),
            "reference": "Analytic foreground plane, sphere, background, and virtual midpoint RGB/depth."}
    with product(root / "dataset", spec) as out:
        if out is None:
            return
        rigs = [scenes.rig_for(i, image_size=SIZE, focal_scale=2.25) for i in range(20)]
        for key, value in (("eye_centers", [v[0].origins for v in rigs]),
                           ("noncentral_origins", [v[0].raster_maps for v in rigs])):
            np.save(out / f"{key}.npy", value)
        for phase, count, choices in zip(("train", "val", "test"), counts,
                                         (range(12), range(12, 16), range(16, 20)), strict=True):
            folder = out / phase
            folder.mkdir()
            shapes = ((count, 16, SIZE, SIZE), (count, SIZE, SIZE), (count, 3, SIZE, SIZE),
                      (count, SIZE, SIZE), (count,))
            names = ("rgb", "depth_mm", "novel_rgb", "surface_id", "rig")
            dtypes = (np.uint8, np.float16, np.uint8, np.uint8, np.uint8)
            files = [np.lib.format.open_memmap(folder / f"{name}.npy", "w+", dtype=dt, shape=shape)
                     for name, dt, shape in zip(names, dtypes, shapes, strict=True)]
            using = np.resize(list(choices), count)
            files[-1][:] = using
            for rig_id in choices:
                rig, origin = rigs[rig_id]
                ids = np.flatnonzero(using == rig_id)
                rng = np.random.default_rng([77352132, rig_id])
                for start in range(0, len(ids), 8):
                    group = ids[start:start + 8]
                    data = scenes.render_batch(rng, rig, origin, len(group), phase)
                    for field, value in zip(files[:4], data, strict=True):
                        field[group] = value
                print(f"{phase} rig {rig_id:02}: {len(ids)} calibrated simulated scenes", flush=True)
            for file in files:
                file.flush()
        write_json(out / "protocol.json", spec)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", default=ROOT, nargs="?", type=Path)
    parser.add_argument("--counts", type=int, nargs=3, default=COUNTS)
    args = parser.parse_args()
    with workspace_lock(args.root / "stage-lock"):
        stage(args.root, args.counts)


if __name__ == "__main__":
    main()
