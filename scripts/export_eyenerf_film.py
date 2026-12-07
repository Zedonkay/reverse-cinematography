"""Package verified EyeNeRF film renders for the results archive."""

import argparse
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from PIL import Image

from reverse_cinematography.io import file_hash, ident, read_json, write_json

OPACITY_THRESHOLD = 0.5


def option(command, flag):
    return command[command.index(flag) + 1]


def export_still(inputs, data, renders, invocation, output, archive_root):
    views = read_json(renders / "views.json")
    run = read_json(invocation)
    provenance = data / "provenance.json"
    source = read_json(provenance)["inputs"]
    if (run["data"] != file_hash(provenance)
            or source["source_sha256"] != inputs["source_sha256"]):
        raise ValueError(f"The fit in {invocation.parent} does not match the staged film still")
    eye_boxes = {}
    for eye in source["eyes"]:
        pixels = np.asarray(eye["mask_pixels"])
        eye_boxes[eye["side"]] = np.r_[pixels.min(axis=0), pixels.max(axis=0) + 1].tolist()
    command = run["command"]
    steps = int(option(command, "--max-num-iterations"))
    requested = int(option(command, "--pipeline.datamanager.train-num-rays-per-batch"))
    sampling = read_json(invocation.parent / "sampling.json") if run.get("cap_to_observed") else {}
    effective = sampling.get("effective_rays_per_step", requested)
    samples = sampling.get("post_erosion_samples")
    if sampling and (sampling["requested_rays_per_step"] != requested or len(samples) != 2
                     or min(samples) <= 0 or effective != min(requested, sum(samples))):
        raise ValueError(f"Unexpected sampling budget in {invocation.parent}")
    if views["checkpoint_step"] != steps - 1 or len(views["camera_to_worlds"]) != 3:
        raise ValueError(f"Incomplete fit or camera set in {renders}")
    rgb_files = [renders / f"view-{i}-rgb.png" for i in (1, 2, 3)]
    depth = np.stack([np.load(renders / f"view-{i}-depth.npy", allow_pickle=False)[..., 0]
                      for i in (1, 2, 3)])
    opacity = np.stack([np.load(renders / f"view-{i}-accumulation.npy", allow_pickle=False)[..., 0]
                        for i in (1, 2, 3)])
    expected = (3, views["height"], views["width"])
    if depth.shape != expected or opacity.shape != expected:
        raise ValueError(f"Unexpected depth or opacity raster size in {renders}")
    if not (np.isfinite(depth).all() and np.isfinite(opacity).all()):
        raise ValueError(f"Non-finite geometry in {renders}")
    support = (opacity >= OPACITY_THRESHOLD) & (depth > 0)
    scale = np.quantile(depth[support], [.05, .95]) if support.any() else None
    output.mkdir(parents=True)
    files = []
    for i, color_file in enumerate(rgb_files):
        with Image.open(color_file) as color:
            if color.mode != "RGB" or color.size != (views["width"], views["height"]):
                raise ValueError(f"Unexpected color raster at {color_file}")
            rgb_p99 = float(np.quantile(np.asarray(color), .99))
        rgb_name, depth_name = f"view-{i + 1}-rgb.png", f"view-{i + 1}-depth.png"
        shutil.copyfile(color_file, output / rgb_name)
        if scale is None:
            level = np.zeros(depth.shape[1:], np.uint8)
        else:
            lo, hi = scale
            scaled = np.clip((depth[i] - lo) / max(hi - lo, 1e-6), 0, 1)
            level = np.uint8(255 * (1 - scaled))
        colored = cv2.applyColorMap(level, cv2.COLORMAP_CIVIDIS)[..., ::-1]
        rgba = np.dstack((colored, np.uint8(support[i]) * 255))
        Image.fromarray(rgba).save(output / depth_name)
        files.append({"rgb": (output / rgb_name).relative_to(archive_root).as_posix(),
                      "depth": (output / depth_name).relative_to(archive_root).as_posix(),
                      "rgb_sha256": file_hash(output / rgb_name), "depth_sha256": file_hash(output / depth_name),
                      "rgb_p99_8bit": rgb_p99,
                      "depth_visible_fraction": float(support[i].mean())})
    return {**inputs, "status": "rendered", "training_steps": steps,
            "rays_per_step": effective, "requested_rays_per_step": requested,
            "post_erosion_samples": samples, "eye_boxes_xyxy": eye_boxes,
            "pose_mode": option(command, "--pipeline.datamanager.camera-optimizer.mode"),
            "iris_texture": option(command, "--pipeline.model.use-texture-field") == "True",
            "radial_weight": float(option(command, "--pipeline.model.rot-loss-mult")),
            "packages": run["packages"], "eyenerf_revision": run["eyenerf"],
            "depth_display_interval": scale.tolist() if scale is not None else None,
            "views": files, "camera_to_worlds": views["camera_to_worlds"],
            "focal_px": views["focal_px"]}


def export(run_root, output, diagnostics=()):
    staged = read_json(run_root / "data/index.json")["stills"]
    if not staged or output.exists():
        raise ValueError("Use a staged film roster and a fresh export directory.")
    for key, entry in staged.items():
        ident(key)
        if entry["status"] == "staged" and not (run_root / "previews" / key / "views.json").is_file():
            raise FileNotFoundError(f"Missing completed renders for {key}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as stage:
        folder = Path(stage) / output.name
        folder.mkdir()
        records = {}
        for key, entry in sorted(staged.items()):
            if entry["status"] == "staged":
                preview = run_root / "previews" / key
                invocation = run_root / "runs" / key / "invocation.json"
                entry = export_still(entry, run_root / "data" / key, preview, invocation, folder / key, folder)
            records[key] = entry
        diagnostic_records = {}
        for key, name in diagnostics:
            ident(key)
            ident(name)
            if name in diagnostic_records or staged[key]["status"] != "staged":
                raise ValueError(f"Unexpected diagnostic {name} for {key}")
            run = run_root / name
            result = export_still(staged[key], run_root / "data" / key, run / "previews",
                                  run / "run/invocation.json", folder / "diagnostics" / name / key, folder)
            diagnostic_records[name] = {**result, "still_key": key}
        write_json(folder / "index.json", {"depth_opacity_threshold": OPACITY_THRESHOLD, "stills": records,
                                           "diagnostics": diagnostic_records})
        folder.rename(output)
    print(f"Exported {sum(r['status'] == 'rendered' for r in records.values())} film fits.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--diagnostic", action="append", nargs=2, default=[], metavar=("STILL", "RUN"),
                        help="Export a separate fit from a named folder in the run root")
    args = parser.parse_args()
    export(args.run_root, args.output, args.diagnostic)
