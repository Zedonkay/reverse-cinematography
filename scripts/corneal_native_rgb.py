"""Export each EyeNeRF cornea from native 16-bit camera RGB."""

import argparse
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from reverse_cinematography import corneal_stereo as stereo
from reverse_cinematography import optics
from reverse_cinematography.io import file_hash, product, read_json, workspace_lock, write_json
from reverse_cinematography.sphere import AXES
from scripts.cornea_pose_calibration import pose_seeds
from scripts.corneal_stereo_capture import write_rgb
from scripts.eyenerf_native_resolution import metadata_pose

SHAPE = (512, 1024)


def export(input_root, output):
    selection = input_root / "selection.json"
    pairs = defaultdict(list)
    for row in read_json(selection)["eyes"]:
        pairs[row["file_path"]].append(row)
    protocol = {"source_selection": file_hash(selection), "code": file_hash(__file__),
                "ray_trace": file_hash(optics.__file__), "projection": file_hash(stereo.__file__),
                "panorama_width_height": list(SHAPE[::-1]),
                "native_samples": "Accepted surface reflections at the original TIFF pixel centers with unchanged 16-bit RGB.",
                "panorama": "Independent 360° spherical splat. Alpha marks measured support.",
                "calibration": "EyeNeRF release intrinsics and limbus ellipse, camera-facing gaze-sign prior"}
    with product(output / "captures", protocol) as stage:
        if stage is None:
            return
        report = []
        for filename, rows in sorted(pairs.items()):
            if len(rows) != 2:
                raise ValueError(f"Expected both eyes in {filename}")
            bgr = cv2.imread(str(input_root / filename), cv2.IMREAD_UNCHANGED)
            if bgr is None or bgr.dtype != np.uint16 or bgr.ndim != 3 or bgr.shape[2] != 3:
                raise ValueError(f"Expected original 16-bit color TIFF in {filename}")
            folder = stage / Path(filename).with_suffix("")
            folder.mkdir(parents=True)
            eyes = []
            for row in rows:
                mask = cv2.imread(str(input_root / row["mask_path"]), cv2.IMREAD_GRAYSCALE)
                if mask is None or mask.shape != bgr.shape[:2]:
                    raise ValueError(f"Eye aperture and native TIFF disagree in {filename}")
                y, x = np.nonzero(mask)
                intrinsics, pose = metadata_pose(row)
                center, axes = pose_seeds(pose)
                eye = stereo.trace(np.c_[x, y], intrinsics, center, axes[0])
                eyes.append((eye, intrinsics, row["mask_path"]))
            eyes.sort(key=lambda value: value[0].center[0])
            eye_reports = []
            for side, (eye, intrinsics, mask_path) in zip(("left", "right"), eyes, strict=True):
                x, y = eye.pixels.astype(np.int32).T
                rgb = np.ascontiguousarray(bgr[y, x][:, ::-1])
                direction = eye.directions * AXES
                weights, measured = stereo.raster_weights(stereo.spherical_coordinates(direction),
                                                           SHAPE, (np.pi, np.pi / 2), wrap=True)
                mapped = (weights @ rgb.astype(np.float32)).reshape(*SHAPE, 3) / 65535
                pano = folder / f"{side}-panorama.png"
                native = folder / f"{side}-native.npz"
                write_rgb(pano, mapped, measured)
                np.savez_compressed(native, camera_pixel_xy=np.c_[x, y], rgb_uint16=rgb,
                                    direction_lighting_axes=direction.astype(np.float32),
                                    reflection_point_opencv_mm=eye.points.astype(np.float32),
                                    intrinsics=intrinsics, center_opencv_mm=eye.center, optical_axis=eye.outward)
                eye_reports.append({"side": side, "native_samples": len(rgb), "supported_raster_cells": int(measured.sum()),
                                    "panorama": str(pano.relative_to(stage)), "native": str(native.relative_to(stage)),
                                    "source_mask": mask_path})
            report.append({"input": filename, "source_width_height": list(bgr.shape[1::-1]), "eyes": eye_reports})
            print(f"{filename}: " + ", ".join(f"{e['side']} {e['native_samples']:,}" for e in eye_reports), flush=True)
        write_json(stage / "manifest.json", {"protocol": protocol, "captures": report})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with workspace_lock(args.output):
        export(args.input_root, args.output)


if __name__ == "__main__":
    main()
