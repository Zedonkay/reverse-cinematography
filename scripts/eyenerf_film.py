"""Stage the film gallery's native corneal pixels for per-still EyeNeRF fits."""

import argparse
import os
from pathlib import Path
import sys

import cv2
import mediapipe as mp
import numpy as np
from PIL import Image
import torch

from reverse_cinematography.io import file_hash, ident, product, read_json, workspace_lock, write_json
from scripts.faceolat_film_demo import film_eye_intrinsics, roi, selected_shots, trace_film_eyes


# The released EyenerfDataManager expects this camera-to-world orientation when
# converting its analytic reflected rays into the scene frame.
CAMERA_POSE = [[-1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]]
FORMAT_VERSION = 1


def stage_still(path, box, prior_name, mesh, segment, expected_counts, output):
    with Image.open(path) as source:
        rgb = np.asarray(source.convert("RGB"))
    height, width = rgb.shape[:2]
    eyes = trace_film_eyes(rgb, box, prior_name, mesh, segment)
    if expected_counts is not None and [len(pixels) for _, pixels, _ in eyes] != expected_counts:
        raise ValueError("The current native corneal sample counts differ from the archived film fit.")
    matrix = film_eye_intrinsics(width, height, prior_name)
    focal = float(matrix[0, 0])
    if not (np.isclose(focal, matrix[1, 1]) and
            np.allclose(matrix[:2, 2], [(width - 1) / 2, (height - 1) / 2]) and
            np.isclose(matrix[0, 1], 0)):
        raise ValueError("The author film adapter requires square pixels and a centered principal point.")

    # A symmetric crop preserves the author's implicit centered principal point.
    # Image indices are integers, while Nerfstudio samples at pixel centers.
    pixels = np.concatenate([eye[1] for eye in eyes])
    lo = pixels.min(axis=0)
    hi = pixels.max(axis=0) + 1
    left = max(0, min(lo[0], width - hi[0]) - 8)
    top = max(0, min(lo[1], height - hi[1]) - 8)
    crop = [int(left), int(top), int(width - left), int(height - top)]
    spec = {"format": FORMAT_VERSION, "source_sha256": file_hash(path), "crop_xyxy": crop,
            "focal_px": focal, "eyes": []}
    rows, masks = [], []
    dimensions = (height - 2 * top, width - 2 * left)
    for side, (view, coords, fit) in zip(("left", "right"), eyes, strict=True):
        xy = (matrix @ (view.center / view.center[2]))[:2] + .5 - [left, top]
        major = fit["radius_px"]
        minor = float(major * np.cos(np.deg2rad(fit["tilt_deg"])))
        y, x = (coords - [left, top]).T[::-1]
        mask = np.zeros(dimensions, dtype=np.uint8)
        mask[y, x] = 255
        if not cv2.erode(mask, np.ones((13, 13), np.uint8)).any():
            raise ValueError(f"The {side} corneal mask is empty after the author's erosion.")
        params = [*xy.tolist(), major, minor]
        name = f"mask-{side}.png"
        masks.append((name, mask))
        rows.append({"file_path": "frame.png", "mask_path": name, "ellipse_params": params,
                     "transform_matrix": CAMERA_POSE, "fl_x": focal, "order": f"{side}_eye"})
        spec["eyes"].append({"side": side, "native_samples": len(coords),
                             "ellipse_params": params, "mask_pixels": coords.tolist()})
    with product(output, spec) as dest:
        if dest is not None:
            Image.fromarray(rgb[top:height-top, left:width-left]).save(dest / "frame.png")
            for name, mask in masks:
                Image.fromarray(mask).save(dest / name)
            metadata = {"image_height": int(dimensions[0]), "image_width": int(dimensions[1]), "frames": rows}
            write_json(dest / "transforms_train.json", metadata)
            write_json(dest / "transforms_test.json", metadata)


def stage(workspace, gallery, output):
    stills = read_json(gallery)["stills"]
    film = workspace / "work/film-stills/faceolat-demo"
    archived = read_json(film / "predictions.json")["stills"]
    shots = selected_shots(film)
    if not stills.keys() <= shots.keys() or not stills.keys() <= archived.keys():
        raise ValueError("The workstation is missing scenes selected by the requested gallery.")

    records = {}
    previous = Path.cwd()
    try:
        os.chdir(workspace)
        sys.path.insert(0, str(workspace / "work/real-data-pilot"))
        from split_limbus_models import load_ellseg

        torch.set_num_threads(2)
        cv2.setNumThreads(1)
        with workspace_lock(output), torch.inference_mode(), mp.solutions.face_mesh.FaceMesh(
                static_image_mode=True, refine_landmarks=True, max_num_faces=1) as mesh:
            segment = load_ellseg()
            for key, row in stills.items():
                ident(key)
                counts = row["native_samples"]
                entry = {k: row[k] for k in ("title", "year", "role", "source_credit", "native_samples")}
                records[key] = entry
                if counts is None:
                    entry.update(status="unavailable", reason="The archived gallery has no qualified binocular fit.")
                    continue
                shot = shots[key]
                path = Path(shot["path"]).resolve()
                if path != Path(archived[key]["source"]).resolve():
                    raise ValueError(f"The selected still for {key} changed since the archived film inference.")
                box = shot.get("roi")
                prior_name = None if box is not None else key
                if box is None:
                    box = roi(key)
                if box is None:
                    entry.update(status="unavailable", reason="A portrait region could not be selected.")
                    continue
                try:
                    stage_still(path, box, prior_name, mesh, segment, counts, output / key)
                except (ValueError, cv2.error) as error:
                    entry.update(status="unavailable", reason=str(error))
                else:
                    entry.update(status="staged", source_sha256=file_hash(path))
                print(key, entry["status"], entry.get("reason", ""), flush=True)
            write_json(output / "index.json", {"stills": records})
    finally:
        os.chdir(previous)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=Path, help="Workstation checkout with staged film media and iris weights")
    parser.add_argument("output", type=Path)
    parser.add_argument("--gallery", type=Path, default=Path("project-results/demos/predictions.json"))
    args = parser.parse_args()
    stage(args.workspace.resolve(), args.gallery.resolve(), args.output.resolve())


if __name__ == "__main__":
    main()
