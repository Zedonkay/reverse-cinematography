"""Stage one continuous shot and a matched single-frame control for EyeNeRF."""

import argparse
import os
from pathlib import Path
import sys

import cv2
import mediapipe as mp
import numpy as np
from PIL import Image
import torch

from reverse_cinematography.io import file_hash, product, read_json, workspace_lock, write_json
from scripts.eyenerf_film import stage_still


def combine(frames, crop, destination):
    left, top, right, bottom = crop
    metadata = {"image_width": right - left, "image_height": bottom - top, "frames": []}
    spec = {"film_sequence_format": 1, "crop_xyxy": crop,
            "input_provenance": {source.stem: file_hash(staged / "provenance.json") for source, staged in frames}}
    with product(destination, spec) as folder:
        if folder is None:
            return
        for source, staged in frames:
            prior = read_json(staged / "provenance.json")["inputs"]
            old_x, old_y = prior["crop_xyxy"][:2]
            with Image.open(source) as frame:
                frame.convert("RGB").crop(crop).save(folder / source.name)
            parameters = read_json(staged / "transforms_train.json")["frames"]
            for eye, row in zip(prior["eyes"], parameters, strict=True):
                points = np.asarray(eye["mask_pixels"])
                mask = np.zeros((bottom - top, right - left), np.uint8)
                mask[points[:, 1] - top, points[:, 0] - left] = 255
                name = f"{source.stem}-{eye['side']}.png"
                Image.fromarray(mask).save(folder / name)
                row.update(file_path=source.name, mask_path=name)
                row["ellipse_params"][0] += old_x - left
                row["ellipse_params"][1] += old_y - top
                metadata["frames"].append(row)
        for split in ("train", "test"):
            write_json(folder / f"transforms_{split}.json", metadata)


def stage(frame_directory, workspace, output):
    paths = sorted(frame_directory.glob("frame-*.png"))
    if len(paths) < 2:
        raise ValueError("Supply at least two numbered PNG frames from one continuous shot.")
    width, height = 0, 0
    accepted, rejected = [], {}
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
            for path in paths:
                with Image.open(path) as source:
                    if width and source.size != (width, height):
                        raise ValueError("All frames must have the same native raster.")
                    width, height = source.size
                staged = output / "paired-masks" / path.stem
                try:
                    stage_still(path, [0, 0, width, height], None, mesh, segment, None, staged)
                except (ValueError, cv2.error) as exc:
                    rejected[path.name] = str(exc)
                else:
                    accepted.append((path, staged))
            if len(accepted) >= 2:
                provenance = [read_json(staged / "provenance.json")["inputs"] for _, staged in accepted]
                left = min(row["crop_xyxy"][0] for row in provenance)
                top = min(row["crop_xyxy"][1] for row in provenance)
                crop = [left, top, width - left, height - top]
                anchor_index = len(accepted) // 2
                combine(accepted, crop, output / "sequence")
                combine([accepted[anchor_index]], crop, output / "single-frame")
                measured = {frame.name: [eye["native_samples"] for eye in row["eyes"]]
                            for (frame, _), row in zip(accepted, provenance, strict=True)}
                centers = np.array([[eye["ellipse_params"][:2] for eye in row["eyes"]]
                                    for row in provenance])
                centers += np.array([row["crop_xyxy"][:2] for row in provenance])[:, None, :]
                displacement = np.linalg.norm(centers.mean(axis=1) - centers[0].mean(axis=0), axis=1)
                metadata = {"native_dimensions": [width, height], "crop_xyxy": crop, "frames": measured,
                            "anchor": accepted[anchor_index][0].name, "rejected": rejected,
                            "max_eye_midpoint_displacement_px": float(displacement.max())}
            else:
                metadata = {"frames": [p.name for p, _ in accepted], "rejected": rejected}
            write_json(output / "shot.json", metadata)
    finally:
        os.chdir(previous)
    if len(accepted) < 2:
        raise ValueError("Fewer than two frames had usable binocular corneal masks.")
    print(f"Staged {len(accepted)} of {len(paths)} frames and one matched single-frame control.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("frames", "workspace", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    stage(args.frames.resolve(), args.workspace.resolve(), args.output.resolve())
