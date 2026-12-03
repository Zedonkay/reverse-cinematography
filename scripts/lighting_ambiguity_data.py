"""Stage native POLAR face responses for matched-lighting comparisons."""

import argparse
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import torch

from reverse_cinematography.io import file_hash, product, read_json, srgb_to_linear, workspace_lock, write_json
from scripts.cornea_tasks_data import ASSETS, GEOMETRY
from scripts.polar_calibration_audit import lamp_table, upright


def mask_face(reference, eyes, mesh):
    height, width = reference.shape[:2]
    detected = mesh.process(reference).multi_face_landmarks
    if not detected:
        raise ValueError("Could not locate the reference face")
    points = np.asarray([(mark.x * width, mark.y * height) for mark in detected[0].landmark])
    oval = sorted({point for edge in mp.solutions.face_mesh.FACEMESH_FACE_OVAL for point in edge})
    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillConvexPoly(mask, cv2.convexHull(np.rint(points[oval]).astype(np.int32)), 1)
    for eye in eyes:
        left, top, right, bottom = eye["box"]
        mask[max(0, top):bottom, max(0, left):right] = 0
    if mask.sum() < 10_000:
        raise ValueError("Eye-masked reference face has insufficient support")
    return mask.astype(bool)


def stage(output):
    geometry = read_json(GEOMETRY)
    assets = read_json(ASSETS)["polar"]["subjects"]
    lamps = [name for name, _, _ in lamp_table()]
    cv2.setNumThreads(2)
    torch.set_float32_matmul_precision("highest")
    settings = {
        "code": file_hash(__file__), "geometry": file_hash(GEOMETRY),
        "assets": file_hash(ASSETS), "lamps": lamps,
    }
    with workspace_lock(output.parent), product(output, settings) as temp:
        if temp is None:
            return
        lookup = srgb_to_linear(np.arange(256, dtype=np.float32) / 255)
        subjects = {}
        with mp.solutions.face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1) as mesh:
            for person, view in sorted(geometry.items()):
                dirname = Path(assets[person]["path"])
                reference = np.asarray(upright(dirname / view["ref"]))
                height, width = reference.shape[:2]
                mask = mask_face(reference, view["eyes"], mesh)
                basis = torch.empty((len(lamps), int(mask.sum()), 3), dtype=torch.float32, device="cuda")
                for index, name in enumerate(lamps):
                    pixels = np.asarray(upright(dirname / name))
                    if pixels.shape != reference.shape:
                        raise ValueError(f"Encountered inconsistent native raster {dirname / name}")
                    basis[index].copy_(torch.from_numpy(lookup[pixels[mask]]))
                stable = basis.flatten(1)
                # Gram matrix retains every native pixel for pair matching and scoring.
                gram = (stable @ stable.T).cpu().numpy()
                np.save(temp / f"{person}-mask.npy", mask, allow_pickle=False)
                np.save(temp / f"{person}-rgb.npy", basis.half().cpu().numpy(), allow_pickle=False)
                np.save(temp / f"{person}-gram.npy", gram, allow_pickle=False)
                subjects[person] = {"raster_hw": [height, width], "masked_face_pixels": int(mask.sum())}
                print(f"{person}: {int(mask.sum()):,} native, non-eye face pixels × {len(lamps)} lamps", flush=True)
        write_json(temp / "subjects.json", subjects)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    stage(args.output.resolve())


if __name__ == "__main__":
    main()
