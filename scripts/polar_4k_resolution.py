"""Measure native eye sampling against reserved lights in the 4K POLAR take."""

import argparse
from pathlib import Path
import sys

import cv2
import mediapipe as mp
import numpy as np
import torch

from reverse_cinematography.io import write_json
from reverse_cinematography.optics import reflect
from reverse_cinematography.sphere import angular
from scripts.cornea_pose_calibration import camera_rays, pose_seeds, refine_pose, spread_indices
from scripts.polar_calibration_audit import fold_lamp, lamp_table, limbus_geometry, robust_rotation, target, upright
from scripts.polar_native_glint_audit import detect


FACTORS = (1, 2, 4, 8)


@torch.inference_mode()
def run(take, output):
    sys.path.insert(0, str(Path("work/real-data-pilot").resolve()))
    from split_limbus_models import load_ellseg

    torch.set_num_threads(3)
    cv2.setNumThreads(2)
    segment = load_ellseg()
    with mp.solutions.face_mesh.FaceMesh(static_image_mode=True, refine_landmarks=True, max_num_faces=1) as mesh:
        image, reference, _old, intrinsics, geometry = limbus_geometry(take, mesh, segment)
    eyes = [pose_seeds(eye) for eye in geometry]
    inverse = np.linalg.inv(intrinsics)
    rows = [{"lamp": name, "az": az, "el": el, "reserved": fold_lamp(name)} for name, az, el in lamp_table()]
    expected = target(rows)
    detected = np.full((len(geometry), len(rows), len(FACTORS), 2), np.nan)
    for i, row in enumerate(rows):
        frame = upright(take / row["lamp"])
        for side, eye in enumerate(geometry):
            x0, y0, _x1, _y1 = eye["box"]
            crop = np.asarray(frame.crop(eye["box"]), dtype=np.float32) / 255
            for j, factor in enumerate(FACTORS):
                point = detect(crop, eye["aperture"], factor)
                if point is not None:
                    detected[side, i, j] = point + [x0, y0]
    calibration = np.array([row["reserved"] for row in rows])
    choices, registration_rays, registration_labels = [], [], []
    for side, (position, axes) in enumerate(eyes):
        eligible = np.flatnonzero(calibration & np.isfinite(detected[side, :, 0]).all(1))
        points = camera_rays(detected[side, eligible, 0], inverse)
        rays, valid = reflect(points, position, axes[0])
        eligible, rays = eligible[valid], rays[valid]
        if len(eligible) < 4:
            raise ValueError(f"Only {len(eligible)} valid calibration reflections in eye {side}")
        lookup = spread_indices(expected[eligible], 8)
        choices.append(eligible[lookup])
        registration_rays.extend(rays[lookup])
        registration_labels.extend(expected[eligible[lookup]])
    rotation = robust_rotation(np.asarray(registration_rays), np.asarray(registration_labels))
    test = ~calibration
    errors = np.full((len(geometry), len(rows), len(FACTORS)), np.nan)
    for side, eye in enumerate(geometry):
        selected = choices[side]
        fitted, _ = refine_pose(detected[side, selected, 0], expected[selected], intrinsics, eye, rotation, "joint")
        for j, factor in enumerate(FACTORS):
            keep = np.flatnonzero(test & np.isfinite(detected[side, :, j]).all(1))
            rays, passing = reflect(camera_rays(detected[side, keep, j], inverse), *fitted)
            errors[side, keep[passing], j] = angular(rotation.apply(rays[passing]), expected[keep[passing]])
    native = np.isfinite(errors[..., 0])
    summary = {}
    for j, factor in enumerate(FACTORS):
        mask = np.isfinite(errors[..., j])
        common = native & mask
        summary[str(factor)] = {"valid_glints": int(mask.sum()), "native_and_current": int(common.sum()),
                                "median_error_at_resolution": float(np.median(errors[..., j][common])) if common.any() else None,
                                "native_error_on_same_glints": float(np.median(errors[..., 0][common])) if common.any() else None}
    write_json(output, {"take": str(take), "reference": reference, "upright_raster": image.size,
                        "estimated_iris_diameter_px": [2 * eye["radius_px"] for eye in geometry],
                        "held_out_lamps": int(test.sum()), "eye_opportunities": int(test.sum() * len(geometry)),
                        "calibration_lamps": [[rows[i]["lamp"] for i in indexes] for indexes in choices],
                        "summary": summary})
    print(summary, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("take", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.take, args.output)


if __name__ == "__main__":
    main()
