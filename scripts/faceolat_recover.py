"""Recover independent and stereo corneal images from a native FaceOLAT frame."""

import argparse
from pathlib import Path
import sys
from xml.etree import ElementTree as ET

import cv2
import mediapipe as mp
import numpy as np
from PIL import Image
import torch

from reverse_cinematography import corneal_stereo as stereo
from reverse_cinematography.io import write_json
from reverse_cinematography.optics import DEFAULT_FIT, ellipse, gaze_axis
from reverse_cinematography.sphere import AXES
from scripts.polar_calibration_audit import EYES


def intrinsics(xml, camera):
    root = ET.parse(xml).getroot()
    node = root.find(f".//camera[@label='{camera}']")
    if node is None or node.find("transform") is None:
        raise ValueError(f"No pose calibration for {camera}")
    sensor = root.find(f".//sensor[@id='{node.attrib['sensor_id']}']/calibration[@class='adjusted']")
    if sensor is None:
        raise ValueError(f"No lens calibration for {camera}")
    dimensions = sensor.find("resolution").attrib
    width, height = int(dimensions["width"]), int(dimensions["height"])
    focal = float(sensor.findtext("f"))
    cx = width / 2 + float(sensor.findtext("cx", 0))
    cy = height / 2 + float(sensor.findtext("cy", 0))
    matrix = np.array([[focal + float(sensor.findtext("b1", 0)), float(sensor.findtext("b2", 0)), cx],
                       [0., focal, cy], [0., 0., 1.]])
    # Metashape reverses the labels of the two OpenCV tangential terms.
    distortion = np.array([float(sensor.findtext(name, 0)) for name in ("k1", "k2", "p2", "p1", "k3")])
    if not (focal > 0 and 0 < cx < width and 0 < cy < height):
        raise ValueError(f"Implausible native lens calibration for {camera}")
    return matrix, distortion, (width, height)


def lamps_in_camera(xml, camera, metadata):
    """Convert the published lamp positions to the camera's metric OpenCV frame."""
    root = ET.parse(xml).getroot()
    pose = root.findtext(f".//camera[@label='{camera}']/transform")
    stage = root.find(".//chunk/transform")
    if pose is None or stage is None:
        raise ValueError(f"No metric camera-to-stage transform for {camera}")
    local = np.fromstring(pose, sep=" ").reshape(4, 4)
    rotation = np.fromstring(stage.findtext("rotation"), sep=" ").reshape(3, 3)
    translation = np.fromstring(stage.findtext("translation"), sep=" ")
    scale = float(stage.findtext("scale"))
    axes = rotation @ local[:3, :3]
    if not np.allclose(axes.T @ axes, np.eye(3), atol=1e-5) or np.linalg.det(axes) < 0 or scale <= 0:
        raise ValueError(f"Invalid metric camera-to-stage transform for {camera}")
    camera_m = translation + scale * (rotation @ local[:3, 3])
    lamps = np.asarray(metadata["light_positions"], dtype=np.float64)
    if lamps.shape != (331, 3) or not np.isfinite(lamps).all():
        raise ValueError("Expected 331 finite FaceOLAT lamp positions")
    return (lamps - 1000 * camera_m) @ axes


def undistort(points, matrix, distortion):
    normal = (np.c_[points, np.ones(len(points))] @ np.linalg.inv(matrix).T)[:, :2]
    ideal = cv2.undistortPoints(normal.reshape(-1, 1, 2), np.eye(3), distortion).reshape(-1, 2)
    return ideal @ matrix[:2, :2].T + matrix[:2, 2]


def fit_eye(rgb, landmarks, key, lid, matrix, distortion, segment, assume_camera_gaze):
    landmark = landmarks[key]
    radius = np.median(np.linalg.norm(landmarks[key + 1:key + 5] - landmark, axis=1))
    if radius < 8:
        raise ValueError("Too few native pixels across the limbus")
    half = int(np.ceil(3.2 * radius))
    origin = np.rint(landmark).astype(int) - half
    end = origin + 2 * half + 1
    if np.any(origin < 0) or np.any(end > rgb.shape[1::-1]):
        raise ValueError("An eye window extends beyond the camera raster")
    left, top = origin
    right, bottom = end
    eye = rgb[top:bottom, left:right]
    _, boundary = segment(eye)
    boundary = np.asarray(boundary)
    config = dict(DEFAULT_FIT, min_radius_px=8., max_residual_px=5., min_arc_fraction=.4, max_tilt_deg=70.)
    center, minor, tilt, stats = ellipse(undistort(boundary + origin, matrix, distortion), matrix, config)
    if np.linalg.norm(boundary.mean(axis=0) + origin - landmark) > .6 * radius:
        raise ValueError("Limbus fit disagrees with the iris location")
    if not .55 * radius <= stats["radius_px"] <= 1.6 * radius:
        raise ValueError("Limbus fit disagrees with the iris scale")
    lids = np.zeros(eye.shape[:2], np.uint8)
    limbus = np.zeros_like(lids)
    cv2.fillPoly(lids, [np.rint(landmarks[list(lid)] - origin).astype(np.int32)], 1)
    cv2.fillConvexPoly(limbus, np.rint(boundary).astype(np.int32), 1)
    y, x = np.nonzero(lids & limbus)
    raw = np.c_[x, y] + origin
    gaze = {"gaze_xy": -center[:2]} if assume_camera_gaze else {}
    axis = gaze_axis(center, minor, tilt, gaze, config)
    view = stereo.trace(undistort(raw, matrix, distortion), matrix, center, axis)
    raw = raw[view.indices]
    if len(raw) == 0:
        raise ValueError("No native corneal samples survived reflection tracing")
    return view, raw, stats


def recover(reference, xml, camera, output, segment, assume_camera_gaze=False):
    matrix, distortion, size = intrinsics(xml, camera)
    with Image.open(reference) as image:
        if image.size != size:
            raise ValueError(f"Calibration expects {size}, found {image.size}")
        rgb = np.asarray(image.convert("RGB"))
    proxy = cv2.resize(rgb, tuple(round(a * 1024 / max(size)) for a in size), interpolation=cv2.INTER_AREA)
    with mp.solutions.face_mesh.FaceMesh(static_image_mode=True, refine_landmarks=True, max_num_faces=1) as mesh:
        detected = mesh.process(proxy).multi_face_landmarks
    if not detected:
        raise ValueError("No face was detected in the native reference")
    landmarks = np.array([(p.x * size[0], p.y * size[1]) for p in detected[0].landmark])
    eyes = sorted((fit_eye(rgb, landmarks, *side, matrix, distortion, segment, assume_camera_gaze)
                   for side in EYES),
                  key=lambda eye: eye[0].center[0])
    frame = stereo.stereo_frame(*(eye[0] for eye in eyes))
    output.mkdir(parents=True, exist_ok=True)
    metadata = []
    for side, (view, pixels, fit) in zip(("left", "right"), eyes, strict=True):
        x, y = pixels.T
        samples = rgb[y, x]
        np.savez_compressed(output / f"{side}-native.npz", pixels_xy=pixels, rgb=samples,
                            surface_mm=view.points, directions=view.directions, optical_axis=view.outward,
                            center_mm=view.center)
        independent = stereo.spherical_coordinates(view.directions * AXES)
        charts = {
            "independent": (independent, (512, 1024), (np.pi, np.pi / 2), True),
            "epipolar": (stereo.epipolar_coordinates(view, frame), (512, 512), (np.pi / 2, np.pi / 2), False),
            "simple": (stereo.central_coordinates(view, frame, 1000.), (512, 512), (np.pi / 2, np.pi / 2), False),
        }
        coverage = {}
        for name, (coordinates, shape, extent, wrap) in charts.items():
            matrix_splat, mask = stereo.raster_weights(coordinates, shape, extent, wrap=wrap)
            recovered = np.rint(matrix_splat @ samples.astype(np.float32)).astype(np.uint8).reshape(*shape, 3)
            rgba = np.dstack((recovered, np.uint8(mask) * 255))
            Image.fromarray(rgba).save(output / f"{side}-{name}.png")
            coverage[name] = int(mask.sum())
        metadata.append({"side": side, "samples": len(pixels), "fit": fit, "supported_cells": coverage})
    write_json(output / "recovery.json", {"reference": str(reference), "camera": camera, "size_wh": size,
                                         "matrix": matrix.tolist(), "distortion_opencv": distortion.tolist(),
                                         "camera_facing_sign_prior": assume_camera_gaze,
                                         "eyes": metadata})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("xml", type=Path)
    parser.add_argument("camera")
    parser.add_argument("output", type=Path)
    parser.add_argument("--assume-camera-gaze", action="store_true",
                        help="Use the camera-facing gaze branch for a staging check")
    args = parser.parse_args()
    sys.path.insert(0, str(Path("work/real-data-pilot").resolve()))
    from split_limbus_models import load_ellseg

    with torch.inference_mode():
        recover(args.reference, args.xml, args.camera, args.output, load_ellseg(), args.assume_camera_gaze)


if __name__ == "__main__":
    main()
