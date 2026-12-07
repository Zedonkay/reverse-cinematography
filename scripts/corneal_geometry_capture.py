"""Export confidence-gated sparse scene geometry from the measured two-eye images."""

import argparse
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from reverse_cinematography import corneal_stereo as stereo
from reverse_cinematography.io import read_json, write_json
from reverse_cinematography.sphere import angular
from scripts.cornea_pose_calibration import pose_seeds
from scripts.eyenerf_native_resolution import metadata_pose


def measure(source, rows, recovered):
    views = []
    for row in rows:
        mask = cv2.imread(str(source / row["mask_path"]), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise FileNotFoundError(source / row["mask_path"])
        y, x = np.where(mask > 0)
        intrinsics, pose = metadata_pose(row)
        center, axes = pose_seeds(pose)
        views.append(stereo.trace(np.c_[x, y], intrinsics, center, axes[0]))
    views.sort(key=lambda v: v.center[0])
    frame = stereo.stereo_frame(*views)
    middle, basis = frame
    with np.load(recovered / "correspondence.npz") as match:
        row, column = np.where(match["measured"])
        destination = match["right_column"][row, column]
        confidence = match["confidence"][row, column]
        shape = match["measured"].shape
    rays = []
    for view, index in zip(views, (column, destination), strict=True):
        weights, _ = stereo.raster_weights(stereo.epipolar_coordinates(view, frame), shape, (np.pi / 2, np.pi / 2))
        field = (weights @ np.column_stack([view.points, view.directions])).reshape(*shape, 6)
        rays.append((field[row, index, :3], field[row, index, 3:]))
    left, right = rays
    xyz, gap, distances = stereo.triangulate(*left, *right)
    xyz = (xyz - middle) @ basis.T
    parallax = angular(left[1], right[1])
    forward = np.min(distances, axis=1) > 0
    # Reject rows with little angular leverage or rays that remain widely
    # separated. Every retained coordinate is still subject to pose error.
    accepted = forward & (parallax >= 1.5) & (gap <= 10) & (xyz[:, 2] >= 100) & (xyz[:, 2] < 3000)
    rgb = cv2.imread(str(recovered / "left-epipolar.png"), cv2.IMREAD_UNCHANGED)
    if rgb is None:
        raise FileNotFoundError(recovered / "left-epipolar.png")
    colors = (rgb[row, column, :3][:, ::-1] / 257).round().astype(np.uint8)
    stats = {"mutual_rgb_matches": int(len(row)), "forward_points": int(forward.sum()),
             "retained_points": int(accepted.sum()), "minimum_parallax_degrees": 1.5,
             "maximum_ray_gap_mm": 10., "forward_range_mm": [100, 3000]}
    if accepted.any():
        stats["retained_median_ray_gap_mm"] = float(np.median(gap[accepted]))
        stats["retained_depth_quantiles_mm"] = np.quantile(xyz[accepted, 2], [.1, .5, .9]).tolist()
    return xyz[accepted], colors[accepted], row[accepted], column[accepted], confidence[accepted], stats


def write_cloud(path, points, color):
    header = ("ply\nformat ascii 1.0\ncomment corneal stereo, coordinates in mm\n"
              + f"element vertex {len(points)}\nproperty float x\nproperty float y\nproperty float z\n"
              + "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
    with path.open("w") as out:
        out.write(header)
        np.savetxt(out, np.column_stack([points, color]), fmt="%.4f %.4f %.4f %d %d %d")


def run(source, recovered, destination):
    destination.mkdir(parents=True, exist_ok=True)
    groups = defaultdict(list)
    for row in read_json(source / "selection.json")["eyes"]:
        groups[row["file_path"]].append(row)
    results = []
    for record in read_json(recovered / "captures.json"):
        name = record["image"]
        folder = recovered / record["rasters"]
        scene = destination / record["rasters"]
        scene.mkdir(parents=True, exist_ok=True)
        points, colors, row, column, confidence, stats = measure(source, groups[name], folder)
        write_cloud(scene / "sparse-cornea.ply", points, colors)
        np.savez_compressed(scene / "points.npz", xyz_mm=points, rgb=colors, epipolar_row=row, left_column=column,
                            confidence=confidence)
        results.append(dict(stats, image=name, point_cloud=str(scene.relative_to(destination) / "sparse-cornea.ply")))
    write_json(destination / "captures.json", {
        "coordinate_system": "estimated limbus midpoint and stereo basis, millimeters",
        "validation": "Image correspondence and ray consistency only. No surveyed 3D coordinates in this archive.",
        "photos": results,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("recovered", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    run(args.source, args.recovered, args.destination)


if __name__ == "__main__":
    main()
