"""Extract the original corneal images and reproduce the two-eye box procedure."""

import argparse
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

from reverse_cinematography import corneal_stereo as stereo
from reverse_cinematography.io import read_json, write_json
from reverse_cinematography.optics import DEFAULT_FIT, ellipse
from reverse_cinematography.sphere import AXES, RGB
from scripts.cornea_pose_calibration import pose_seeds
from scripts.eyenerf_native_resolution import metadata_pose

BOX_LIMBUS = (
    [(57, 34), (57, 45), (59, 54), (64, 63), (72, 71), (81, 76), (92, 80),
     (101, 81), (112, 77), (124, 71), (134, 61), (138, 51), (139, 42)],
    [(486, 36), (485, 47), (488, 57), (494, 65), (504, 72), (516, 77),
     (527, 79), (538, 75), (547, 71), (555, 65), (562, 57), (565, 47),
     (565, 34), (562, 26)],
)
BOX_MATCHES = np.array([
    [[89, 43], [508, 40]], [[100, 40], [519, 38]], [[111, 42], [531, 40]],
    [[102, 47], [522, 45]], [[90, 54], [510, 52]], [[110, 53], [531, 51]],
    [[101, 60], [522, 60]],
], dtype=float)
BOX_EDGES = [(0, 1), (1, 2), (2, 3), (3, 0), (0, 4), (4, 6), (6, 5), (5, 2), (3, 6)]


def write_rgb(path, image, support):
    rgb16 = (image.clip(0, 1) * 65535).round().astype(np.uint16)
    rgba = np.dstack([rgb16[..., ::-1], support.astype(np.uint16) * 65535])
    if not cv2.imwrite(str(path), rgba):
        raise OSError(f"Writing {path} failed")


def recover(pixels, image, intrinsics, center, axis):
    view = stereo.trace(pixels, intrinsics, center, axis)
    x, y = view.pixels.T.astype(int)
    return view, (image[y, x] / np.iinfo(image.dtype).max).astype(np.float32)


def images(view, values, frame):
    views = {
        "panorama": (stereo.spherical_coordinates(view.directions * AXES), (128, 256), (np.pi, np.pi / 2)),
        "retinal": (stereo.gaze_coordinates(view), (80, 80), (np.pi / 8, np.pi / 8)),
        "epipolar": (stereo.epipolar_coordinates(view, frame), (128, 128), (np.pi / 2, np.pi / 2)),
        "simple": (stereo.central_coordinates(view, frame, 1000.), (128, 128), (np.pi / 2, np.pi / 2)),
    }
    results = {}
    for name, (coords, shape, extent) in views.items():
        weights, support = stereo.raster_weights(coords, shape, extent, wrap=name == "panorama")
        results[name] = ((weights @ values).reshape(*shape, 3), support)
    return results


def extract(output, eyes):
    frame = stereo.stereo_frame(*(view for view, _ in eyes))
    tiles = [images(view, pixels, frame) for view, pixels in eyes]
    output.mkdir(parents=True, exist_ok=True)
    for side, eye in zip(("left", "right"), tiles, strict=True):
        for name, (rgb, measured) in eye.items():
            write_rgb(output / f"{side}-{name}.png", rgb, measured)
    (left, support_l), (right, support_r) = [tile["epipolar"] for tile in tiles]
    luma_l, luma_r = left @ RGB, right @ RGB
    forward, quality, valid = stereo.correspond(luma_l, luma_r, support_l, support_r, 20)
    reverse, _, reverse_valid = stereo.correspond(luma_r, luma_l, support_r, support_l, 20)
    columns = np.clip(np.arange(left.shape[1]) + forward, 0, left.shape[1] - 1)
    valid &= np.take_along_axis(reverse_valid, columns, axis=1)
    valid &= abs(forward + np.take_along_axis(reverse, columns, axis=1)) <= 1
    aligned = np.take_along_axis(right, columns[..., None], axis=1) * valid[..., None]
    write_rgb(output / "right-matched-to-left.png", aligned, valid)
    np.savez_compressed(output / "correspondence.npz", measured=valid, right_column=columns,
                        confidence=quality * valid)
    return tiles, {
        "native_samples": [len(view.pixels) for view, _ in eyes],
        "limbus_baseline_mm": float(np.linalg.norm(eyes[1][0].center - eyes[0][0].center)),
        "limbus_centers_opencv_mm": [view.center.tolist() for view, _ in eyes],
        "optical_axes_opencv": [view.outward.tolist() for view, _ in eyes],
        "overlap": {kind: float(np.mean(tiles[0][kind][1] & tiles[1][kind][1])) for kind in ("epipolar", "simple")},
        "consistent_correspondence_fraction": float(valid.mean()),
    }


def archive(source, output):
    pairs = defaultdict(list)
    for row in read_json(source / "selection.json")["eyes"]:
        pairs[row["file_path"]].append(row)
    results = []
    for name, rows in sorted(pairs.items()):
        if len(rows) != 2:
            raise ValueError(f"Expected two eye entries in {name}")
        bgr = cv2.imread(str(source / name), cv2.IMREAD_UNCHANGED)
        if bgr is None:
            raise FileNotFoundError(source / name)
        eyes = []
        for row in rows:
            mask = cv2.imread(str(source / row["mask_path"]), cv2.IMREAD_GRAYSCALE)
            if mask is None or mask.shape != bgr.shape[:2]:
                raise ValueError(f"Missing or invalid aperture in {row['mask_path']}")
            y, x = np.nonzero(mask)
            intrinsics, geometry = metadata_pose(row)
            center, axes = pose_seeds(geometry)
            eyes.append(recover(np.c_[x, y], bgr[..., ::-1], intrinsics, center, axes[0]))
        eyes.sort(key=lambda eye: eye[0].center[0])
        path = Path(name)
        target = output / path.parent / path.stem
        _, result = extract(target, eyes)
        results.append(dict(result, image=name, intrinsics=intrinsics.tolist(),
                            rasters=str(target.relative_to(output))))
    write_json(output / "captures.json", results)


def box_pose(rgb, focal):
    intrinsics = np.array([[focal, 0, 312.], [0, focal, 51.], [0, 0, 1.]])
    fitting = dict(DEFAULT_FIT, min_arc_fraction=.4, max_tilt_deg=75.)
    y, x = np.mgrid[:rgb.shape[0], :rgb.shape[1]]
    # The published crop cuts off the upper limbus. Exclude the overlying eyelids.
    thresholds = ((-0.04, 30.), (-0.24, 35.))
    eyes = []
    for side, points in enumerate(BOX_LIMBUS):
        center, minor, tilt, _ = ellipse(np.array(points), intrinsics, fitting)
        _, axes = pose_seeds({"position": center, "minor": minor, "tilt": tilt})
        axis = axes[np.argmax(axes[:, 0] * (1 if side == 0 else -1))]
        slope, height = thresholds[side]
        cx = np.median(np.array(points)[:, 0])
        aperture = (abs(x - cx) < 50) & (y > height + slope * (x - cx)) & (y < 83)
        eyes.append(recover(np.c_[x[aperture], y[aperture]], rgb, intrinsics, center, axis))
    return eyes, intrinsics


def box_geometry(eyes, intrinsics):
    left, right = (stereo.trace(pixels, intrinsics, view.center, view.outward)
                   for pixels, (view, _) in zip(BOX_MATCHES.transpose(1, 0, 2), eyes, strict=True))
    if len(left.pixels) != len(BOX_MATCHES) or len(right.pixels) != len(BOX_MATCHES):
        raise ValueError("One or more marked corners are outside the fitted cornea")
    curves = [stereo.paper_curve(anchor, left.center, right.center, right.outward, intrinsics, 768)
              for anchor in left.points]
    errors = []
    for branches, mark in zip(curves, right.pixels, strict=True):
        points = branches[np.isfinite(branches).all(axis=-1)]
        errors.append(float(cKDTree(points).query(mark)[0]))
    points, gaps, ranges = stereo.triangulate(left.points, left.directions, right.points, right.directions)
    return points, curves, {"epipolar_curve_error_px": errors, "ray_gap_mm": gaps.tolist(),
                            "ray_distance_mm": ranges.tolist(), "camera_points_mm": points.tolist(),
                            "raw_row_error_px": abs(left.pixels[:, 1] - right.pixels[:, 1]).tolist()}


def box_figure(rgb, tiles, points, curves, destination):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure = plt.figure(figsize=(14, 11), layout="constrained")
    grid = figure.add_gridspec(4, 2, height_ratios=(1, 1, 1, 1.5))
    palette = plt.cm.tab10.colors
    first = figure.add_subplot(grid[0, :])
    first.imshow(rgb)
    first.set_title("Published capture and independently marked box corners", fontsize=17)
    first.axis("off")
    second = figure.add_subplot(grid[1, :])
    second.imshow(rgb)
    for index, (pair, branches) in enumerate(zip(BOX_MATCHES, curves, strict=True)):
        first.scatter(pair[:, 0], pair[:, 1], color=palette[index], s=20, edgecolors="white", linewidth=.4)
        for branch in branches:
            second.plot(branch[:, 0], branch[:, 1], color=palette[index], linewidth=1)
        second.scatter(*pair[1], color=palette[index], s=25, edgecolors="white", linewidth=.5)
    second.set(xlim=(468, 584), ylim=(90, 7), title="Right cornea with left-to-right epipolar curves")
    second.title.set_fontsize(17)
    second.axis("off")
    for side in range(2):
        ax = figure.add_subplot(grid[2, side])
        rgb_map, support = tiles[side]["panorama"]
        ax.imshow(rgb_map, alpha=support.astype(float))
        ax.set(xlim=(64, 192), ylim=(111, 16))
        ax.set_title(f"Recovered {'left' if side == 0 else 'right'} panorama", fontsize=17)
        ax.axis("off")
    for side, (x_axis, y_axis) in enumerate(((0, 1), (0, 2))):
        ax = figure.add_subplot(grid[3, side])
        for a, b in BOX_EDGES:
            ax.plot(points[[a, b], x_axis], points[[a, b], y_axis], color="#315790", linewidth=1.8)
        ax.scatter(points[:, x_axis], points[:, y_axis], color=palette[:len(points)], zorder=4)
        ax.set(xlabel="Horizontal (mm)", ylabel=("Vertical (mm)" if side == 0 else "Camera depth (mm)"))
        ax.set_title("Triangulated points · " + ("front" if side == 0 else "top"), fontsize=17)
        ax.set_aspect("equal", adjustable="datalim")
        if side == 0:
            ax.invert_yaxis()
    figure.savefig(destination, dpi=135)
    plt.close(figure)


def box(source, output):
    bgr = cv2.imread(str(source), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(source)
    if bgr.shape[:2] != (687, 625):
        raise ValueError("Use the 625 × 687 embedded Figure 19 graphic from page 16 of the PDF")
    rgb = bgr[:102, :, ::-1].copy()
    eyes, intrinsics = box_pose(rgb, 3500.)
    points, curves, nominal = box_geometry(eyes, intrinsics)
    tiles, result = extract(output, eyes)
    box_figure(rgb, tiles, points, curves, output / "figure19-recovery.png")
    sensitivity = {}
    for focal in (2400., 4800.):
        other_eyes, other_camera = box_pose(rgb, focal)
        _, _, sensitivity[str(focal)] = box_geometry(other_eyes, other_camera)
    write_json(output / "box.json", dict(result, calibration="Manual limbus arcs and gaze signs. Assumed intrinsics.",
                                        intrinsics=intrinsics.tolist(), corner_pixels=BOX_MATCHES.tolist(),
                                        limbus_arcs=BOX_LIMBUS, nominal=nominal, sensitivity=sensitivity))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("procedure", choices=("archive", "box"))
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    (archive if args.procedure == "archive" else box)(args.source, args.output)


if __name__ == "__main__":
    main()
