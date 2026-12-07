"""Reconstruct RGB stereo input for the frozen paper-scale POLAR trial splits."""

import argparse
from pathlib import Path

import numpy as np

from reverse_cinematography import corneal_stereo as stereo
from reverse_cinematography import optics
from reverse_cinematography.io import file_hash, linear_to_srgb, product, read_json, workspace_lock, write_json
from reverse_cinematography.sphere import AXES, RGB
from scripts.cornea_pose_calibration import pose_seeds
from scripts.cornea_tasks_data import GEOMETRY
from scripts.lighting_ambiguity_trials import EYE_STUDY

GRID = (32, 32)
EXTENT = (np.pi / 2, np.pi / 2)
MODES = ("portrait-independent", "portrait-simple-stereo", "portrait-epipolar",
         "portrait-epipolar-matched")
FIXED_DEPTH_MM = 1000.
MAX_SHIFT = 5


def measured_eye(person, side, eye, intrinsics):
    pixels = np.asarray(eye["pixels_yx"])[:, ::-1] + eye["box"][:2]
    center, options = pose_seeds(eye)
    view = stereo.trace(pixels, intrinsics, center, options[0])
    samples = np.load(EYE_STUDY / "native-basis" / f"{person}-{side}.npy")
    return view, samples[:, view.indices].astype(np.float32)


def aligned_channels(left, right):
    luma_a, luma_b = left[..., :3] @ RGB, right[..., :3] @ RGB
    mask_a, mask_b = left[..., 3] > 0, right[..., 3] > 0
    shift, score, valid = stereo.correspond(luma_a, luma_b, mask_a, mask_b, MAX_SHIFT)
    reverse, _, reverse_valid = stereo.correspond(luma_b, luma_a, mask_b, mask_a, MAX_SHIFT)
    column = np.clip(np.arange(GRID[1]) + shift, 0, GRID[1] - 1)
    back = np.take_along_axis(reverse, column, axis=2)
    consistent = np.take_along_axis(reverse_valid, column, axis=2)
    valid &= consistent & (abs(shift + back) <= 1)
    rgb = np.take_along_axis(right[..., :3], column[..., None], axis=2)
    return np.concatenate([rgb * valid[..., None], (score * valid)[..., None]], axis=-1)


def eye_image(values, mapping):
    weights, measured = mapping
    mapped = np.einsum("ijc->jic", values).reshape(values.shape[1], -1)
    flat = (weights @ mapped).reshape(*GRID, len(values), 3).transpose(2, 0, 1, 3)
    mask = np.broadcast_to(measured, (len(values), *GRID))[..., None]
    return np.concatenate([linear_to_srgb(flat), mask], axis=-1)


def render_person(ids, illumination, record, person, arrays):
    camera = np.array(record["K"])
    eyes = sorted((measured_eye(person, side, eye, camera) for side, eye in enumerate(record["eyes"])),
                  key=lambda sample: sample[0].center[0])
    frame = stereo.stereo_frame(*(view for view, _ in eyes))
    projected = []
    for view, _ in eyes:
        coordinates = (stereo.spherical_coordinates(view.directions * AXES),
                       stereo.central_coordinates(view, frame, FIXED_DEPTH_MM),
                       stereo.epipolar_coordinates(view, frame))
        projected.append([stereo.raster_weights(xy, GRID, EXTENT) for xy in coordinates])
    stats = {"native_samples": [int(len(view.pixels)) for view, _ in eyes],
             "limbus_baseline_mm": float(np.linalg.norm(eyes[1][0].center - eyes[0][0].center)),
             "overlap_fraction": [float(np.mean(left[1] & right[1]))
                                  for left, right in zip(*projected, strict=True)]}
    confidence_support = np.zeros(len(ids), dtype=np.float32)
    for start in range(0, len(ids), 192):
        group = ids[start:start + 192]
        light = np.asarray(illumination[group], dtype=np.float32)
        values = [np.einsum("lpc,nlc->npc", basis, light, optimize=True).clip(0, 1) for _, basis in eyes]
        for index, name in enumerate(MODES[:3]):
            left, right = [eye_image(rgb, mapping[index]) for rgb, mapping in zip(values, projected, strict=True)]
            images = np.concatenate([left, right, np.zeros_like(left)], axis=-1)
            arrays[name][group] = (images.transpose(0, 3, 1, 2).clip(0, 1) * 255).round().astype(np.uint8)
            if name == "portrait-epipolar":
                images[..., 8:] = aligned_channels(left, right)
                confidence_support[start:start + len(group)] = (images[..., -1] > 0).mean(axis=(1, 2))
                arrays[MODES[-1]][group] = (images.transpose(0, 3, 1, 2).clip(0, 1) * 255).round().astype(np.uint8)
    return stats, confidence_support


def stage(source, root, fold):
    src = source / "trials" / f"fold-{fold}"
    basis_dir = EYE_STUDY / "native-basis"
    spec = {"source": read_json(src / "provenance.json")["signature"],
            "geometry": file_hash(GEOMETRY), "basis": file_hash(basis_dir / "provenance.json"),
            "rasterizer": file_hash(stereo.__file__), "trace": file_hash(optics.__file__),
            "code": file_hash(__file__), "grid": GRID, "fields": list(MODES),
            "central_plane_mm": FIXED_DEPTH_MM, "maximum_correspondence_shift": MAX_SHIFT,
            "gaze_sign": "Prior favoring the camera-facing axis. No held-out labels."}
    rows = read_json(src / "rows.json")
    illumination = np.load(src / "illumination.npy", mmap_mode="r")
    people = np.asarray([row["person"] for row in rows])
    with product(root / "stereo" / f"fold-{fold}", spec) as staged:
        if staged is None:
            return
        geometry = read_json(GEOMETRY)
        arrays = {name: np.lib.format.open_memmap(staged / f"{name}.npy", "w+", dtype=np.uint8,
                                                 shape=(len(rows), 12, *GRID)) for name in MODES}
        support = np.zeros(len(rows), dtype=np.float32)
        stats = {}
        for person in np.unique(people):
            ids = np.flatnonzero(people == person)
            stats[person], support[ids] = render_person(ids, illumination, geometry[person], person, arrays)
            stats[person]["median_consistent_correspondence_fraction"] = float(np.median(support[ids]))
            print(f"Fold {fold} · {person}: {len(ids):,} RGB pairs from each approach", flush=True)
        for array in arrays.values():
            array.flush()
        np.save(staged / "correspondence_support.npy", support)
        write_json(staged / "registration.json", stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("--fold", type=int, choices=range(1, 6), required=True)
    args = parser.parse_args()
    with workspace_lock(args.root / "stereo" / f"fold-{args.fold}-lock"):
        stage(args.source, args.root, args.fold)


if __name__ == "__main__":
    main()
