"""Stage 4K POLAR RGB observations and LightMatch-compatible illumination pairs."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from reverse_cinematography import corneal_stereo as stereo
from reverse_cinematography.io import file_hash, product, read_json, srgb_to_linear, workspace_lock, write_json
from reverse_cinematography.optics import DEFAULT_FIT, ellipse, polygon_mask
from reverse_cinematography.sphere import AXES, xyz
from scripts.cornea_pose_calibration import pose_seeds
from scripts.paper_scale_lightmatch_data import partition, sh_basis
from scripts.polar_calibration_audit import camera_matrix, upright

ROOT = Path("work/corneal-hires-lightmatch")
SOURCE = Path("work/semester-project/polar-audited/inputs/027.json")
PANORAMAS = Path("/data/ishayu/datasets/reverse-cinematography-paper-scale/panoramas")
SIZE = 336
# Native upright pixels marked on the all-light reference. The aperture
# polygons follow the lids and the visible iris/sclera boundary.
ARC = (
    [(1168, 1900), (1169, 1912), (1173, 1926), (1184, 1939), (1201, 1947), (1217, 1953),
     (1236, 1955), (1254, 1951), (1268, 1944), (1284, 1933), (1290, 1918), (1293, 1903)],
    [(1853, 1917), (1853, 1931), (1859, 1947), (1869, 1959), (1883, 1968), (1899, 1974),
     (1918, 1976), (1936, 1972), (1951, 1964), (1962, 1951), (1971, 1936), (1974, 1923)],
)
APERTURE = (
    [(1167, 1889), (1198, 1886), (1239, 1887), (1272, 1890), (1298, 1898),
     (1295, 1926), (1275, 1952), (1234, 1961), (1201, 1957), (1171, 1942), (1162, 1916)],
    [(1845, 1916), (1867, 1906), (1903, 1908), (1940, 1914), (1977, 1924),
     (1979, 1944), (1964, 1967), (1938, 1981), (1902, 1980), (1872, 1972), (1849, 1955)],
)


def geometry(image, intrinsics):
    config = dict(DEFAULT_FIT, min_radius_px=30., max_residual_px=9., min_arc_fraction=.40, max_tilt_deg=70.)
    eyes = []
    for arc, outline in zip(ARC, APERTURE, strict=True):
        polygon = np.asarray(outline)
        x0, y0 = polygon.min(0)
        x1, y1 = polygon.max(0)
        visible = polygon_mask((y1 - y0 + 1, x1 - x0 + 1), polygon - [x0, y0])
        v, u = np.nonzero(visible)
        center, minor, tilt, diagnostics = ellipse(np.asarray(arc), intrinsics, config)
        _, axes = pose_seeds({"position": center, "minor": minor, "tilt": tilt})
        view = stereo.trace(np.c_[u + x0, v + y0], intrinsics, center, axes[0])
        weights, support = stereo.raster_weights(stereo.spherical_coordinates(view.directions * AXES),
                                                  (SIZE, SIZE), (np.pi, np.pi / 2), wrap=True)
        if not support.any() or len(view.pixels) < 500:
            raise ValueError("Corneal fit failed the native support check")
        metadata = {"diameter_px": float(2 * diagnostics["radius_px"]), "ellipse_rms_px": diagnostics["rms_px"],
                    "tilt_deg": diagnostics["tilt_deg"], "native_rgb_samples": len(view.pixels),
                    "native_samples_inside_raster": int(np.count_nonzero(np.asarray(weights.sum(axis=0)).ravel())),
                    "supported_raster_cells": int(support.sum())}
        eyes.append((view.pixels.astype(np.int32), weights, support, metadata))
    return eyes


def letterbox(rgb):
    height, width = rgb.shape[:2]
    scale = SIZE / max(height, width)
    scaled = cv2.resize(rgb, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA)
    h, w = scaled.shape[:2]
    image = np.zeros((SIZE, SIZE, 3), np.float32)
    y, x = (SIZE - h) // 2, (SIZE - w) // 2
    image[y:y + h, x:x + w] = scaled
    return image


def light_pairs(panoramas, directions, source_weights):
    phase = np.asarray(partition(panoramas))
    rng = np.random.default_rng(71311)
    train = np.flatnonzero(phase == "train")
    base = rng.choice(np.tile(train, 3), 4000, replace=False)
    adapt = rng.choice(train, 1500, replace=False)
    names = ("base", "adaptation", "val", "test")
    indices = (base, adapt, np.flatnonzero(phase == "val"), np.flatnonzero(phase == "test"))
    records, weights = [], []
    for name, group in zip(names, indices, strict=True):
        for rank, index in enumerate(group):
            az, el = rng.uniform(-90, 90), rng.uniform(-30, 75)
            source_dir = xyz(*np.deg2rad([az, el]))
            nearest = np.argsort(directions @ source_dir)[-3:]
            scale = float(np.exp(rng.uniform(np.log(.5), np.log(4.))))
            ambient = source_weights[index].astype(np.float32)
            lamp = np.zeros_like(ambient)
            lamp[nearest] = scale / 3
            records.append({"phase": name, "environment": panoramas[index]["id"], "catalog": panoramas[index]["catalog"],
                            "lamp_bins": nearest.tolist(), "source_direction": source_dir.tolist(), "draw": rank})
            weights.append(np.stack((ambient, ambient + lamp)))
    return records, np.stack(weights)


def stage(root):
    capture = read_json(SOURCE)
    panoramic = read_json(PANORAMAS / "provenance.json")
    table = {Path(f["image"]).name: Path(f["image"]) for f in capture["frames"]}
    names = panoramic["inputs"]["lamp_names"]
    if set(names) != set(table):
        raise ValueError("Native POLAR take and panorama integration use different lamps")
    reference = upright(table[names[0]].parent / capture["all_light_frame"])
    if reference.size != (3000, 4096):
        raise ValueError(f"Expected original portrait raster, got {reference.size}")
    k = camera_matrix(*reference.size)
    eyes = geometry(reference, k)
    protocol = {"code": file_hash(__file__), "capture": file_hash(SOURCE), "panoramas": panoramic["signature"],
                "source_size_hw": [4096, 3000], "input_grid": [SIZE, SIZE], "identity": capture["identity"],
                "camera": capture["camera"], "reference": capture["all_light_frame"],
                "intrinsics": "Approximate centered pinhole, focal length 1.5 × frame width",
                "optics": "Manual native limbus and support, full-sphere splat of every accepted original pixel",
                "eyes": [x[3] for x in eyes], "lamps": len(names),
                "views": ["portrait", "left independent recovered RGB", "right independent recovered RGB"]}
    print(protocol["eyes"], flush=True)
    with product(root / "dataset", protocol) as out:
        if out is None:
            return
        lut = srgb_to_linear(np.arange(256, dtype=np.float32) / 255)
        basis = np.lib.format.open_memmap(out / "basis.npy", "w+", dtype=np.float16,
                                          shape=(3, len(names), 3, SIZE, SIZE))
        for i, name in enumerate(names):
            native = np.asarray(upright(table[name]))
            x0, y0, x1, y1 = capture["face"]
            basis[0, i] = letterbox(lut[native[y0:y1, x0:x1]]).transpose(2, 0, 1)
            for side, (pixels, transform, _, _) in enumerate(eyes, 1):
                x, y = pixels.T
                basis[side, i] = (transform @ lut[native[y, x]]).reshape(SIZE, SIZE, 3).transpose(2, 0, 1)
            if (i + 1) % 20 == 0:
                print(f"Staged {i + 1}/{len(names)} original 4K OLAT images", flush=True)
        basis.flush()
        np.save(out / "supports.npy", np.stack([eye[2] for eye in eyes]))
        directions = xyz(*np.deg2rad(np.asarray(panoramic["inputs"]["lamp_degrees"]).T))
        rows, weights = light_pairs(read_json(PANORAMAS / "panoramas.json"), directions,
                                    np.load(PANORAMAS / "weights.npy"))
        np.save(out / "weights.npy", weights)
        np.save(out / "sh_basis.npy", sh_basis(directions))
        write_json(out / "rows.json", rows)
        write_json(out / "protocol.json", dict(protocol, splits={p: sum(r["phase"] == p for r in rows)
                                                               for p in ("base", "adaptation", "val", "test")}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, default=ROOT, nargs="?")
    args = parser.parse_args()
    cv2.setNumThreads(3)
    with workspace_lock(args.root):
        stage(args.root)


if __name__ == "__main__":
    main()
