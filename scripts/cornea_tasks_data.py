"""Stage cornea-only lighting-change trials from native POLAR eye samples."""

import argparse
from dataclasses import dataclass
from hashlib import sha256
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import binary_erosion, gaussian_filter
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree

from reverse_cinematography.io import file_hash, product, read_json, srgb_to_linear, workspace_lock, write_json
from reverse_cinematography.optics import reflect
from reverse_cinematography.sphere import RGB, angles, angular, unit, xyz
from scripts.polar_calibration_audit import lamp_table, robust_rotation, target, trace, upright


STUDY = Path("work/semester-project")
GEOMETRY = STUDY / "calibration-audit-replay/geometry.json"
GLINTS = GEOMETRY.with_name("glints.json")
ASSETS = STUDY / "paper-reproduction/assets.json"
ENVIRONMENTS = Path("/data/ishayu/datasets/reverse-cinematography-laval-study/maps/environments.json")
GRID = 32
DRAWS = 4
FOLDS = 5
SPLITS = ("train", "val", "test")
MAP_TYPES = ("raw", "ray", "shuffle", "snapshot")
GLINT_CONTRAST = .012
COVERAGE_DEG = 8.
MAX_RAY_DISAGREEMENT_DEG = 16.


def rng(*fields):
    seed = sha256("/".join(map(str, fields)).encode()).digest()[:8]
    return np.random.default_rng(int.from_bytes(seed, "little"))


def source_patterns(degrees, directions):
    """Find one-vs-two comparisons with the same total power and centroid."""
    az, el = degrees.T
    outer = np.flatnonzero((np.abs(az) <= 72) & (el >= -30) & (el <= 60))
    centers = np.flatnonzero((np.abs(az) <= 60) & (el >= -15) & (el <= 45))
    patterns = {}
    for center in centers:
        forward = directions[center]
        matches = []
        for a, b in combinations(outer[outer != center], 2):
            endpoints = directions[[a, b]]
            separation = float(angular(*endpoints))
            if not 45 <= separation <= 85:
                continue
            tangent = endpoints - (endpoints @ forward)[:, None] * forward
            radii = np.linalg.norm(tangent, axis=1)
            proportion = radii[1] / radii.sum()
            if not .35 <= proportion <= .65:
                continue
            weights = np.array([proportion, 1 - proportion], dtype=np.float32)
            error = float(angular(weights @ endpoints, forward))
            if error < 1e-4:
                matches.append((int(a), int(b), weights.tolist(), separation))
        if matches:
            patterns[int(center)] = matches
    return patterns


def split_blocks(values, key):
    values = np.array(list(values), dtype=int)
    return [entry.tolist() for entry in np.array_split(rng(key).permutation(values), FOLDS)]


def make_folds(roster, degrees, directions):
    az, el = degrees.T
    frontal = (np.abs(az) <= 72) & (el >= -30) & (el <= 45)
    left = split_blocks(np.flatnonzero(frontal & (az <= -12)), "left-emitters")
    right = split_blocks(np.flatnonzero(frontal & (az >= 12)), "right-emitters")
    patterns = source_patterns(degrees, directions)
    centers = split_blocks(patterns, "layout-centers")
    if min(map(len, centers)) < 1:
        raise ValueError("Need a held-out center in each source-structure fold")
    people = np.array_split(rng("people").permutation(sorted(roster)), FOLDS)
    folds = []
    for index in range(FOLDS):
        dev = (index + 1) % FOLDS
        blocks = {"train": [j for j in range(FOLDS) if j not in (index, dev)], "val": [dev], "test": [index]}
        folds.append({
            part: {"people": [str(person) for j in keys for person in people[j]],
                   "left": [lamp for j in keys for lamp in left[j]],
                   "right": [lamp for j in keys for lamp in right[j]],
                   "centers": [lamp for j in keys for lamp in centers[j]]}
            for part, keys in blocks.items()
        })
    return folds, patterns


def ambient_weights(environments, directions):
    height, width = 128, 256
    az = 2 * np.pi * ((np.arange(width) + .5) / width - .5)
    el = np.pi * (.5 - (np.arange(height) + .5) / height)
    nearest = cKDTree(directions).query(xyz(az[None, :], el[:, None]).reshape(-1, 3))[1]
    area = np.repeat(np.cos(el), width)
    for env in environments:
        path = Path(env["path"])
        if file_hash(path) != env["sha256"]:
            raise ValueError(f"Unexpected HDR bytes for {path}")
        bgr = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if bgr is None or bgr.shape[-1] != 3 or not np.isfinite(bgr).all():
            raise ValueError(f"Invalid HDR environment {path}")
        small = cv2.resize(bgr[..., ::-1], (width, height), interpolation=cv2.INTER_AREA)
        basis = []
        for draw in range(DRAWS):
            shift = rng("panorama-yaw", env["id"], draw).integers(width)
            rgb = np.roll(small, int(shift), axis=1).reshape(-1, 3)
            energy = np.stack([np.bincount(nearest, weights=np.maximum(values, 0) * area,
                                           minlength=len(directions)) for values in rgb.T], axis=1)
            basis.append(energy / (energy.sum(axis=0) @ RGB))
        env["weights"] = np.asarray(basis, dtype=np.float32)


def stage_native_basis(takes, geometry, lamps, output):
    with product(output, {"code": file_hash(__file__), "geometry": file_hash(GEOMETRY),
                          "captures": file_hash(ASSETS), "lamps": lamps}) as temp:
        if temp is None:
            return
        for person, value in sorted(geometry.items()):
            take = Path(takes[person]["path"])
            coordinates = [np.asarray(eye["pixels_yx"]) + eye["box"][:2][::-1] for eye in value["eyes"]]
            basis = [np.empty((len(lamps), len(points), 3), dtype=np.float32) for points in coordinates]
            for index, name in enumerate(lamps):
                image = np.asarray(upright(take / name))
                if image.shape[:2] != tuple(value["size"][::-1]):
                    raise ValueError(f"Raster changed for {take / name}")
                for array, points in zip(basis, coordinates, strict=True):
                    pixels = image[tuple(points.T)].astype(np.float32) / 255
                    array[index] = srgb_to_linear(pixels)
            for side, array in enumerate(basis):
                np.save(temp / f"{person}-{side}.npy", array)
            print(f"{person}: staged native aperture pixels from {len(lamps)} frames", flush=True)


def raster_matrix(y, x):
    code = np.clip(np.floor(y * GRID).astype(int), 0, GRID - 1) * GRID
    code += np.clip(np.floor(x * GRID).astype(int), 0, GRID - 1)
    count = np.bincount(code, minlength=GRID**2)
    matrix = csr_matrix((1. / count[code].astype(np.float32), (code, np.arange(len(code)))),
                        shape=(GRID**2, len(code)))
    return matrix, count > 0


@dataclass
class Eye:
    pixels: np.ndarray
    aperture: np.ndarray
    directions: np.ndarray
    raw_map: tuple
    ray_map: tuple
    data: np.ndarray


def eye_model(view, eye, rotation, basis):
    pixels = np.asarray(eye["pixels_yx"])
    xy = pixels[:, ::-1] + eye["box"][:2]
    matrix = np.asarray(view["K"])
    center = np.asarray(eye["position"])
    minor, tilt = np.asarray(eye["minor"]), eye["tilt"]
    candidates = np.c_[np.stack((minor, -minor)) * np.sin(tilt), np.full(2, -np.cos(tilt))]
    optical_axis = candidates[np.argmax(candidates @ -unit(center))]
    camera = unit(np.c_[xy, np.ones(len(xy))] @ np.linalg.inv(matrix).T)
    directions, valid = reflect(camera, center, optical_axis)
    directions = rotation.apply(directions)
    valid &= directions[:, 2] >= 0
    pixels, directions = pixels[valid], directions[valid]
    if not len(pixels):
        raise ValueError("Eye has no traceable aperture samples")
    x0, y0, x1, y1 = eye["box"]
    aperture = np.zeros((y1 - y0, x1 - x0), dtype=bool)
    aperture[tuple(pixels.T)] = True
    # The cached eye box was centered on the image landmark iris.
    scale = 2.4 * eye["radius_px"]
    yx = (pixels - (np.array(aperture.shape) - 1) / 2) / scale + .5
    az, el = angles(directions)
    return Eye(pixels, aperture, directions, raster_matrix(*yx.T),
               raster_matrix(.5 - el / np.pi, .5 + az / np.pi),
               np.ascontiguousarray(basis[:, valid].transpose(2, 0, 1)))


def fold_rotation(fold, rows, reflected, valid, lamps):
    admissible = {lamps[i] for i in (*fold["train"]["left"], *fold["train"]["right"])}
    mask = valid & np.array([row["person"] in fold["train"]["people"] and row["lamp"] in admissible
                             for row in rows])
    truth = target(rows)
    if mask.sum() < 25:
        raise ValueError("Too few development-only glints to estimate shared registration")
    rotation = robust_rotation(reflected[mask], truth[mask])
    return rotation, int(mask.sum())


def sample_plan(fold_index, person, partition, lamps, environments, patterns):
    labels, ambient, keys = [], [], []
    for env in environments:
        for draw in range(DRAWS):
            g = rng("trials", fold_index, person, env["id"], draw)
            exposure = float(g.uniform(.42, .82))
            # Balance stronger/weaker labels and blend across both sides in each scene.
            sign = -1 if draw in (0, 3) else 1
            stops = sign * float(g.uniform(.2, 1.4))
            source = int(g.choice(lamps["left" if draw % 2 == 0 else "right"]))
            center = int(g.choice(lamps["centers"]))
            options = patterns[center]
            a, b, weights, separation = options[int(g.integers(len(options)))]
            for task, trial_lamps, powers, layout in (
                ("single", [source], [1.], None),
                ("structure", [center], [1.], 0),
                ("structure", [a, b], weights, 1),
            ):
                added = np.zeros(len(env["weights"][draw]), dtype=np.float32)
                added[trial_lamps] = np.asarray(powers, dtype=np.float32) * (2**stops)
                keys.append(added * exposure)
                ambient.append(env["weights"][draw] * exposure)
                labels.append({
                    "person": person, "split": partition, "environment": env["id"], "draw": draw,
                    "task": task, "lamps": trial_lamps, "source_fractions": powers,
                    "stops": stops, "exposure": exposure, "layout": layout,
                    "layout_center": center, "layout_endpoints": [a, b], "layout_separation_deg": separation,
                })
    return labels, np.asarray(ambient), np.asarray(keys)


def map_grid(values, projector):
    matrix, support = projector
    n = values.shape[0]
    result = (matrix @ values.reshape(-1, values.shape[-1]).T).T.reshape(n, 4, GRID**2)
    return np.concatenate((result, np.broadcast_to(support, (n, 1, GRID**2))), axis=1)


def smooth(image, aperture, sigma):
    denominator = gaussian_filter(aperture.astype(np.float32), sigma)
    return gaussian_filter(image, (0, sigma, sigma)) / np.maximum(denominator, 1e-6)


def native_contrast(values, eye):
    native = np.zeros((len(values), *eye.aperture.shape), dtype=np.float32)
    native[:, eye.pixels[:, 0], eye.pixels[:, 1]] = values
    contrast = smooth(native, eye.aperture, .65) - smooth(native, eye.aperture, 2.4)
    return contrast[:, eye.pixels[:, 0], eye.pixels[:, 1]], contrast


def direct_glints(contrast, eye):
    interior = binary_erosion(eye.aperture)
    masked = np.where(interior, contrast, -np.inf)
    indexes = np.argmax(masked.reshape(len(masked), -1), axis=-1)
    peak = masked.reshape(len(masked), -1)[np.arange(len(masked)), indexes]
    lookup = np.full(eye.aperture.size, -1, dtype=int)
    lookup[np.ravel_multi_index(eye.pixels.T, eye.aperture.shape)] = np.arange(len(eye.pixels))
    ray_index = lookup[indexes]
    rays = np.full((len(masked), 3), np.nan)
    accepted = (peak >= GLINT_CONTRAST) & (ray_index >= 0)
    rays[accepted] = eye.directions[ray_index[accepted]]
    return rays


def eye_features(ambient, keys, eye, labels, fold_index, side):
    # The same simulated exposure scales both captures. The renderer clips each
    # sampled channel independently, then measures linear luminance.
    before_rgb = np.clip(np.einsum("clp,nlc->npc", eye.data, ambient, optimize=True), 0, 1)
    after_energy = ambient + keys[..., None]
    after_rgb = np.clip(np.einsum("clp,nlc->npc", eye.data, after_energy, optimize=True), 0, 1)
    before, after = before_rgb @ RGB, after_rgb @ RGB
    delta = after - before
    detail, contrast = native_contrast(delta, eye)
    endpoint_detail, _ = native_contrast(after, eye)
    native = np.stack((before, after, delta, np.maximum(detail, 0)), axis=1)
    raw = map_grid(native, eye.raw_map)
    ray = map_grid(native, eye.ray_map)
    shuffle = ray.copy()
    support = np.flatnonzero(eye.ray_map[1])
    for i, label in enumerate(labels):
        g = rng("shuffle", fold_index, label["person"], label["environment"], label["draw"], side)
        shuffle[i, :4, support] = ray[i, :4, g.permutation(support)]
    snapshot = map_grid(np.stack((np.zeros_like(after), after, np.zeros_like(after),
                                  np.maximum(endpoint_detail, 0)), axis=1), eye.ray_map)
    photometry = np.concatenate((native.mean(axis=-1),
                                 np.quantile(native, [.5, .9, .95, .99, 1.], axis=-1).transpose(1, 0, 2)
                                 .reshape(len(native), -1)), axis=1)
    maps = {"raw": raw, "ray": ray, "shuffle": shuffle, "snapshot": snapshot}
    return maps, photometry, direct_glints(contrast, eye), (after_rgb >= 1).mean(axis=(1, 2))


def diagnostic_labels(labels, directions, eyes, glints, saturation):
    support = np.concatenate([eye.directions for eye in eyes])
    nearest = (directions @ support.T).max(axis=1) >= np.cos(np.deg2rad(COVERAGE_DEG))
    for i, label in enumerate(labels):
        observed = np.array([values[i] for values in glints])
        observed = observed[np.isfinite(observed).all(axis=1)]
        accepted = len(observed) == 1 or (len(observed) == 2 and
                                         angular(*observed) <= MAX_RAY_DISAGREEMENT_DEG)
        label["optical_direction"] = unit(observed.sum(axis=0)).tolist() if accepted else None
        label["n_glints"] = len(observed)
        label["visible"] = bool(nearest[label["lamps"]].all())
        label["structure_visible"] = bool(nearest[[label["layout_center"], *label["layout_endpoints"]]].all())
        label["saturation"] = float(np.mean([eye[i] for eye in saturation]))
        direction = np.asarray(label["source_fractions"]) @ directions[label["lamps"]]
        label["direction"] = unit(direction).tolist()


def build_fold(index, fold, patterns, geometry, rotation, basis, environments, directions, output):
    labels, arrays = [], {name: [] for name in (*MAP_TYPES, "photometry")}
    for split in SPLITS:
        scenes = [env for env in environments if env["partition"] == split]
        for person in sorted(fold[split]["people"]):
            view = geometry[person]
            eyes = [eye_model(view, eye, rotation, np.load(basis / f"{person}-{side}.npy"))
                    for side, eye in enumerate(view["eyes"])]
            rows, ambient, keys = sample_plan(index, person, split, fold[split], scenes, patterns)
            channels, statistics, glints, clipping = zip(
                *(eye_features(ambient, keys, eye, rows, index, side) for side, eye in enumerate(eyes)), strict=True
            )
            diagnostic_labels(rows, directions, eyes, glints, clipping)
            for name in MAP_TYPES:
                features = np.concatenate([item[name] for item in channels], axis=1)
                arrays[name].append(features.reshape(len(rows), 10, GRID, GRID).astype(np.float16))
            arrays["photometry"].append(np.concatenate(statistics, axis=1).astype(np.float32))
            labels.extend(rows)
    for name, values in arrays.items():
        np.save(output / f"{name}.npy", np.concatenate(values))
    write_json(output / "labels.json", labels)
    print(f"Fold {index + 1}: {len(labels)} eye-only pairs staged", flush=True)


def stage(output):
    geometry = read_json(GEOMETRY)
    takes = read_json(ASSETS)["polar"]["subjects"]
    table = lamp_table()
    lamps = [row[0] for row in table]
    degrees = np.asarray([row[1:] for row in table])
    directions = xyz(*np.deg2rad(degrees.T))
    folds, patterns = make_folds(geometry, degrees, directions)
    environments = read_json(ENVIRONMENTS)
    ambient_weights(environments, directions)
    basis = output / "native-basis"
    stage_native_basis(takes, geometry, lamps, basis)
    records = read_json(GLINTS)
    reflected, valid = trace(records, geometry, "limbus")
    settings = {"code": file_hash(__file__), "geometry": file_hash(GEOMETRY), "glints": file_hash(GLINTS),
                "basis": file_hash(basis / "provenance.json"), "environments": file_hash(ENVIRONMENTS),
                "lamp_names": lamps, "lamp_degrees_az_el": degrees.tolist(), "draws_per_scene": DRAWS,
                "coverage_deg": COVERAGE_DEG, "glint_contrast_min": GLINT_CONTRAST,
                "binocular_agreement_deg": MAX_RAY_DISAGREEMENT_DEG,
                "layout_patterns": {str(c): v for c, v in patterns.items()}, "folds": folds}
    write_json(output / "protocol.json", settings)
    for index, fold in enumerate(folds):
        rotation, n = fold_rotation(fold, records, reflected, valid, lamps)
        spec = {"protocol": file_hash(output / "protocol.json"), "fold": index,
                "rotation_vector_deg": np.rad2deg(rotation.as_rotvec()).tolist(), "calibration_glints": n}
        with product(output / f"fold-{index + 1}", spec) as temp:
            if temp is not None:
                build_fold(index, fold, patterns, geometry, rotation, basis, environments, directions, temp)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(2)
    with workspace_lock(args.output):
        stage(args.output.resolve())


if __name__ == "__main__":
    main()
