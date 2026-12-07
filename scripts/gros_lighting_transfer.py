"""Test light-layout ranking on original portraits with published lamp positions."""

import argparse
from collections import Counter
from pathlib import Path
import sys

import cv2
import mediapipe as mp
import numpy as np
from PIL import Image
from scipy.linalg import solve
import torch

from reverse_cinematography.glints import pixel_ray, strongest_glint
from reverse_cinematography.io import file_hash, product, read_json, srgb_to_linear, write_json
from reverse_cinematography.optics import DEFAULT_FIT, ellipse, gaze_axis, native_samples
from reverse_cinematography.sphere import RGB, angles, angular, unit
from scripts.cornea_tasks_data import Eye, GRID, raster_matrix, rng
from scripts.laval_portrait_audit import EYES
from scripts.lighting_ambiguity_trials import eye_maps

# Gros and Straub, Data in Brief 22, Table 1. Coordinates are published in inches.
SUBJECT_XY = (96.5, 63.5)
CAMERA_XY = (97, 150)
LAMPS_XY = ((47.5, 65), (44, 87.5), (61, 115), (84.5, 127.5),
            (124, 116.5), (198, 91), (149, 66))
FIT = {**DEFAULT_FIT, "min_radius_px": 8., "max_residual_px": 2.0,
       "max_tilt_deg": 48., "frontal_tilt_deg": 48.}
METHODS = ("portrait", "raw", "rays", "portrait-raw", "portrait-rays", "shuffled rays",
           "optical", "portrait-optical")


def rig_azimuths():
    forward = unit(np.subtract(CAMERA_XY, SUBJECT_XY))
    image_right = np.array([-forward[1], forward[0]])
    offsets = np.subtract(LAMPS_XY, SUBJECT_XY)
    return np.degrees(np.arctan2(offsets @ image_right, offsets @ forward))


def nominal_intrinsics(width, height):
    focal = 60. * width / 22.3
    return np.array([[focal, 0., (width - 1) / 2], [0., focal, (height - 1) / 2], [0., 0., 1.]])


def portrait_features(image, points):
    outline = sorted({i for edge in mp.solutions.face_mesh.FACEMESH_FACE_OVAL for i in edge})
    polygon = np.rint(points[outline]).astype(np.int32)
    halo = 4
    left, top = np.maximum(polygon.min(axis=0) - halo, 0)
    right, bottom = np.minimum(polygon.max(axis=0) + halo + 1, image.shape[1::-1])
    crop = image[top:bottom, left:right]
    face = np.zeros(crop.shape[:2], dtype=np.uint8)
    cv2.fillConvexPoly(face, cv2.convexHull(polygon - [left, top]), 1)
    luma = srgb_to_linear(crop.astype(np.float32) / 255) @ RGB
    strength = max(float(np.median(luma[face > 0])), .025)
    normalized = np.log1p(luma / strength)
    normalized = np.where(face, normalized - np.median(normalized[face > 0]), 0)
    pooled = cv2.resize(normalized, (48, 48), interpolation=cv2.INTER_AREA)
    return pooled.astype(np.float32)


def eye_features(image, points, landmarks, K, segment, lamp_az):
    center_id, contour = landmarks
    landmark = points[center_id]
    radius = np.median(np.linalg.norm(points[center_id + 1:center_id + 5] - landmark, axis=1))
    if radius < 8:
        raise ValueError("iris landmarks too small")
    half = int(np.ceil(radius * 3.2))
    origin = np.rint(landmark).astype(int) - half
    stop = origin + 2 * half + 1
    if np.any(origin < 0) or np.any(stop > image.shape[1::-1]):
        raise ValueError("iris crop outside raster")
    x0, y0 = origin
    x1, y1 = stop
    crop = image[y0:y1, x0:x1]
    labels, boundary = segment(crop)
    center, minor, tilt, statistics = ellipse(boundary + origin, K, FIT)
    if np.linalg.norm(boundary.mean(axis=0) + origin - landmark) > .6 * radius:
        raise ValueError("limbus disagrees with iris location")
    if not .55 * radius <= statistics["radius_px"] <= 1.6 * radius:
        raise ValueError("limbus disagrees with iris scale")
    outward = gaze_axis(center, minor, tilt, {}, FIT)
    eye_open = np.zeros(labels.shape, dtype=np.uint8)
    cv2.fillPoly(eye_open, [np.rint(points[list(contour)] - origin).astype(np.int32)], 1)
    limbus = np.zeros(labels.shape, dtype=np.uint8)
    cv2.fillConvexPoly(limbus, np.rint(boundary[::5]).astype(np.int32), 1)
    aperture = eye_open.astype(bool) & limbus.astype(bool)
    native = srgb_to_linear(crop.astype(np.float32) / 255)
    inverse = np.linalg.inv(K)
    samples = native_samples(native, aperture, origin, inverse, center, outward)
    if len(samples["rgb"]) < 60:
        raise ValueError("too few valid native rays")
    yx = (samples["image_pixels_xy"] - origin)[:, ::-1]
    directions = samples["light_direction_camera"]
    valid = np.zeros_like(aperture)
    valid[tuple(yx.T)] = True
    az, el = angles(directions)
    raw_yx = (yx - (landmark - origin)[::-1]) / (2.4 * radius) + .5
    model = Eye(yx, valid, directions, raster_matrix(*raw_yx.T),
                raster_matrix(.5 - el / np.pi, .5 + az / np.pi), np.empty(0))
    (raw, rays), contrast = eye_maps((samples["rgb"] @ RGB)[None], model)
    horizontal_delta = np.rad2deg(az)[None] - lamp_az[:, None]
    kernel = np.exp(-.5 * (horizontal_delta / 10.) ** 2)
    weights = np.maximum(kernel.sum(axis=1), 1e-8)
    optical = (kernel @ contrast[0]) / weights
    found = strongest_glint(native, valid)
    details = {"iris_diameter_px": float(2 * statistics["radius_px"]), "fit": statistics,
               "samples": len(yx),
               "azimuth_min": float(np.min(np.rad2deg(az))), "azimuth_max": float(np.max(np.rad2deg(az)))}
    if found is not None:
        location, strength = found
        direction = pixel_ray(location + origin, inverse, center, outward)
        if direction is not None:
            details.update(glint_direction=direction.tolist(), glint_contrast=strength,
                           glint_relative_x=float((location[0] + origin[0] - landmark[0]) / radius))
    return raw.reshape(3, GRID, GRID), rays.reshape(3, GRID, GRID), optical, details


def photo_inputs(record, mesh, segment, lamp_az):
    path = Path(record["path"])
    with Image.open(path) as original:
        image = np.asarray(original.convert("RGB"))
    height, width = image.shape[:2]
    if (width, height) != (5184, 3456):
        raise ValueError(f"Unexpected native raster for {record['name']}")
    K = nominal_intrinsics(width, height)
    proxy = cv2.resize(image, (1296, 864), interpolation=cv2.INTER_AREA)
    faces = mesh.process(proxy).multi_face_landmarks
    if not faces:
        return {"face": False, "eyes": []}, {}
    points = np.array([(p.x * width, p.y * height) for p in faces[0].landmark])
    portrait = portrait_features(image, points)
    raw = np.zeros((6, GRID, GRID))
    rays = raw.copy()
    optical = np.zeros(len(lamp_az))
    records = []
    for side, landmarks in enumerate(EYES):
        try:
            image_eye, view, score, details = eye_features(image, points, landmarks, K, segment, lamp_az)
        except ValueError as failure:
            records.append({"error": str(failure)})
            continue
        raw[3 * side:3 * (side + 1)] = image_eye
        rays[3 * side:3 * (side + 1)] = view
        optical += score
        records.append(details)
    return {"face": True, "eyes": records}, {"portrait": portrait, "raw": raw, "rays": rays, "optical": optical}


def derive(root):
    pilot = Path("work/real-data-pilot").resolve()
    sys.path.insert(0, str(pilot))
    from split_limbus_models import ELLSEG_PATH, load_ellseg

    filename = root / "photos.json"
    lamp_az = rig_azimuths()
    spec = {"images": file_hash(filename), "code": file_hash(__file__), "ellseg": file_hash(ELLSEG_PATH),
            "intrinsics": nominal_intrinsics(5184, 3456).tolist(), "lamp_azimuths": lamp_az.tolist()}
    with product(root / "features", spec) as temp:
        if temp is None:
            return
        cv2.setNumThreads(2)
        torch.set_num_threads(4)
        rows = []
        features = []
        with mp.solutions.face_mesh.FaceMesh(static_image_mode=True, refine_landmarks=True,
                                             max_num_faces=1) as mesh, torch.inference_mode():
            segment = load_ellseg()
            for i, record in enumerate(read_json(filename), 1):
                details, inputs = photo_inputs(record, mesh, segment, lamp_az)
                rows.append({**record, **details})
                if details["face"]:
                    features.append(inputs)
                if i % 25 == 0:
                    print(f"{i} portraits screened", flush=True)
        write_json(temp / "rows.json", rows)
        np.savez(temp / "inputs.npz", **{name: np.stack([row[name] for row in features])
                                        for name in ("portrait", "raw", "rays", "optical")})


def image_vector(values):
    if values.ndim == 3:
        return values.reshape(len(values), -1)
    values = values.copy()
    for eye in (0, 3):
        visible = values[:, eye + 2] > 0
        area = visible.sum(axis=(1, 2))
        mean = (values[:, eye] * visible).sum(axis=(1, 2)) / np.maximum(area, 1)
        values[:, eye] = visible * (values[:, eye] - mean[:, None, None])
        values[:, eye + 1] *= 8
        values[:, eye + 2] = 0
    return values.reshape(len(values), -1)


def shuffled(values, rows):
    values = values.copy()
    for i, row in enumerate(rows):
        for eye in (0, 3):
            channels = values[i, eye:eye + 2].reshape(2, -1)
            valid = np.flatnonzero(values[i, eye + 2].ravel())
            order = rng("gros-ray-shuffle", row["name"], eye).permutation(valid)
            channels[:, valid] = channels[:, order]
    return values


def gram(values):
    centered = image_vector(values)
    standardized = centered / np.maximum(np.linalg.norm(centered, axis=1, keepdims=True), 1e-8)
    similarity = standardized @ standardized.T
    return (.5 + .5 * similarity)**2


def train_predict(kernel, label, train_indices, test_indices, alpha):
    training = kernel[np.ix_(train_indices, train_indices)]
    handed = kernel[np.ix_(test_indices, train_indices)]
    weights = solve(training + alpha * np.eye(len(training)), label[train_indices], assume_a="pos")
    return handed @ weights


def pair_accuracy(scores, chosen, subset=None):
    differences = scores[np.arange(len(chosen)), chosen, None] - scores
    keep = ~np.eye(scores.shape[1], dtype=bool)[chosen]
    if subset is not None:
        keep &= subset
    wins = (differences > 1e-8) + .5 * (np.abs(differences) <= 1e-8)
    return (wins * keep).sum(axis=1) / np.maximum(keep.sum(axis=1), 1), keep.sum(axis=1)


def optical_scores(data):
    shift = data - data.mean(axis=1, keepdims=True)
    return shift / np.maximum(np.linalg.norm(shift, axis=1, keepdims=True), 1e-8)


def nearest_shading(values, people, target):
    # Use the photographed mouth and cheek shading only for defining a difficult
    # evaluation subset. Neither the reference frame nor this score reaches a model.
    lower = values[:, 24:44, 9:39].reshape(len(values), -1)
    normalized = lower / np.maximum(np.linalg.norm(lower, axis=1, keepdims=True), 1e-8)
    dissimilarity = (1 - normalized @ normalized.T).clip(0, 2)
    closest = np.empty((len(values), len(LAMPS_XY)))
    for lamp in range(len(LAMPS_XY)):
        wanted = (people[:, None] == people[None]) & (target[None] == lamp)
        closest[:, lamp] = np.where(wanted, dissimilarity, np.inf).min(axis=1)
    return closest


def binocular_glints(rows):
    observed = np.full((len(rows), 2), np.nan)
    for i, row in enumerate(rows):
        rays = [eye for eye in row["eyes"] if "glint_direction" in eye]
        if len(rays) != 2:
            continue
        directions = np.array([r["glint_direction"] for r in rays])
        if angular(*directions) > 16.:
            continue
        azimuth, _ = angles(directions.mean(axis=0))
        raw = np.mean([r["glint_relative_x"] for r in rays])
        observed[i] = np.rad2deg(azimuth), raw
    return observed


def assay(root):
    lamp_az = rig_azimuths()
    all_rows = read_json(root / "features/rows.json")
    rows = [r for r in all_rows if r["face"]]
    people = np.array([r["person"] for r in rows])
    roster = sorted(set(people), key=int)
    target = np.array([r["lamp"] - 1 for r in rows])
    nominal = np.exp(-.5 * ((lamp_az[target, None] - lamp_az[None]) / 18.)**2)
    eye_pass = np.array([any("samples" in eye for eye in r["eyes"]) for r in rows])
    glints = binocular_glints(rows)
    glint_pass = np.isfinite(glints[:, 0])
    raw_glint_pred = np.full(len(rows), np.nan)
    with np.load(root / "features/inputs.npz") as data:
        optical = optical_scores(data["optical"])
        shading = nearest_shading(data["portrait"], people, target)
        kernels = {name: gram(data[name]) for name in ("portrait", "raw", "rays")}
        kernels["shuffled rays"] = gram(shuffled(data["rays"], rows))
    for mode in ("raw", "rays"):
        kernels[f"portrait-{mode}"] = (kernels["portrait"] + kernels[mode]) / 2
    predictions = {name: np.zeros_like(nominal) for name in METHODS}
    selections = {}
    alphas = (.003, .03, .3, 3.)
    close_shading = np.zeros_like(nominal, dtype=bool)
    for i, person in enumerate(roster):
        validate_people = [roster[(i + j) % len(roster)] for j in (1, 2)]
        test = np.flatnonzero(people == person)
        val = np.flatnonzero(np.isin(people, validate_people) & eye_pass)
        train = np.flatnonzero(~np.isin(people, [person, *validate_people]) & eye_pass)
        glint_train = train[glint_pass[train]]
        if len(glint_train) > 1:
            design = np.column_stack((glints[glint_train, 1], np.ones(len(glint_train))))
            slope, bias = np.linalg.lstsq(design, lamp_az[target[glint_train]], rcond=None)[0]
            raw_glint_pred[test] = slope * glints[test, 1] + bias
        differences = shading[val][(target[val, None] != np.arange(len(LAMPS_XY))) & np.isfinite(shading[val])]
        cutoff = float(np.quantile(differences, .25))
        close_shading[test] = shading[test] <= cutoff
        primary_val = None
        choice = {}
        for name, kernel in kernels.items():
            forecasts = [train_predict(kernel, nominal, train, val, a) for a in alphas]
            best = int(np.argmax([pair_accuracy(v, target[val])[0].mean() for v in forecasts]))
            choice[name] = alphas[best]
            predictions[name][test] = train_predict(kernel, nominal, train, test, alphas[best])
            if name == "portrait":
                primary_val = forecasts[best]
        primary = optical_scores(primary_val)
        alpha = max((0., .25, .5, 1.), key=lambda w: pair_accuracy(primary + w * optical[val], target[val])[0].mean())
        predictions["portrait-optical"][test] = optical_scores(predictions["portrait"][test]) + alpha * optical[test]
        predictions["optical"][test] = optical[test]
        selections[person] = {**choice, "optical_weight": alpha, "development_people": validate_people,
                              "shading_dissimilarity_limit": cutoff}
    ranges = np.abs(lamp_az[target, None] - lamp_az[None])
    groups = {"all candidates": np.ones_like(ranges, dtype=bool), "within 38 degrees": ranges <= 38.,
              "similar photographed shading": close_shading,
              "within 45 degrees of camera": (np.abs(lamp_az[target, None]) <= 45.) & (np.abs(lamp_az[None]) <= 45.)}
    summaries = {}
    for group, candidate in groups.items():
        outcomes = {name: pair_accuracy(value, target, candidate) for name, value in predictions.items()}
        summary = {}
        for scope, accepted in (("all face detections", np.ones_like(eye_pass)), ("usable eye", eye_pass)):
            report = {}
            for name, (score, count) in outcomes.items():
                take = accepted & (count > 0)
                report[name] = {"accuracy": float(np.average(score[take], weights=count[take])),
                                "photos": int(take.sum()), "decisions": int(count[take].sum())}
                base = outcomes["portrait"][0]
                delta = score - base
                groups_person = sorted(set(people[take]))
                sums = np.array([np.sum((delta * count)[take & (people == person)]) for person in groups_person])
                sizes = np.array([np.sum(count[take & (people == person)]) for person in groups_person])
                draws = rng("gros-person-bootstrap", group, scope).integers(len(sizes), size=(6000, len(sizes)))
                rates = sums[draws].sum(axis=1) / sizes[draws].sum(axis=1)
                report[name]["difference_vs_portrait_ci95"] = np.quantile(rates, [.025, .975]).tolist()
            summary[scope] = report
        summaries[group] = summary
    reasons = Counter(eye["error"] for row in all_rows for eye in row["eyes"] if "error" in eye)
    iris_sizes = [eye["iris_diameter_px"] for row in all_rows for eye in row["eyes"] if "iris_diameter_px" in eye]
    accepted = glint_pass & np.isfinite(raw_glint_pred)
    sparse = {"accepted": int(accepted.sum()), "people": len(set(people[accepted]))}
    if accepted.any():
        measured = lamp_az[target[accepted]]
        portrait = lamp_az[predictions["portrait"][accepted].argmax(axis=1)]
        for name, prediction in (("traced glint", glints[accepted, 0]),
                                 ("raw glint location", raw_glint_pred[accepted]), ("portrait", portrait)):
            sparse[name] = {
                "median_azimuth_error_deg": float(np.median(np.abs(prediction - measured))),
                "mean_azimuth_error_deg": float(np.mean(np.abs(prediction - measured))),
            }
    write_json(root / "report.json", {"photos": len(all_rows), "people": len(roster), "face_detections": len(rows),
                                      "usable_eye": int(eye_pass.sum()), "eye_failures": reasons,
                                      "median_iris_diameter_px": float(np.median(iris_sizes)),
                                      "positions_azimuth_deg": lamp_az.tolist(), "settings": summaries,
                                      "binocular_glints": sparse, "selection_by_test_person": selections})
    np.savez(root / "held-out.npz", target=target, person=people, eye_pass=eye_pass, **predictions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("action", choices=("extract-features", "score"))
    args = parser.parse_args()
    if args.action == "extract-features":
        derive(args.root.resolve())
    else:
        assay(args.root.resolve())


if __name__ == "__main__":
    main()
