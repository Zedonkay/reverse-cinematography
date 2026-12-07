"""Measure left/right light movement on pairs of captured POLAR OLAT images."""

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge

from reverse_cinematography.io import file_hash, read_json, workspace_lock, write_json
from reverse_cinematography.sphere import RGB, angles, angular, unit, xyz
from scripts.cornea_tasks_data import (
    COVERAGE_DEG, GEOMETRY, GRID, MAX_RAY_DISAGREEMENT_DEG,
    direct_glints, eye_model, native_contrast, rng,
)
from scripts.cornea_tasks_study import paired_bootstrap


MODEL_MODES = ("raw", "ray", "shuffle", "photometry")
ALPHAS = (.3, 3., 30., 300.)
MIN_FEATURE_SCALE = .02
FRONTAL_AZIMUTH_SPAN_DEG = 144.


def frame_features(eye):
    pixels = eye.data.transpose(1, 2, 0) @ RGB
    contrast, native = native_contrast(pixels, eye)
    channels = np.stack((pixels, np.maximum(contrast, 0)), axis=1)
    maps, masks = {}, {}
    for name, (matrix, mask) in (("raw", eye.raw_map), ("ray", eye.ray_map)):
        projected = (matrix @ channels.reshape(-1, channels.shape[-1]).T).T
        maps[name] = projected.reshape(len(pixels), 2, GRID // 2, 2, GRID // 2, 2).sum((3, 5)).reshape(len(pixels), 2, -1)
        masks[name] = mask.reshape(GRID // 2, 2, GRID // 2, 2).any((1, 3)).ravel()
    stats = np.concatenate((channels.mean(axis=-1),
                            np.quantile(channels, [.5, .9, .95, .99, 1.], axis=-1).transpose(1, 0, 2)
                            .reshape(len(pixels), -1)), axis=1)
    return maps, masks["ray"], stats, direct_glints(native, eye)


def accepted_ray(detections):
    rays = detections[np.isfinite(detections).all(axis=1)]
    if len(rays) == 1 or (len(rays) == 2 and angular(*rays) <= MAX_RAY_DISAGREEMENT_DEG):
        return unit(rays.sum(axis=0))
    return None


def native_peak_x(eye, detections, radius):
    result = np.full(len(detections), np.nan)
    usable = np.isfinite(detections).all(axis=1)
    indexes = (detections[usable] @ eye.directions.T).argmax(axis=1)
    result[usable] = (eye.pixels[indexes, 1] - (eye.aperture.shape[1] - 1) / 2) / radius
    return result


def measured_trials(dataset, fold_index, protocol, geometry, directions):
    from scipy.spatial.transform import Rotation

    fold = protocol["folds"][fold_index]
    fit = read_json(dataset / f"fold-{fold_index + 1}/provenance.json")["inputs"]
    rotation = Rotation.from_rotvec(np.deg2rad(fit["rotation_vector_deg"]))
    deg = np.asarray(protocol["lamp_degrees_az_el"])
    rows, data = [], {mode: [] for mode in MODEL_MODES}
    for split, roster in fold.items():
        eligible = sorted((*roster["left"], *roster["right"]))
        pairs = [(a, b) for a, b in combinations(eligible, 2) if abs(deg[b, 0] - deg[a, 0]) >= 18]
        for person in roster["people"]:
            view = geometry[person]
            eyes = [eye_model(view, eye, rotation, np.load(dataset / "native-basis" / f"{person}-{side}.npy"))
                    for side, eye in enumerate(view["eyes"])]
            representations = [frame_features(eye) for eye in eyes]
            supported = np.concatenate([eye.directions for eye in eyes])
            visible = (directions @ supported.T).max(axis=1) >= np.cos(np.deg2rad(COVERAGE_DEG))
            detected = np.stack([frame[3] for frame in representations], axis=1)
            traced = {lamp: accepted_ray(detected[lamp]) for lamp in eligible}
            native_x = np.stack([native_peak_x(eye, detected[:, side], view["eyes"][side]["radius_px"])
                                 for side, eye in enumerate(eyes)], axis=1)
            native_centers = {lamp: float(np.nanmean(native_x[lamp])) for lamp in eligible if traced[lamp] is not None}
            for a, b in pairs:
                trial = {mode: [] for mode in MODEL_MODES}
                for side, (maps, support, stats, _) in enumerate(representations):
                    for name in ("raw", "ray"):
                        trial[name].append((maps[name][b] - maps[name][a]).ravel())
                    shuffled = maps["ray"][b] - maps["ray"][a]
                    shuffled = shuffled.copy()
                    permuted = rng("real-shuffle", fold_index, person, a, b, side).permutation(np.flatnonzero(support))
                    shuffled[:, support] = shuffled[:, permuted]
                    trial["shuffle"].append(shuffled.ravel())
                    trial["photometry"].append(stats[b] - stats[a])
                optical, horizontal = None, None
                if traced[a] is not None and traced[b] is not None:
                    optical = float(np.rad2deg(angles(traced[b])[0] - angles(traced[a])[0]))
                    horizontal = native_centers[b] - native_centers[a]
                for sign in (-1, 1):
                    rows.append({
                        "person": person, "split": split, "environment": f"{a}-{b}",
                        "azimuth_change_deg": float(sign * (deg[b, 0] - deg[a, 0])),
                        "visible": bool(visible[a] and visible[b]),
                        "optical_change_deg": None if optical is None else sign * optical,
                        "normalized_peak_displacement": None if horizontal is None else sign * horizontal,
                    })
                    for name, values in trial.items():
                        data[name].append(sign * np.concatenate(values))
    return rows, {name: np.asarray(values, dtype=np.float32) for name, values in data.items()}


def fit_motion(rows, data):
    delta = np.asarray([row["azimuth_change_deg"] for row in rows])
    subsets = {s: np.asarray([row["split"] == s for row in rows]) for s in ("train", "val", "test")}
    scores, chosen = {}, {}
    for name, values in data.items():
        best, regressor, alpha = float("inf"), None, None
        x, y = values[subsets["train"]], delta[subsets["train"]]
        # A location with no visible training iris has effectively zero variance.
        # Floor the scale in the normalized intensity units to limit extrapolation.
        scale = np.maximum(x.std(axis=0), MIN_FEATURE_SCALE)
        for candidate in ALPHAS:
            model = Ridge(candidate, solver="cholesky", fit_intercept=False)
            model.fit(x / scale, y)
            val = model.predict(values[subsets["val"]] / scale)
            val = np.clip(val, -FRONTAL_AZIMUTH_SPAN_DEG, FRONTAL_AZIMUTH_SPAN_DEG)
            err = np.abs(val - delta[subsets["val"]]).mean()
            if err < best:
                best, regressor, alpha = err, model, candidate
        chosen[name] = alpha
        scores[name] = np.clip(regressor.predict(values[subsets["test"]] / scale),
                               -FRONTAL_AZIMUTH_SPAN_DEG, FRONTAL_AZIMUTH_SPAN_DEG)
    test = [row for row in rows if row["split"] == "test"]
    scores["prior"] = np.zeros(len(test))
    scores["optical"] = np.asarray([row["optical_change_deg"] or 0 for row in test])
    train_peaks = subsets["train"] & np.array([row["normalized_peak_displacement"] is not None for row in rows])
    x = np.asarray([row["normalized_peak_displacement"] for row, ok in zip(rows, train_peaks, strict=True) if ok])
    slope = float(x @ delta[train_peaks] / (x @ x))
    chosen["peak_displacement_deg_per_iris_radius"] = slope
    scores["raw_peak"] = np.clip(slope * np.asarray([row["normalized_peak_displacement"] or 0 for row in test]),
                                 -FRONTAL_AZIMUTH_SPAN_DEG, FRONTAL_AZIMUTH_SPAN_DEG)
    return test, scores, chosen


def run(dataset, output):
    protocol = read_json(dataset / "protocol.json")
    geometry = read_json(GEOMETRY)
    dirs = xyz(*np.deg2rad(protocol["lamp_degrees_az_el"]).T)
    trials, scores, alpha = [], {}, []
    for index in range(len(protocol["folds"])):
        rows, data = measured_trials(dataset, index, protocol, geometry, dirs)
        test, values, selected = fit_motion(rows, data)
        trials.extend(test)
        alpha.append(selected)
        for name, value in values.items():
            scores.setdefault(name, []).extend(value.tolist())
        print(f"Fold {index + 1}: {len(test)} measured ordered pairs", flush=True)

    actual = np.array([row["azimuth_change_deg"] for row in trials])
    groups = {
        "all": np.ones(len(trials), dtype=bool), "supported": np.array([row["visible"] for row in trials]),
        "glint_accepted": np.array([row["optical_change_deg"] is not None for row in trials]),
    }
    absolute = {name: np.abs(np.asarray(value) - actual) for name, value in scores.items()}
    side = {name: (np.asarray(value) >= 0) == (actual >= 0) for name, value in scores.items()}
    report = {"ordered_trials": len(trials), "unique_people": len({row["person"] for row in trials}),
              "physical_led_pairs": len({row["environment"] for row in trials}),
              "unsymmetrized_person_led_pairs": len({(row["person"], row["environment"]) for row in trials}),
              "nominal_azimuth_sign": "Later minus earlier in the released POLAR rig table",
              "minimum_feature_scale": MIN_FEATURE_SCALE,
              "relative_prediction_limit_deg": FRONTAL_AZIMUTH_SPAN_DEG,
              "data_protocol": file_hash(dataset / "protocol.json"), "code": file_hash(__file__),
              "alphas_by_fold": alpha, "results": {}}
    for name, mask in groups.items():
        subset = [row for row, keep in zip(trials, mask, strict=True) if keep]
        report["results"][name] = {
            "ordered_trials": int(mask.sum()),
            "mean_absolute_error_deg": {key: float(values[mask].mean()) for key, values in absolute.items()},
            "correct_side": {key: float(values[mask].mean()) for key, values in side.items()},
            "ray_minus_raw_error_deg": paired_bootstrap((absolute["ray"] - absolute["raw"])[mask], subset, 42),
            "optical_minus_raw_peak_error_deg": paired_bootstrap(
                (absolute["optical"] - absolute["raw_peak"])[mask], subset, 42),
        }
    write_json(output / "actual-olat.json", report)
    write_json(output / "actual-olat-predictions.json", {"trials": trials, "signed_change_deg": scores})
    print(report, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with workspace_lock(args.output):
        run(args.dataset, args.output)


if __name__ == "__main__":
    main()
