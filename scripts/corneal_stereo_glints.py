"""Check epipolar geometry against measured pairs of the same physical light."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from reverse_cinematography import corneal_stereo as stereo
from reverse_cinematography.io import read_json, write_json
from reverse_cinematography.sphere import angular
from scripts.cornea_pose_calibration import pose_seeds
from scripts.cornea_tasks_data import GEOMETRY, GLINTS


def check_direction(left, right, camera, candidates, frame):
    planar_l, planar_r = [stereo.central_coordinates(view, frame, 1000.) for view in (left, right)]
    modes = {
        "raw_rows": abs(left.pixels[:, None, 1] - right.pixels[None, :, 1]),
        "independent_rgb_coordinates_deg": angular(left.directions[:, None, :], right.directions[None, :, :]),
        "central_stereo_deg": np.degrees(np.linalg.norm(planar_l[:, None] - planar_r[None, :], axis=2)),
    }
    rows = []
    for point in left.points:
        curve = stereo.paper_curve(point, left.center, right.center, right.outward, camera, 1024)
        curve = curve[np.isfinite(curve).all(axis=-1)]
        rows.append(cKDTree(curve).query(right.pixels)[0] if len(curve) else np.full(len(right.pixels), np.inf))
    modes["paper_curve_px"] = np.asarray(rows)
    angles = modes["independent_rgb_coordinates_deg"]
    # Rank the geometrically admissible candidates first, keeping the same
    # directional order inside and outside a fixed two-native-pixel window.
    modes["paper_curve_gate_then_direction"] = angles + 360 * (modes["paper_curve_px"] > 2.)
    delta = right.points[None, :, :] - left.points[:, None, :]
    plane = np.cross(delta, left.directions[:, None, :])
    norm = np.linalg.norm(plane, axis=-1)
    miss = abs(np.sum(plane * right.directions[None, :, :], axis=-1)) / np.maximum(norm, 1e-9)
    modes["noncentral_epipolar_deg"] = np.degrees(np.arcsin(np.minimum(miss, 1)))
    result = []
    for i, actual in enumerate(candidates):
        shortlist = modes["paper_curve_px"][i] <= 2
        record = {"two_pixel_shortlist_fraction": float(shortlist.mean()),
                  "true_within_two_pixels": bool(shortlist[actual])}
        for method, values in modes.items():
            valid = np.isfinite(values[i])
            if not valid[actual]:
                continue
            error = float(values[i, actual])
            # Averaged ranks prevent identical rows from gaining credit by lamp order.
            less = np.sum((values[i] < error - 1e-6) & valid)
            tied = np.sum((abs(values[i] - error) <= 1e-6) & valid)
            record[method] = {"error": error, "rank": float(less + (tied + 1) / 2)}
        result.append(record)
    return result


def summarize(rows):
    methods = ("raw_rows", "independent_rgb_coordinates_deg", "central_stereo_deg",
               "paper_curve_px", "paper_curve_gate_then_direction", "noncentral_epipolar_deg")
    summary = {}
    for method in methods:
        measurements = [r[method] for r in rows if method in r]
        if measurements:
            ranks = np.array([x["rank"] for x in measurements])
            summary[method] = {"evaluated": len(ranks),
                               "mean_reciprocal_rank": float(np.mean(1 / ranks)),
                               "rank_at_most_3": float(np.mean(ranks <= 3))}
            if method != "paper_curve_gate_then_direction":
                summary[method]["median_error"] = float(np.median([x["error"] for x in measurements]))
    for method in ("raw_rows", "paper_curve_px"):
        errors = np.array([r[method]["error"] for r in rows if method in r])
        summary[method]["within_1_native_pixel"] = float((errors <= 1).mean())
        summary[method]["within_2_native_pixels"] = float((errors <= 2).mean())
    summary["paper_two_pixel_shortlist_median_candidate_fraction"] = float(np.median(
        [r["two_pixel_shortlist_fraction"] for r in rows]))
    return summary


def calibration_transfer(people):
    """Use one lamp partition to select geometry and the other to score it."""
    reports = {}
    gate = "paper_curve_gate_then_direction"
    independent = "independent_rgb_coordinates_deg"
    all_scored = []
    for person, group in people.items():
        rows = group["measurements"]
        partitions = []
        scores = []
        for selected in (False, True):
            calibration = [r for r in rows if r["calibration_lamp"] == selected]
            test = [r for r in rows if r["calibration_lamp"] != selected]
            coverage = np.mean([r["true_within_two_pixels"] for r in calibration])
            mode = gate if coverage >= .8 else independent
            scored = [(r[mode]["rank"] <= 3, r[independent]["rank"] <= 3, r[gate]["rank"] <= 3) for r in test]
            scores.extend(scored)
            partitions.append({"calibration_lamps": len(calibration) // 2, "test_lamps": len(test) // 2,
                               "calibration_two_pixel_recall": float(coverage), "test_method": mode,
                               "test_top3": np.mean(scored, axis=0).tolist()})
        reports[person] = {"top3": np.mean(scores, axis=0).tolist(), "partitions": partitions}
        all_scored.extend(scores)
    macro = np.array([row["top3"] for row in reports.values()])
    diff = macro[:, 0] - macro[:, 1]
    rng = np.random.default_rng(28055)
    sims = diff[rng.integers(len(diff), size=(10000, len(diff)))].mean(axis=1)
    return {"test_columns": ["calibration-selected", "independent", "always-gated"],
            "calibration_two_pixel_recall_threshold": .8,
            "trial_average_top3": np.mean(all_scored, axis=0).tolist(),
            "subject_average_top3": macro.mean(axis=0).tolist(),
            "subject_bootstrap_ci95_for_selected_gain": np.quantile(sims, (.025, .975)).tolist(),
            "by_person": reports}


def run(destination):
    geometry = read_json(GEOMETRY)
    by_person = defaultdict(lambda: defaultdict(dict))
    for row in read_json(GLINTS):
        by_person[row["person"]][row["lamp"]][row["eye"]] = row
    results = {}
    for person, by_lamp in sorted(by_person.items()):
        # No correspondences or target directions are used to fit a pose, warp,
        # or orientation. Rank against all other accepted binocular glint locations.
        names = sorted(lamp for lamp, sides in by_lamp.items() if set(sides) == {0, 1})
        calibration = geometry[person]
        camera = np.asarray(calibration["K"])
        views, lamps = [], []
        for side, observed in enumerate(calibration["eyes"]):
            center, axes = pose_seeds(observed)
            view = stereo.trace([by_lamp[name][side]["pixel"] for name in names], camera, center, axes[0])
            views.append(view)
            lamps.append(np.asarray(names)[view.indices])
        frame = stereo.stereo_frame(*views)
        shared = np.intersect1d(*lamps)
        directions = []
        for i, j in ((0, 1), (1, 0)):
            keep = np.isin(lamps[i], shared)
            ref = views[i]
            subset = stereo.View(ref.center, ref.outward, ref.pixels[keep], ref.points[keep], ref.directions[keep],
                                 ref.indices[keep])
            records = check_direction(subset, views[j], camera, np.searchsorted(lamps[j], lamps[i][keep]), frame)
            directions.extend(dict(data, anchor_eye=i, lamp=lamp,
                                   calibration_lamp=by_lamp[lamp][i]["calibration_lamp"])
                              for data, lamp in zip(records, lamps[i][keep], strict=True))
        results[person] = {"accepted_pairs": len(names), "traceable_pairs": len(shared),
                           "summary": summarize(directions), "measurements": directions}
    all_rows = [row for data in results.values() for row in data["measurements"]]
    write_json(destination, {"people": len(results), "traceable_pairs": len(all_rows) // 2,
                            "pooled_summary": summarize(all_rows), "by_person": results,
                            "crossfit_calibration": calibration_transfer(results)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)


if __name__ == "__main__":
    main()
