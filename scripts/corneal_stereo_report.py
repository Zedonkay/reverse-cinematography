"""Summarize matched held-out lighting recovery by person and correspondence coverage."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from reverse_cinematography.io import read_json, write_json
from scripts import corneal_source_sweep as sweep
from scripts.corneal_stereo_data import MODES

CONTRASTS = (("portrait-independent", "portrait"),
             ("portrait-simple-stereo", "portrait-independent"),
             ("portrait-epipolar", "portrait-simple-stereo"),
             ("portrait-epipolar-matched", "portrait-epipolar"),
             ("portrait-epipolar-matched", "portrait-independent"),
             ("portrait-epipolar-matched", "portrait-simple-stereo"),
             ("portrait-epipolar-matched", "portrait"))


def interval(bootstrap):
    return np.quantile(bootstrap, (.025, .975)).tolist()


def metric(scores, rows):
    key = np.array([r["ratio"] is None for r in rows])
    positive = np.array([bool(r["ratio"]) for r in rows])
    null = np.array([r["ratio"] == 0 for r in rows])
    return {"both_sources": float(np.mean([s["matched"] == 2 for s, keep in zip(scores, positive) if keep])),
            "fill_recall": float(np.mean([s["fill_found"] for s, keep in zip(scores, positive) if keep])),
            "false_alarm": float(np.mean([s["second_reported"] for s, keep in zip(scores, null) if keep])),
            "key_direction_mae_deg": float(np.mean([s["direction_error"] for s, keep in zip(scores, key) if keep])),
            "key_width_mae_deg": float(np.mean([s["width_error"] for s, keep in zip(scores, key) if keep]))}


def cluster_intervals(differences):
    rng = np.random.default_rng(2479)
    # Within an environment the four key/fill ratios share a portrait and
    # light layout. Keep their paired differences together in the resampling.
    profiles = {}
    for person, scenes in differences.items():
        values = np.array([np.mean(trials) for trials in scenes.values()])
        sims = values[rng.integers(len(values), size=(2000, len(values)))].mean(axis=1)
        profiles[person] = {"scenes": len(values), "gain": float(values.mean()),
                            "scene_bootstrap_ci95": interval(sims)}
    people = np.array([r["gain"] for r in profiles.values()])
    macro = {"gain": float(people.mean()), "people": len(people)}
    if len(people) >= 5:
        macro["person_bootstrap_ci95"] = interval(people[rng.integers(len(people), size=(10000, len(people)))].mean(1))
    return {"macro": macro, "by_person": profiles}


def summarize(source, output):
    results = {}
    pairs = {test: defaultdict(lambda: defaultdict(list)) for test in CONTRASTS}
    conditions = {test: defaultdict(lambda: defaultdict(list)) for test in CONTRASTS}
    for fold in range(1, 6):
        complete = sorted((output / "runs" / f"fold-{fold}").glob("seed-*/test-report.json"))
        if not complete:
            continue
        rows = read_json(source / "trials" / f"fold-{fold}" / "rows.json")
        parts = sweep.folds_parts(rows)
        dev, test = ([rows[i] for i in parts[phase]] for phase in ("val", "test"))
        coverage = np.load(output / "stereo" / f"fold-{fold}" / "correspondence_support.npy")
        median_support = np.median(coverage[parts["val"]])
        registration = read_json(output / "stereo" / f"fold-{fold}" / "registration.json")
        for path in complete:
            methods = ("portrait", *MODES)
            protocol = read_json(path)["protocol"]
            history = read_json(path.with_name("history.json"))
            steps = history[-1]["updates_per_model"]
            if steps != 37080 or history[-1]["epoch"] != 36 or set(protocol["modes"]) != set(methods):
                raise ValueError(f"Expected matched 37,080-update arms in {path}")
            key = f"fold-{fold}/{path.parent.name}"
            scored = {}
            for method in methods:
                cutoff = sweep.rule_on_validation(np.load(path.with_name(f"validation-{method}.npy")), dev)
                scored[method] = sweep.score_trials(np.load(path.with_name(f"test-{method}.npy")), cutoff, test)
            results[key] = {"updates_per_model": steps, "validation_median_support": float(median_support),
                            "methods": {m: metric(scored[m], test) for m in methods},
                            "test_people": {p: registration[p] for p in sorted({r["person"] for r in test})}}
            for a, b in CONTRASTS:
                for row, sa, sb, support in zip(test, scored[a], scored[b], coverage[parts["test"]], strict=True):
                    if row["ratio"]:
                        diff = int(sa["matched"] == 2) - int(sb["matched"] == 2)
                        pairs[a, b][row["person"]][row["environment"]].append(diff)
                        band = "above_validation_median" if support > median_support else "at_or_below_validation_median"
                        conditions[a, b][band][(row["person"], row["environment"])].append(diff)
    contrasts = {}
    if results:
        for contrast, people in pairs.items():
            report = cluster_intervals(people)
            report["by_support"] = {
                label: {"gain": float(np.mean([np.mean(x) for x in items.values()])), "person_scenes": len(items)}
                for label, items in conditions[contrast].items()
            }
            contrasts[" minus ".join(contrast)] = report
    write_json(output / "stereo-ablation.json", {
        "completed_fold_seed_suites": len(results), "planned_fold_seed_suites": 10, "suites": results,
        "primary_metric": "Both the key and fill localized within 15 degrees. Confidence threshold set on development null trials.",
        "paired_gains": contrasts,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    summarize(args.source, args.output)


if __name__ == "__main__":
    main()
