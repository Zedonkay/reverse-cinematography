"""Compare completed long runs with the compact pilot on the same held-out renders."""

import argparse
from pathlib import Path

import numpy as np

from reverse_cinematography.io import read_json, write_json
from scripts.corneal_source_report import crossed_interval
from scripts import corneal_source_sweep as sweep


def metrics(predictions, threshold, rows):
    scored = sweep.score_trials(predictions, threshold, rows)
    return [{**r, "joint": float(s["matched"] == 2), **s} for r, s in zip(rows, scored, strict=True)]


def paired_effect(first, second, metric, condition):
    selected = [(l, r) for l, r in zip(first, second, strict=True) if condition(l)]
    rows = [r for _, r in selected]
    delta = np.asarray([f[metric] - b[metric] for f, b in selected])
    return {"count": len(rows), **crossed_interval(delta, rows)} if rows else {"count": 0}


def at_false_alarm_rate(predictions, rows, rate=.10):
    ratios = np.array([np.nan if row["ratio"] is None else row["ratio"] for row in rows])
    null = ratios == 0
    present = ratios > 0
    confidence = predictions[:, 6]
    threshold = np.quantile(confidence[null], 1 - rate, method="higher")
    above = confidence > threshold
    tied = confidence == threshold
    fraction = np.clip((rate * null.sum() - (above & null).sum()) / (tied & null).sum(), 0, 1)
    accepted = above + fraction * tied
    score = sweep.score_trials(predictions, -np.inf, rows)
    localized = np.array([r["matched"] == 2 for r in score])
    correct = localized * accepted
    people = np.array([row["person"] for row in rows])
    supported = np.array([row.get("fill_supported", False) for row in rows])
    by_person = {}
    for person in np.unique(people):
        positives = (people == person) & present
        negatives = (people == person) & null
        by_person[person] = {"positive_trials": int(positives.sum()), "no_fill_trials": int(negatives.sum()),
                             "false_alarms": float(accepted[negatives].mean()),
                             "joint_sources": float(correct[positives].mean()),
                             "joint_sources_without_presence_gate": float(localized[positives].mean())}
    return {"false alarms": float(accepted[null].mean()),
            "joint sources": float(correct[present].mean()),
            "joint sources without presence gate": float(localized[present].mean()),
            "per_ratio": {str(r): float(correct[ratios == r].mean()) for r in sweep.RATIOS if r},
            "per_optical_support": {group: {"trials": int(mask.sum()),
                                            "joint_sources": float(correct[mask].mean()) if mask.any() else None}
                                    for group, mask in (("in view", present & supported),
                                                        ("outside view", present & ~supported))},
            "per_person_at_shared_cutoff": by_person}


def compare_distilled(root, pilot, folds, output):
    per_fold = {}
    for fold in folds:
        run = root / "fill-distillation" / f"fold-{fold}"
        spec = read_json(run / "test-report.json")["protocol"]
        history = read_json(run / "history.json")
        if history[-1]["steps"] != spec["updates"]:
            raise ValueError(f"Fold {fold} did not reach the recorded update count")
        rows = [r for r in read_json(root / "trials" / f"fold-{fold}" / "rows.json") if r["split"] == "test"]
        pilot_rows = [r for r in read_json(pilot / "trials" / f"fold-{fold}" / "rows.json")
                      if r["split"] == "test"]
        keys = ("person", "family", "environment", "ratio", "width_bin", "key", "fill")
        if any(any(a[k] != b[k] for k in keys) for a, b in zip(rows, pilot_rows, strict=True)):
            raise ValueError(f"Pilot and long-run evaluation differ on fold {fold}")
        methods = {name: run / f"test-{name}.npy" for name in spec["modes"]}
        methods["compact pilot rays"] = pilot / "runs" / f"fold-{fold}" / "rays" / "seed-0" / "test.npy"
        per_fold[str(fold)] = {
            "people": len({r["person"] for r in rows}), "test_images": len(rows),
            "two_source_images": sum(bool(r["ratio"]) for r in rows),
            "updates": history[-1]["steps"], "training_seconds": sum(e["seconds"] for e in history),
            "results": {name: at_false_alarm_rate(np.load(path), rows) for name, path in methods.items()},
        }
    methods = tuple(next(iter(per_fold.values()))["results"])
    pooled = {method: float(np.average([r["results"][method]["joint sources"] for r in per_fold.values()],
                                      weights=[r["two_source_images"] for r in per_fold.values()]))
              for method in methods}
    write_json(output, {"scope": "Descriptive 10% held-out no-fill false-alarm rate in each fold",
                        "pooled_joint_recovery": pooled, "folds": per_fold})


def analyze(root, pilot, folds, output, seed=0):
    tracked = {}
    suite = {}
    calibrated = {}
    per_fold = {}
    for fold in folds:
        target = root / "runs" / f"fold-{fold}" / f"seed-{seed}"
        summary_file = target / "test-report.json"
        if not summary_file.is_file():
            raise ValueError(f"Fold {fold} has no completed held-out evaluation")
        protocol = read_json(summary_file)["protocol"]
        history = read_json(target / "history.json")
        if history[-1]["updates_per_model"] != protocol["expected_updates_per_model"]:
            raise ValueError(f"Fold {fold} did not reach its locked budget")
        path = root / "trials" / f"fold-{fold}" / "rows.json"
        trials = read_json(path)
        val = [r for r in trials if r["split"] == "val"]
        test = [r for r in trials if r["split"] == "test"]
        old_rows = read_json(pilot / "trials" / f"fold-{fold}" / "rows.json")
        fields = ("person", "family", "environment", "width_bin", "ratio", "key", "fill")
        for rows, split in ((val, "val"), (test, "test")):
            old = [r for r in old_rows if r["split"] == split]
            if any(any(a[k] != b[k] for k in fields) for a, b in zip(rows, old, strict=True)):
                raise ValueError("Long run and pilot rows differ")
        entries = {name: target for name in protocol["modes"]}
        entries.update({f"pilot {name}": pilot / "runs" / f"fold-{fold}" / name / "seed-0"
                        for name in protocol["modes"]})
        per_fold[fold] = {}
        for name, location in entries.items():
            if name.startswith("pilot"):
                val_file, test_file = "validation.npy", "test.npy"
            else:
                val_file, test_file = f"validation-{name}.npy", f"test-{name}.npy"
            validation = np.load(location / val_file)
            testing = np.load(location / test_file)
            cutoff = sweep.rule_on_validation(validation, val)
            scored = metrics(testing, cutoff, test)
            suite.setdefault(name, []).extend(scored)
            per_fold[fold][name] = at_false_alarm_rate(testing, test)
            dev_nulls = validation[[r["ratio"] == 0 for r in val], 6]
            median, high = np.quantile(dev_nulls, [.5, .9])
            scale = max(high - median, 1e-8)
            standardized = testing.copy()
            standardized[:, 6] = (testing[:, 6] - high) / scale
            calibrated.setdefault(name, []).append(standardized)
        tracked[fold] = {"updates": history[-1]["updates_per_model"],
                         "training_seconds": sum(e["seconds"] for e in history)}
    selections = {
        "key direction": ("direction_error", lambda x: x["ratio"] is None),
        "key width": ("width_error", lambda x: x["ratio"] is None),
        "joint sources": ("joint", lambda x: bool(x["ratio"])),
        "energy weighted recall": ("weighted_recall", lambda x: bool(x["ratio"])),
        "false alarms": ("second_reported", lambda x: x["ratio"] == 0),
    }
    for ratio in sweep.RATIOS[1:]:
        selections[f"joint sources at {ratio:.0%} fill"] = (
            "joint", lambda x, strength=ratio: x["ratio"] == strength)
    for width in sweep.WIDTHS:
        selections[f"key width at {width} degrees nominal"] = (
            "width_error", lambda x, span=width: x["ratio"] is None and x["width_bin"] == span)
    selections["joint sources with fill in view"] = (
        "joint", lambda x: bool(x["ratio"]) and x["fill_supported"])
    selections["joint sources with fill outside view"] = (
        "joint", lambda x: bool(x["ratio"]) and not x["fill_supported"])
    result, paired = {}, {}
    matched_false_alarms = {}
    for method, rows in suite.items():
        result[method] = {}
        for label, (metric, condition) in selections.items():
            selected = [r[metric] for r in rows if condition(r)]
            result[method][label] = float(np.mean(selected)) if selected else None
        predictions = np.concatenate(calibrated[method])
        matched_false_alarms[method] = at_false_alarm_rate(predictions, rows)
        baselines = ("portrait", "portrait-raw", f"pilot {method}") if not method.startswith("pilot") else ()
        for baseline in baselines:
            if baseline not in suite or baseline == method:
                continue
            paired[f"{method} vs {baseline}"] = {
                label: paired_effect(rows, suite[baseline], metric, condition)
                for label, (metric, condition) in selections.items()
            }
    write_json(output, {"seed": seed, "folds": tracked, "results": result, "paired": paired,
                        "per_fold_at_matched_false_alarms": per_fold,
                        "descriptive_held_out_at_matched_false_alarms": matched_false_alarms})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("pilot", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--folds", type=int, nargs="+", default=[1])
    cli.add_argument("--cornea-only", action="store_true")
    cli.add_argument("--seed", type=int, default=0)
    args = cli.parse_args()
    if args.cornea_only:
        compare_distilled(args.root, args.pilot, args.folds, args.output)
    else:
        analyze(args.root, args.pilot, args.folds, args.output, args.seed)
