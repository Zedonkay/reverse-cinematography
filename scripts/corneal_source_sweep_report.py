"""Audit and plot the held-out POLAR source sweep."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

from reverse_cinematography.io import read_json, write_json
from reverse_cinematography.sphere import angular
from scripts.corneal_source_report import crossed_interval
from scripts.corneal_source_sweep import (
    MATCH_DEG, RATIOS, SEPARATIONS, WIDTHS, angular_grid, folds_parts, optical_predictions,
)

LABELS = {"portrait/seed-0": "Portrait", "raw/seed-0": "Raw eye",
          "rays/seed-0": "Corneal rays", "portrait-raw/seed-0": "Portrait + raw eye",
          "portrait-rays/seed-0": "Portrait + rays", "optical": "Optical peaks"}
COLORS = ("#27374D", "#D58D26", "#267C7E", "#8F6692", "#B9433A", "#5F6F52")
DASHES = ("-", "--", "-", "--", "-", ":")
COMPARISONS = (("portrait-rays/seed-0", "portrait/seed-0"), ("portrait-raw/seed-0", "portrait/seed-0"),
               ("rays/seed-0", "raw/seed-0"),
               ("portrait-rays/seed-0", "portrait-raw/seed-0"), ("optical", "portrait/seed-0"))


def comparisons(root, indexed):
    result = {}
    sets = [("single", "direction_error", lambda r: r["ratio"] is None),
            ("single", "width_error", lambda r: r["ratio"] is None),
            ("all fills", "weighted_recall", lambda r: bool(r["ratio"])),
            ("all fills", "both_found", lambda r: bool(r["ratio"])),
            ("fill outside either eye", "both_found", lambda r: bool(r["ratio"]) and not r["fill_supported"]),
            ("fill within either eye", "both_found", lambda r: bool(r["ratio"]) and r["fill_supported"]),
            ("no fill", "second_reported", lambda r: r["ratio"] == 0)]
    sets.extend((f"{ratio:.0%} fill", "both_found", lambda r, strength=ratio: r["ratio"] == strength)
                for ratio in RATIOS if ratio)
    sets.extend((f"{width} degree key", "width_error",
                 lambda r, target=width: r["ratio"] is None and r["width_bin"] == target)
                for width in WIDTHS)
    for treatment, baseline in COMPARISONS:
        if treatment not in indexed or baseline not in indexed:
            continue
        first, second = indexed[treatment], indexed[baseline]
        ids = [key for key in first if key in second]
        found = {}
        for scope, metric, predicate in sets:
            kept = [key for key in ids if predicate(first[key])]
            diff = np.array([first[k][metric] - second[k][metric] for k in kept])
            found[f"{scope} / {metric}"] = ({"pairs": len(kept), **crossed_interval(diff, [first[k] for k in kept])}
                                           if kept else {"pairs": 0})
        result[f"{treatment} vs {baseline}"] = found
    write_json(root / "paired-effects.json", result)


def angular_plot(data, path):
    metrics = (("direction_error", "Key direction MAE"), ("width_error", "Key width MAE"))
    fig, axes = plt.subplots(len(metrics), len(WIDTHS), figsize=(15.5, 7.7), sharey="row")
    for j, width in enumerate(WIDTHS):
        axes[0, j].set_title(f"{width}° nominal width", fontweight="bold", fontsize=15, pad=12)
        for i, (metric, label) in enumerate(metrics):
            ax = axes[i, j]
            values = [data[m]["width"][str(width)][metric] for m in LABELS]
            ax.bar(np.arange(len(values)), values, color=COLORS, width=.72)
            ax.set_xticks([])
            ax.tick_params(axis="y", labelsize=12)
            ax.grid(axis="y", alpha=.25)
            ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)
            if j == 0:
                ax.set_ylabel(f"{label} (°)", fontsize=13)
    from matplotlib.patches import Patch
    fig.legend([Patch(facecolor=c) for c in COLORS], LABELS.values(), ncol=3, loc="lower center",
               bbox_to_anchor=(.52, .035), fontsize=13, frameon=False)
    fig.suptitle("How well does each input recover the key light?", fontsize=22, fontweight="bold")
    fig.subplots_adjust(left=.09, right=.98, top=.83, bottom=.17, wspace=.14, hspace=.22)
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)


def fill_plot(data, path):
    metrics = (("both_found", "Both lights recovered"), ("weighted_recall", "Energy-weighted recall"),
               ("precision", "Detection precision"))
    fig, axes = plt.subplots(len(metrics), len(SEPARATIONS), figsize=(14.5, 10.2), sharex=True, sharey="row")
    for j, gap in enumerate(SEPARATIONS):
        axes[0, j].set_title(f"{gap}° separation target", fontweight="bold", fontsize=15, pad=12)
        for i, (metric, title) in enumerate(metrics):
            ax = axes[i, j]
            for (method, label), color, dash in zip(LABELS.items(), COLORS, DASHES, strict=True):
                values = [data[method]["fill"][str(gap)][str(ratio)][metric] for ratio in RATIOS[1:]]
                ax.plot(np.arange(len(values)), np.asarray(values) * 100, marker="o", color=color,
                        linestyle=dash, linewidth=2.1, markersize=5.0, label=label)
            ax.set_xticks(np.arange(len(RATIOS) - 1), [f"{r:.0%}" for r in RATIOS[1:]], fontsize=12)
            ax.tick_params(axis="y", labelsize=12)
            ax.grid(alpha=.24)
            ax.spines[["top", "right"]].set_visible(False)
            if j == 0:
                ax.set_ylabel(f"{title} (%)", fontsize=13)
            if i == len(metrics) - 1:
                ax.set_xlabel("Fill power relative to key", fontsize=13)
    for i, (metric, _title) in enumerate(metrics):
        highest = max(data[method]["fill"][str(gap)][str(ratio)][metric] * 100
                      for method in LABELS for gap in SEPARATIONS for ratio in RATIOS[1:])
        axes[i, 0].set_ylim(0, highest * 1.07)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=3, loc="lower center", bbox_to_anchor=(.52, .06),
               fontsize=13, frameon=False)
    false_rate = [data[name]["fill"]["all"]["0.0"]["second_reported"] for name in LABELS]
    note = "False alarms on test portraits with no fill  ·  " + "  ·  ".join(
        f"{label} {rate:.0%}" for label, rate in zip(LABELS.values(), false_rate, strict=True))
    fig.text(.53, .019, note, ha="center", fontsize=10.5, color="#343A46")
    fig.suptitle("How dim can a second light get before it disappears?", fontsize=22, fontweight="bold")
    fig.subplots_adjust(left=.105, right=.98, top=.87, bottom=.18, wspace=.10, hspace=.17)
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)


def operating_points(folds, root):
    output = {}
    directions = np.asarray(read_json(root / "protocol.json")["directions"])
    distances, _ = angular_grid(directions)
    for method in LABELS:
        calibrated, ratios, joint = [], [], []
        for fold, (path, rows, parts) in enumerate(folds, 1):
            val, test = parts["val"], parts["test"]
            if method == "optical":
                optical = np.load(path / "optical.npy").astype(np.float32)
                validation = optical_predictions(optical[val], directions, distances)
                predictions = optical_predictions(optical[test], directions, distances)
            else:
                location = root / "runs" / f"fold-{fold}" / method
                validation = np.load(location / "validation.npy")
                predictions = np.load(location / "test.npy")
            negatives = np.array([rows[i]["ratio"] == 0 for i in val])
            middle, high = np.quantile(validation[negatives, 6], [.5, .9])
            calibrated.append((predictions[:, 6] - high) / max(high - middle, 1e-8))
            ratios.extend(-1 if rows[i]["ratio"] is None else rows[i]["ratio"] for i in test)
            key = np.array([rows[i]["key"] for i in test])
            fill = np.array([rows[i]["fill"] for i in test])
            aligned = ((angular(predictions[:, :3], key) <= MATCH_DEG)
                       & (angular(predictions[:, 3:6], fill) <= MATCH_DEG))
            swapped = ((angular(predictions[:, :3], fill) <= MATCH_DEG)
                       & (angular(predictions[:, 3:6], key) <= MATCH_DEG))
            joint.extend(aligned | swapped)
        scores = np.concatenate(calibrated)
        ratios = np.asarray(ratios)
        joint = np.asarray(joint)
        null = scores[ratios == 0]
        output[method] = {}
        for false_alarm in (.05, .10, .20):
            cutoff = np.quantile(null, 1 - false_alarm, method="higher")
            picked = scores > cutoff
            by_strength = {str(r): float((picked & joint)[ratios == r].mean()) for r in RATIOS[1:]}
            output[method][str(false_alarm)] = {"actual_false_alarm": float(picked[ratios == 0].mean()),
                                                "all_fills": float((picked & joint)[ratios > 0].mean()),
                                                "by_fill_strength": by_strength}
    write_json(root / "matched-false-alarms.json", {"note": "Held-out descriptive operating points. The deployment "
                                                    "threshold is selected on validation and reported separately.",
                                                    "methods": output})


def width_calibration(folds, root):
    methods = {}
    for method in LABELS:
        if method == "optical":
            continue
        predictions = []
        for fold, (_path, rows, parts) in enumerate(folds, 1):
            saved = root / "runs" / f"fold-{fold}" / method
            measures = {}
            for part, filename in (("val", "validation.npy"), ("test", "test.npy")):
                cohort = [rows[i] for i in parts[part]]
                keep = np.array([row["ratio"] is None for row in cohort])
                widths = np.array([row["width"] for row in cohort])[keep]
                nominal = np.array([row["width_bin"] for row in cohort])[keep]
                estimate = np.load(saved / filename)[keep, 7]
                measures[part] = widths, estimate, nominal
            truth, estimate, _nominal = measures["val"]
            design = np.column_stack((estimate, np.ones(len(estimate))))
            scale, offset = np.linalg.lstsq(design, truth, rcond=None)[0]
            truth, estimate, nominal = measures["test"]
            corrected = np.clip(scale * estimate + offset, 3, 68)
            predictions.append(np.column_stack((truth, estimate, corrected, nominal)))
        rows = np.concatenate(predictions)
        truth = rows[:, 0]
        methods[method] = {}
        for mode, column in (("raw output", 1), ("validation calibrated", 2)):
            error = rows[:, column] - truth
            methods[method][mode] = {
                "mean_absolute_error_deg": float(np.abs(error).mean()),
                "spearman": float(spearmanr(rows[:, column], truth).statistic),
                "width_bias_deg": {str(w): float(error[rows[:, 3] == w].mean()) for w in WIDTHS},
            }
    write_json(root / "width-calibration.json", methods)


def run(root):
    table = read_json(root / "test-trials.json")
    report = read_json(root / "report.json")
    methods = report["methods"]
    if any(methods.get(name, {}).get("folds") != [1, 2, 3, 4, 5] for name in LABELS):
        raise ValueError("Five completed folds are required for each plotted method")
    # The sweep creates exactly one set of ratios for each panorama per fold.
    index = {name: {(r["fold"], r["environment"], r["ratio"]): r for r in table[name]} for name in LABELS}
    if any(len(index[name]) != len(table[name]) for name in LABELS):
        raise ValueError("Held-out keys must identify a single matched portrait")
    width_baseline = []
    folds = []
    for fold in range(1, 6):
        path = root / "trials" / f"fold-{fold}"
        rows = read_json(path / "rows.json")
        folds.append((path, rows, folds_parts(rows)))
        val = [r["width"] for r in rows if r["split"] == "val" and r["ratio"] is None]
        target = [r["width"] for r in rows if r["split"] == "test" and r["ratio"] is None]
        width_baseline.extend(np.abs(np.asarray(target) - np.median(val)).tolist())
    joint = {}
    for name in LABELS:
        for row in table[name]:
            row["both_found"] = int(row["matched"] == 2)
        joint[name] = {}
        for gap in (*SEPARATIONS, "all"):
            joint[name][str(gap)] = {}
            for ratio in RATIOS[1:]:
                subset = [r for r in table[name] if r["ratio"] == ratio
                          and (gap == "all" or r["separation_bin"] == gap)]
                value = float(np.mean([r["both_found"] for r in subset]))
                methods[name]["fill"][str(gap)][str(ratio)]["both_found"] = value
                joint[name][str(gap)][str(ratio)] = {"trials": len(subset), "recall": value}
    write_json(root / "joint-recovery.json", {"validation_median_width_baseline_error": float(np.mean(width_baseline)),
                                            "by_separation_and_strength": joint})
    comparisons(root, index)
    operating_points(folds, root)
    width_calibration(folds, root)
    angular_plot(methods, root / "key-light.png")
    fill_plot(methods, root / "secondary-light.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    run(args.root)
