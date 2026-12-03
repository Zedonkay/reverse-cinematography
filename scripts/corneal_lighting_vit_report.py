"""Report paired gains for all RGB input comparisons and development-selected lighting cases."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from reverse_cinematography.io import read_json, write_json
from scripts import corneal_lighting_vit as study
from scripts import corneal_lighting_vit_data as stage
from scripts import corneal_source_sweep as sweep
from scripts.corneal_source_scale_compare import at_false_alarm_rate


def load(directory, phase):
    records = {}
    for regime in study.REGIMES:
        for modality in study.MODES:
            name = f"{regime}-{modality}"
            with np.load(directory / f"{phase}-{name}.npz") as values:
                records[name] = dict(values.items())
    if any(not np.array_equal(v["ids"], next(iter(records.values()))["ids"]) for v in records.values()):
        raise ValueError("Models must share the same paired trial order")
    return records


def two_light_groups(rows):
    positive = np.asarray([bool(row["ratio"]) for row in rows])
    groups = {"all_two_light_trials": positive}
    for value in sorted({r["ratio"] for r in rows if r["ratio"]}):
        groups[f"fill_{value:.0%}"] = np.asarray([r["ratio"] == value for r in rows])
    for value in sorted({r["separation_bin"] for r in rows if r["ratio"]}):
        groups[f"separation_{value}_deg"] = positive & np.asarray([r["separation_bin"] == value for r in rows])
    for catalog in sorted({r["catalog"] for r in rows}):
        groups[catalog] = positive & np.asarray([r["catalog"] == catalog for r in rows])
    return groups


def conditions(rows, validation, test, contrasts):
    scores = {}
    for first, second in contrasts:
        values = {}
        for phase, data in (("development", validation), ("held_out", test)):
            scope = [rows[i] for i in data[first]["ids"]]
            difference = data[first]["both_sources"].astype(float) - data[second]["both_sources"]
            values[phase] = {name: {"trials": int(group.sum()), "gain": float(difference[group].mean())}
                             for name, group in two_light_groups(scope).items() if group.any()}
        options = {k: v for k, v in values["development"].items()
                   if k != "all_two_light_trials" and v["trials"] >= 60 and v["gain"] > 0}
        if options:
            chosen = max(options, key=lambda k: options[k]["gain"])
            values["candidate_chosen_on_development"] = {
                "condition": chosen, "development": options[chosen], "held_out": values["held_out"].get(chosen),
            }
        scores[f"{first} vs {second}"] = values
    return scores


def figure(scores, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    features = [("radiance_relative_l1", "RGB light-field error", 1, ".2f"),
                ("key_direction_mae_deg", "Key error (°)", 1, ".1f"),
                ("matched_sources", "Both lights localized at 10% false alarms (%)", 100, ".1f")]
    labels = ["Portrait", "Both eye images", "Portrait + eyes"]
    methods = ("Frozen lighting model + head", "Standalone ViT")
    fig, axes = plt.subplots(3, 2, figsize=(11.6, 9.4), layout="constrained")
    fig.suptitle("Lighting estimates from independently recovered corneal RGB", fontsize=19, fontweight="bold")
    for row, (name, label, scale, digits) in enumerate(features):
        high = max(v[name] for v in scores.values()) * scale
        for col, (regime, method) in enumerate(zip(study.REGIMES, methods, strict=True)):
            ax = axes[row, col]
            if row == 0:
                ax.set_title(method, fontsize=14, pad=10)
            values = [scores[f"{regime}-{m}"][name] * scale for m in study.MODES]
            bars = ax.barh(range(3), values, color=["#8793a1", "#1c786a", "#2d5591"], height=.58)
            ax.invert_yaxis()
            ax.set_yticks(range(3), labels if col == 0 else ("", "", ""), fontsize=11)
            ax.set_xlim(0, high * 1.19)
            ax.set_xlabel(label, fontsize=11)
            ax.bar_label(bars, labels=[format(v, digits) for v in values], padding=4, fontsize=10)
            ax.spines[["top", "right", "left"]].set_visible(False)
            ax.grid(axis="x", alpha=.18)
            ax.set_axisbelow(True)
    fig.savefig(path, dpi=145, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, default=stage.ROOT, nargs="?")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    run = args.root / "runs" / f"seed-{args.seed}"
    rows = read_json(args.root / "dataset/rows.json")
    report = read_json(run / "test-report.json")
    data = SimpleNamespace(rows=rows, parts=sweep.folds_parts(rows))
    development, test = load(run, "val"), load(run, "test")
    contrast = [(f"{r}-{a}", f"{r}-{b}") for r in study.REGIMES
                for a, b in (("eyes", "portrait"), ("both", "portrait"), ("both", "eyes"))]
    regime = [(f"direct-vit-{m}", f"frozen-head-{m}") for m in study.MODES]
    scope = [rows[i] for i in data.parts["test"]]
    operating_point = {name: at_false_alarm_rate(values["layout"], scope) for name, values in test.items()}
    write_json(run / "paired-report.json", {"test": report["test"], "selected_epochs": report["selected_epochs"],
                                            "gains": study.compare(test, data, contrast + regime),
                                            "conditional_source_recovery": conditions(rows, development, test, contrast),
                                            "descriptive_matched_test_false_alarm": operating_point})
    figure({name: dict(value, matched_sources=operating_point[name]["joint sources"])
            for name, value in report["test"].items()}, run / "lighting-results.png")


if __name__ == "__main__":
    main()
