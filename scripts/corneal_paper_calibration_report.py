"""Summarize paired calibration effects by person and calibration exposure budget."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from reverse_cinematography.io import read_json, write_json


SHARED = "same pixels, shared pose"
PERSONAL = "same pixels, calibrated personal pose"


def analyze(root, budget):
    glints, optical = {}, {}
    for fold in range(1, 6):
        path = root / "reports" / f"fold-{fold}" / "seed-0" / f"optical-calibration-{budget}.json"
        data = read_json(path)
        for person, eyes in data["per_eye"].items():
            glints[person] = {}
            for method in ("shared pose", "personal pose"):
                error = [e for eye in eyes for e in eye.get("glint_error", {}).get(method, [])]
                if error:
                    glints[person][method] = {"median_degrees": float(np.median(error)), "glints": len(error)}
        for method, settings in data["optical_diagnostic_with_known_key"]["results"].items():
            for setting, people in settings.items():
                for person, ratios in people.items():
                    optical.setdefault(person, {}).setdefault(setting, {})[method] = ratios
    summary = {}
    generator = np.random.default_rng(6147)
    for setting in next(iter(optical.values())):
        summary[setting] = {}
        for ratio in ("0.06", "0.12", "0.25", "0.5"):
            paired = [(p[setting][SHARED][ratio], p[setting][PERSONAL][ratio]) for p in optical.values()]
            if any(a["attempts"] != b["attempts"] for a, b in paired):
                raise ValueError("Calibration comparison must use the same optical support")
            before = np.array([a["correct"] for a, _b in paired])
            after = np.array([b["correct"] for _a, b in paired])
            count = np.array([a["attempts"] for a, _b in paired])
            draw = generator.integers(len(count), size=(6000, len(count)))
            total = count[draw].sum(1)
            differences = (after - before)[draw].sum(1)[total > 0] / total[total > 0]
            summary[setting][ratio] = {"attempts": int(count.sum()), "shared_pose_correct": int(before.sum()),
                                       "personal_pose_correct": int(after.sum()),
                                       "difference_ci95_person_bootstrap": np.quantile(differences, [.025, .975]).tolist()}
    return {"glints": glints, "optical_by_person": optical, "optical_summary": summary}


def figure(reports, output):
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.8), sharey="row")
    colors = ("#3e4d69", "#137f78")
    labels = ("Shared pose", "Personal pose")
    for column, (budget, data) in enumerate(reports.items()):
        people = sorted(data["glints"])
        xs = np.arange(len(people))
        axes[0, column].set_title(f"Up to {budget} reserved lamps per eye", fontsize=16, fontweight="bold")
        for row, label in enumerate(("Median glint direction error (°)", "Weak fill localized (%)")):
            ax = axes[row, column]
            markers = []
            if row == 0:
                for method in ("shared pose", "personal pose"):
                    markers.append([data["glints"][person][method]["median_degrees"] for person in people])
            else:
                for method in (SHARED, PERSONAL):
                    by_person = [data["optical_by_person"][p]["subtracted no-fill exposure"][method]["0.06"]
                                 for p in people]
                    markers.append([100 * row["correct"] / row["attempts"] if row["attempts"] else np.nan for row in by_person])
            for i in xs:
                ax.plot([i, i], [m[i] for m in markers], color="#aab5c2", linewidth=2, zorder=1)
            for values, color, method in zip(markers, colors, labels, strict=True):
                ax.scatter(xs, values, color=color, s=56, zorder=2, label=method)
            ax.set_xticks(xs, people if row == 1 else [])
            ax.set_ylim(bottom=0)
            if row == 1:
                ax.set_ylim(-4, 104)
                ax.set_yticks(np.arange(0, 101, 20))
                ax.set_xlabel("Held-out person", fontsize=13)
            if column == 0:
                ax.set_ylabel(label, fontsize=13)
            ax.tick_params(labelsize=11)
            ax.grid(axis="y", alpha=.24)
            ax.spines[["right", "top"]].set_visible(False)
    handles, names = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", bbox_to_anchor=(.5, .025), ncol=2, frameon=False, fontsize=12)
    fig.suptitle("What personal corneal calibration changes", fontsize=22, fontweight="bold", y=.98)
    fig.text(.54, .921, "Held-out lamps above · 6%-power fill with a matched no-fill reference below",
             fontsize=12.5, color="#3e4653", ha="center")
    fig.subplots_adjust(top=.84, bottom=.145, left=.10, right=.97, hspace=.23, wspace=.22)
    fig.savefig(output, dpi=160, facecolor="white")
    plt.close(fig)


def summarize_learned(root):
    summary = {}
    generator = np.random.default_rng(28199)
    for label, filename in (("portrait and ray architectures", "calibration-thresholds.json"),
                            ("cornea-only supervision models", "eye-calibration-thresholds.json")):
        folds = [read_json(p) for p in sorted((root / "reports").glob(f"fold-*/seed-0/{filename}"))]
        if not folds:
            continue
        methods = {}
        for mode in folds[0]["results"]:
            methods[mode] = {}
            subjects = {}
            for pose in folds[0]["results"][mode]:
                decisions, alarms = [], []
                counts = []
                subjects[pose] = {}
                for fold in folds:
                    entry = fold["results"][mode][pose]
                    people = entry["at_matched_test_fpr"]["per_person_at_shared_cutoff"]
                    if subjects[pose].keys() & people.keys():
                        raise ValueError("Each held-out person must occur in one fold")
                    subjects[pose].update(people)
                    positives = sum(p["positive_trials"] for p in people.values())
                    no_fill = sum(p["no_fill_trials"] for p in people.values())
                    counts.append((positives, no_fill))
                    decisions.append(entry["development_selected_cutoff"]["joint_recovery"])
                    alarms.append(entry["development_selected_cutoff"]["false_alarm_rate"])
                joint = [p["joint_sources"] for p in subjects[pose].values()]
                positives, no_fill = np.asarray(counts).T
                methods[mode][pose] = {
                    "joint_matched_test_fpr": float(np.average(joint, weights=[p["positive_trials"] for p in subjects[pose].values()])),
                    "joint_development_cutoff": float(np.average(decisions, weights=positives)),
                    "false_alarms_development_cutoff": float(np.average(alarms, weights=no_fill)),
                    "positive_trials": int(positives.sum()), "no_fill_trials": int(no_fill.sum()), "people": len(joint),
                }
            before, after = subjects["shared pose, matched pixels"], subjects["personal pose, matched pixels"]
            if before.keys() != after.keys() or any(before[p]["positive_trials"] != after[p]["positive_trials"] for p in before):
                raise ValueError("The model-calibration arms must use the same people and trials")
            people = sorted(before)
            weights = np.array([before[p]["positive_trials"] for p in people])
            diff = np.array([after[p]["joint_sources"] - before[p]["joint_sources"] for p in people])
            draws = generator.integers(len(people), size=(6000, len(people)))
            bootstrap = (diff * weights)[draws].sum(1) / weights[draws].sum(1)
            methods[mode]["matched_pixel_gain_ci95_person_bootstrap"] = np.quantile(bootstrap, [.025, .975]).tolist()
        summary[label] = {"folds": [f["fold"] for f in folds], "complete": len(folds) == 5, "results": methods}
    write_json(root / "reports" / "model-calibration.json", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    reports = {str(budget): analyze(args.root, budget) for budget in (4, 8)}
    write_json(args.root / "reports" / "optical-calibration.json", reports)
    figure(reports, args.root / "reports" / "optical-calibration.png")
    summarize_learned(args.root)


if __name__ == "__main__":
    main()
