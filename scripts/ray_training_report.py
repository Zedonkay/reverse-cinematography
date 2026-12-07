"""Summarize paired ray-model results and plot settings in columns."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from reverse_cinematography.io import read_json, write_json


TITLES = {
    "held-out-people": "New people",
    "held-out-people-and-lamps": "New people and lamps",
    "held-out-people-and-expression": "New people and expression",
}
MODELS = {
    "scratch": "Scratch",
    "frozen-pretrained": "Frozen\nImageNet",
    "finetuned-pretrained": "Fine-tuned\nImageNet",
    "DINOv2": "Frozen\nDINOv2",
    "finetuned-synthetic": "Fine-tuned\nsynthetic",
}
INPUTS = {
    "face-only": ("Face only", "#838995"),
    "raw-eye": ("Raw eye", "#2974a8"),
    "corneal-rays": ("Traced rays", "#006b5f"),
    "shuffled-rays": ("Shuffled rays", "#bd6c24"),
}


def setting_summary(payloads):
    labels = payloads[0]["labels"]
    people = np.asarray([row["person"] for row in labels])
    identities = np.unique(people)
    bootstrap = np.random.default_rng(15).integers(0, len(identities), (20_000, len(identities)))
    summary = {"frames": len(labels), "people": identities.tolist(), "models": {}}
    for payload in payloads:
        if payload["labels"] != labels:
            raise ValueError("Model runs must score the same images in the same order")
        for name, conditions in payload["scores"].items():
            if name in summary["models"]:
                raise ValueError(f"Multiple results for {name}")
            model = summary["models"][name] = {"error": {}, "paired": {}}
            person_means = {}
            for condition, scores in conditions.items():
                model["error"][condition] = {}
                for resolution, samples in scores.items():
                    values = np.asarray(samples)
                    means = np.stack([values[:, people == identity].mean(axis=1) for identity in identities])
                    model["error"][condition][resolution] = {
                        "mean": float(means.mean()),
                        "per_seed": means.mean(axis=0).tolist(),
                        "per_person": dict(zip(identities, means.mean(axis=1).tolist(), strict=True)),
                    }
                    if resolution == "native":
                        person_means[condition] = means
            for reference in ("raw-eye", "shuffled-rays"):
                delta = (person_means["corneal-rays"] - person_means[reference]).mean(axis=1)
                model["paired"][reference] = {"delta": float(delta.mean()),
                                               "people_improved": int(np.sum(delta < 0)),
                                               "person_bootstrap_95": np.quantile(delta[bootstrap].mean(axis=1),
                                                                                 (.025, .975)).tolist()}
    return summary


def plot(results, title, output):
    plt.rcParams.update({"font.size": 13, "axes.spines.top": False, "axes.spines.right": False})
    figure, axes = plt.subplots(2, len(results), figsize=(5.5 * len(results), 7.6), squeeze=False, sharey="row")
    figure.subplots_adjust(left=.085, right=.985, top=.8, bottom=.115, wspace=.09, hspace=.12)
    max_error = max(metrics["native"]["mean"] for result in results.values()
                    for model in result["models"].values() for metrics in model["error"].values())
    for column, (setting, result) in enumerate(results.items()):
        top, bottom = axes[:, column]
        names = [name for name in MODELS if name in result["models"]]
        xs = np.arange(len(names))
        for index, (condition, (label, color)) in enumerate(INPUTS.items()):
            means = [result["models"][name]["error"][condition]["native"]["mean"] for name in names]
            top.bar(xs + (index - 1.5) * .18, means, width=.17, color=color, label=label)
        top.set_title(TITLES[setting], fontsize=17, weight="semibold", pad=13)
        top.set_ylim(0, max_error * 1.12)
        top.set_xticks(xs, [])
        bottom.axhline(0, color="#666b73", lw=1, linestyle="--", zorder=1)
        for x, name in zip(xs, names, strict=True):
            pair = result["models"][name]["paired"]["raw-eye"]
            low, high = pair["person_bootstrap_95"]
            bottom.vlines(x, low, high, color="#006b5f", lw=2.3)
            bottom.scatter(x, pair["delta"], color="#006b5f", s=65, zorder=3)
        bottom.set_xticks(xs, [MODELS[name] for name in names])
        for axis in (top, bottom):
            axis.set_xlim(-.55, len(xs) - .45)
            axis.grid(axis="y", alpha=.24)
            axis.set_axisbelow(True)
    axes[0, 0].set_ylabel("Mean direction error (°)", fontsize=15)
    axes[1, 0].set_ylabel("Traced minus raw (°)", fontsize=15)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", bbox_to_anchor=(.5, .941), ncols=4, frameon=False, fontsize=14)
    figure.suptitle(title, y=.98, fontsize=23, weight="semibold")
    figure.savefig(output, dpi=170, facecolor="white")
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("title")
    parser.add_argument("runs", type=Path, nargs="+")
    args = parser.parse_args()
    results = {}
    for setting in TITLES:
        paths = [run / setting / "test.json" for run in args.runs]
        payloads = [read_json(path) for path in paths if path.is_file()]
        if payloads:
            results[setting] = setting_summary(payloads)
    if not results:
        parser.error("No scored settings")
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / "summary.json", results)
    plot(results, args.title, args.output / "comparison.png")


if __name__ == "__main__":
    main()
