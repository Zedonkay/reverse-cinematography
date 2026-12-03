"""Plot paired light-layout ranking on directly captured photographs."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

from reverse_cinematography.io import read_json


LABELS = {"portrait": "Portrait", "raw": "Raw eye", "rays": "Corneal rays",
          "portrait-raw": "Portrait + raw eye", "portrait-rays": "Portrait + rays",
          "optical": "Optical contrast", "portrait-optical": "Portrait + optical contrast"}
COLORS = ("#27374D", "#D58D26", "#267C7E", "#8F6692", "#B9433A", "#5F6F52", "#315B89")
SETTINGS = {"all candidates": "All lamp choices", "within 38 degrees": "Choices ≤38° apart",
            "similar photographed shading": "Similar cheek and mouth shading"}


def plot(root):
    report = read_json(root / "report.json")
    fig, axes = plt.subplots(2, len(SETTINGS), figsize=(14.7, 8.5), sharey="row")
    x = np.arange(len(LABELS))
    for col, (setting, label) in enumerate(SETTINGS.items()):
        data = report["settings"][setting]["usable eye"]
        baseline = data["portrait"]["accuracy"]
        accuracy = np.array([data[name]["accuracy"] for name in LABELS]) * 100
        values = accuracy - baseline * 100
        ci = np.array([data[name]["difference_vs_portrait_ci95"] for name in LABELS]) * 100
        first, second = axes[:, col]
        first.bar(x, accuracy, color=COLORS, width=.72)
        first.axhline(50, color="#767E87", linewidth=1, linestyle=":")
        first.set_ylim(0, 105)
        first.set_title(label, fontweight="bold", fontsize=14, pad=12)
        first.text(.5, .035, f"{data['portrait']['decisions']:,} decisions", ha="center", fontsize=10,
                   transform=first.transAxes, color="white",
                   bbox={"facecolor": "#27374D", "edgecolor": "none", "alpha": .9, "pad": 3})
        second.axhline(0, linewidth=1, color="#767E87")
        second.vlines(x[1:], ci[1:, 0], ci[1:, 1], colors=COLORS[1:], linewidth=2)
        second.scatter(x, values, c=COLORS, s=40, zorder=3)
        for ax in (first, second):
            ax.set_xticks([])
            ax.tick_params(axis="y", labelsize=12)
            ax.grid(axis="y", alpha=.24)
            ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)
    axes[0, 0].set_ylabel("Correct choices (%)", fontsize=13)
    axes[1, 0].set_ylabel("Gain vs portrait (points)", fontsize=13)
    fig.suptitle("Can the eye distinguish directly captured lighting setups?", fontweight="bold", fontsize=22)
    fig.subplots_adjust(left=.10, right=.97, top=.85, bottom=.18, wspace=.14, hspace=.23)
    fig.legend([Patch(facecolor=color) for color in COLORS], LABELS.values(), ncol=4, loc="lower center",
               bbox_to_anchor=(.52, .052), frameon=False, fontsize=12)
    fig.text(.52, .025, "Held-out people · 95% intervals resample people · Dotted line shows chance",
             ha="center", fontsize=10, color="#343A46")
    fig.savefig(root / "real-layout-ranking.png", dpi=160, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    plot(parser.parse_args().root)
