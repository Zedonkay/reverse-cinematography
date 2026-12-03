"""Plot matched model development scores against actual optimizer updates."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

from reverse_cinematography.io import read_json


TRACKS = (
    ("End-to-end comparison", "runs/fold-1/seed-0/history.json", "updates_per_model", "validation",
     {"portrait": ("Portrait", "#27374D"), "portrait-raw": ("Portrait + raw eye", "#A57025"),
      "portrait-rays": ("Portrait + rays", "#B64338"), "rays": ("Rays only", "#247F82")}),
    ("Cornea-only supervision", "fill-distillation/fold-1/history.json", "steps", "metrics",
     {"direct": ("Light labels", "#27374D"), "paired-optics": ("Light labels + optical change", "#247F82")}),
)
MEASURES = (
    ("Both sources recovered (%)", ("joint_recovery", "joint_recall"), 100.),
    ("Key direction error (°)", ("single_direction_mae", "key_direction"), 1.),
    ("Key width error (°)", ("single_width_mae", "key_width"), 1.),
)


def plot(root, output):
    fig, axes = plt.subplots(3, 2, figsize=(13.5, 10), sharex="col", sharey="row")
    for col, (title, location, steps, report, methods) in enumerate(TRACKS):
        history = read_json(root / location)
        x = [row[steps] for row in history]
        fixed_budgets = [row[steps] for row in history if row["epoch"] in (12, 24)] if col == 0 else []
        axes[0, col].set_title(title, fontsize=16, fontweight="bold")
        for i, (label, names, scale) in enumerate(MEASURES):
            ax = axes[i, col]
            for method, (name, color) in methods.items():
                y = [row[report][method][names[col]] * scale for row in history]
                ax.plot(x, y, label=name, color=color, linewidth=2.2,
                        marker="o", markersize=3.5 if len(history) < 20 else 2.)
            for updates in fixed_budgets:
                ax.axvline(updates, color="#8B9099", linestyle="--", linewidth=1, zorder=0)
            if col == 0:
                ax.set_ylabel(label, fontsize=12.5)
            if i == 2:
                ax.set_xlabel("Optimizer updates per model", fontsize=12.5)
            ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _pos: f"{int(value):,}"))
            ax.tick_params(axis="both", labelsize=11)
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(alpha=.22)
        handles, labels = axes[0, col].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(.30 if col == 0 else .73, .026),
                   ncol=2 if col == 0 else 1, fontsize=11, frameon=False)
    fig.suptitle("What improves with a larger training budget?", fontsize=21, fontweight="bold")
    fig.text(.56, .925, "Fold 1 development · Second-light thresholds target 10% false alarms",
             ha="center", fontsize=12.5, color="#343A46")
    fig.subplots_adjust(left=.11, right=.97, top=.87, bottom=.14, hspace=.15, wspace=.17)
    fig.savefig(output, dpi=160, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plot(args.root, args.output)
