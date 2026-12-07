"""Plot paired scratch model errors for the two POLAR preview settings."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from reverse_cinematography.io import atomic_file, read_json, write_json


CONDITIONS = ("face-only", "eyes-only", "face-eyes")
SETTINGS = (("study", "Held-out people"), ("study-held-out-lights", "Held-out people and lamps"))


def report(runs, output):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True, layout="constrained")
    fig.suptitle("Lighting direction from randomly initialized POLAR models", fontsize=18)
    summary = {}
    for ax, (folder, title) in zip(axes, SETTINGS, strict=True):
        result = read_json(runs / folder / "test-report.json")
        ax.set_title(f"{title}\n{len(result['identities'])} people · {result['samples']} portraits", fontsize=13)
        summary[folder] = {}
        for x, name in enumerate(CONDITIONS):
            scores = result["conditions"][name]
            people = {person: float(np.mean([row["mean_deg"] for row in scores["samples"]
                                             if row["identity"] == person]))
                      for person in sorted(result["identities"])}
            summary[folder][name] = {"mean_deg": scores["mean_deg"], "by_identity_deg": people,
                                     "by_seed_deg": scores["by_seed_deg"]}
            offsets = np.linspace(-.12, .12, len(people))
            ax.scatter(x + offsets, list(people.values()), marker="o", s=56, color="#67a69a",
                       label="Each held-out person" if x == 0 else None)
            ax.scatter(x, scores["mean_deg"], marker="D", s=85, color="#203a57",
                       label="All held-out portraits" if x == 0 else None, zorder=3)
        ax.set_xlim(-.45, 2.45)
        ax.set_xticks(range(3), ("Face only", "Eyes only", "Face + eyes"))
        ax.grid(axis="y", alpha=.25)
        ax.tick_params(labelsize=12)
    axes[0].set_ylabel("Mean angular error (°) ↓", fontsize=12)
    axes[1].legend(fontsize=10)
    write_json(output / "summary.json", summary)
    with atomic_file(output / "preview-benchmark.png") as temporary:
        fig.savefig(temporary, format="png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report(args.runs, args.output)


if __name__ == "__main__":
    main()
