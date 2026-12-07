"""Train matched eye-signal controls on a prepared SPLiT scene-grouped study."""

import argparse
from collections import defaultdict
import os
from pathlib import Path

import numpy as np
import torch

from reverse_cinematography import evaluate, io, metrics, model
from reverse_cinematography.sphere import angular


BASELINE = "face-only"
CONTROLS = ("support-only", "shuffled-rgb")
CONDITIONS = (BASELINE, *CONTROLS, "face-cornea")
STATS = ("direction_deg", "map_loss", "weighted_recall")


def ablate(obs, condition, sample):
    """Keep the original support and change the RGB values in that support."""
    rgb = np.zeros_like(obs["cornea"])
    if condition == "shuffled-rgb":
        supported = obs["valid"].astype(bool)
        values = obs["cornea"][supported]
        # Fixed per portrait and shared across folds, seeds and epochs.
        rng = np.random.default_rng(int(io.signature(sample)[:16], 16))
        rgb[supported] = values[rng.permutation(len(values))]
    elif condition != "support-only":
        raise ValueError(f"Unknown control: {condition}")
    return {**obs, "cornea": rgb}


def verify_rows(rows, expected):
    signatures = {}
    for row in rows:
        path = row["path"]
        provenance = io.read_json(path / "provenance.json")
        record = {key: value for key, value in row.items() if key != "path"}
        inputs = provenance["inputs"]
        if record != inputs["record"] or io.signature(inputs) != provenance["signature"]:
            raise ValueError(f"Changed prepared metadata for {row['id']}")
        if model.eligible(row) and io.file_hash(path / "maps.npz") != inputs["maps_sha256"]:
            raise ValueError(f"Changed prepared maps for {row['id']}")
        signatures[row["id"]] = provenance["signature"]
    if signatures != expected:
        raise ValueError("Prepared roster differs from the original run")


def train_controls(folder, original, output, device):
    study = folder / "study.json"
    config = io.read_json(original / "training.json")
    if config["study"] != io.signature(io.read_json(study)):
        raise ValueError(f"Study changed for {folder}")
    if (config["mode"], config["device"], config["torch"]) != ("measured", device, str(torch.__version__)):
        raise ValueError("Use the original device type and PyTorch version for matched training")
    rows = model.measured_cohort(folder, study, ("train", "val"))
    verify_rows(rows, config["development"])
    model.lock(output / "training.json", {
        "original": config,
        "controls": list(CONTROLS),
        "entrypoint": io.file_hash(__file__),
        "model": io.file_hash(model.__file__),
        "numpy": np.__version__,
    })
    development = [(row, model.observe(row)) for row in rows if model.eligible(row)]
    validation = {}
    for control in CONTROLS:
        data = {split: [ablate(obs, control, row["id"]) for row, obs in development if row["split"] == split]
                for split in ("train", "val")}
        for seed in config["seeds"]:
            name = f"{control}-{seed}"
            validation[name] = model.train_one(data["train"], data["val"], "face-cornea",
                                               seed, config, output / f"{name}.pt", device)
    io.write_json(output / "validation.json", validation)


def score_fold(folder, original, output, config, device):
    test_lock = io.read_json(original / "test-protocol.json")
    if config != test_lock["metrics"]:
        raise ValueError("Metrics differ from the original test protocol")
    rows = model.measured_cohort(folder, folder / "study.json", ("test",))
    verify_rows(rows, test_lock["data"])
    seeds = io.read_json(original / "training.json")["seeds"]
    paths = {}
    for seed in seeds:
        for condition in CONDITIONS:
            directory = output if condition in CONTROLS else original
            name = f"{condition}-{seed}"
            path = directory / f"{name}.pt"
            digest = io.file_hash(path)
            if directory == original and test_lock["heads"][name] != digest:
                raise ValueError(f"Changed original checkpoint: {path}")
            paths[condition, seed] = (path, digest)
    model.lock(output / "test-protocol.json", {
        "original": test_lock,
        "heads": {f"{condition}-{seed}": digest for (condition, seed), (_, digest) in paths.items()},
        "scoring": {module.__name__: io.file_hash(module.__file__) for module in (evaluate, metrics)},
    })

    results = []
    observations = [(row, model.observe(row)) for row in rows if model.eligible(row)]
    for (condition, seed), (path, _) in paths.items():
        state = torch.load(path, map_location="cpu", weights_only=True)
        head = model.UNet().to(device).eval()
        head.load_state_dict(state["best_weights"])
        for row, obs in observations:
            evidence = ablate(obs, condition, row["id"]) if condition in CONTROLS else obs
            input_condition = BASELINE if condition == BASELINE else "face-cornea"
            prediction = model.infer(head, evidence, input_condition, device)
            result = evaluate.add_score(prediction, obs, row, condition, seed, config)
            # Score the dominant peak on every portrait, as in the measured pilot.
            target_peak, _ = metrics.peak_region(metrics.luminance(obs["target"], config["smoothing_deg"]))
            predicted_peak, _ = metrics.peak_region(metrics.luminance(prediction, config["smoothing_deg"]))
            if target_peak is not None:
                result["direction_deg"] = float(angular(predicted_peak, target_peak)) if predicted_peak is not None else 180.
            results.append({**result, "fold": folder.name})
    io.write_json(output / "held-out.json", results)
    return results


def summarize(rows, groups):
    paired = defaultdict(dict)
    for row in rows:
        key = (row["id"], row["seed"])
        if row["condition"] in paired[key]:
            raise ValueError(f"Duplicate held-out score for {key}")
        paired[key][row["condition"]] = row
    deltas = defaultdict(list)
    portraits = defaultdict(list)
    for (sample, seed), scores in paired.items():
        if set(scores) != set(CONDITIONS):
            raise ValueError(f"Incomplete paired scores for {(sample, seed)}")
        base = scores[BASELINE]
        for condition, row in scores.items():
            values = {key: row[key] for key in STATS if key in base and key in row}
            portraits[sample, condition].append(values)
            deltas[sample, condition].append({key: value - base[key] for key, value in values.items()})

    def means(items):
        return {key: float(np.mean([row[key] for row in items if key in row]))
                for key in STATS if any(key in row for row in items)}

    summary = {}
    for name, all_ids in groups.items():
        summary[name] = {}
        for condition in CONDITIONS:
            ids = sorted(sample for sample in all_ids if (sample, condition) in portraits)
            effects = [means(deltas[sample, condition]) for sample in ids]
            summary[name][condition] = {
                "means": means([means(portraits[sample, condition]) for sample in ids]),
                "delta_from_face_only": means(effects),
                "counts": {key: sum(key in row for row in effects) for key in STATS},
            }
    return summary


def plot(summary, path):
    import matplotlib.pyplot as plt

    labels = ("Support only", "Shuffled RGB", "Aligned RGB")
    metrics_to_plot = (
        ("direction_deg", "Dominant direction error", "Change (°)", 1),
        ("map_loss", "Map loss", "Change in loss", 1),
        ("weighted_recall", "Energy-weighted lobe recall", "Change (pp)", 100),
    )
    fig, axes = plt.subplots(3, 2, figsize=(12, 10), sharex=True, sharey="row", layout="constrained")
    fig.suptitle("What does the eye signal add to the face-only estimate?", fontsize=20)
    fig.supxlabel("Held-out portrait means. Effects are paired with the same face-only predictions.", fontsize=12)
    for i, (key, title, unit, scale) in enumerate(metrics_to_plot):
        limit = max(abs(summary[setting][condition]["delta_from_face_only"][key] * scale)
                    for setting in ("indoor", "outdoor") for condition in CONDITIONS[1:])
        for j, setting in enumerate(("indoor", "outdoor")):
            ax = axes[i, j]
            values = [summary[setting][condition]["delta_from_face_only"][key] * scale
                      for condition in CONDITIONS[1:]]
            count = summary[setting][BASELINE]["counts"][key]
            arrow = "↑" if key == "weighted_recall" else "↓"
            ax.set_title(f"{setting.title()} · {title} {arrow} · n={count}", fontsize=13)
            ax.axhline(0, color="#687586", linewidth=1)
            ax.scatter(labels, values, s=74, color=["#60758e", "#bf762f", "#20766f"], zorder=3)
            ax.set_ylim(-limit * 1.24 or -1, limit * 1.24 or 1)
            ax.grid(axis="y", alpha=.25)
            ax.tick_params(axis="both", labelsize=11)
            if j == 0:
                ax.set_ylabel(unit, fontsize=12)
    with io.atomic_file(path) as temp:
        fig.savefig(temp, format="png", dpi=180)
    plt.close(fig)


def run(study, output, device):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(4)
    cohort = study / "cohort"
    groups = io.read_json(cohort / "groups.json")
    folds = [f"fold-{index}" for index, _ in enumerate(io.read_json(cohort / "folds.json"), 1)]
    config = evaluate.scoring_config(study / "metrics.json")
    with io.workspace_lock(output, sections=folds):
        for fold in folds:
            train_controls(cohort / fold, study / "runs" / fold, output / fold, device)
            print(f"Trained controls for {fold}", flush=True)
        rows = []
        for fold in folds:
            rows.extend(score_fold(cohort / fold, study / "runs" / fold, output / fold, config, device))
            print(f"Scored held-out portraits for {fold}", flush=True)
        settings = {"overall": {sample for group in groups.values() for sample in group["eligible"]}}
        if {row["id"] for row in rows} != settings["overall"]:
            raise ValueError("Held-out scores do not cover the locked eligible portraits")
        for setting in ("indoor", "outdoor"):
            settings[setting] = {sample for group in groups.values() if group["environment"] == setting
                                 for sample in group["eligible"]}
        settings.update({name: group["eligible"] for name, group in groups.items()})
        summary = summarize(rows, settings)
        io.write_json(output / "summary.json", summary)
        plot(summary, output / "ablation.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path, help="Completed SPLiT-only experiment directory")
    parser.add_argument("output", type=Path, help="Dedicated output directory")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    run(args.study, args.output, args.device)


if __name__ == "__main__":
    main()
