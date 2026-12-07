"""Train matched eye-only probes for lighting direction, strength and source structure."""

import argparse
from pathlib import Path
from time import monotonic

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from reverse_cinematography.io import file_hash, read_json, workspace_lock, write_json
from reverse_cinematography.model import checkpoint
from reverse_cinematography.sphere import angular, unit
from scripts.cornea_tasks_data import FOLDS, MAP_TYPES


MODEL_TYPES = (*MAP_TYPES, "photometry", "aperture")
SEEDS = (0, 1)
TASKS = ("direction", "strength", "structure")


class EyeProbe(nn.Module):
    def __init__(self, photometry):
        super().__init__()
        if photometry:
            self.encoder = nn.Sequential(nn.Linear(48, 96), nn.LayerNorm(96), nn.SiLU(),
                                         nn.Linear(96, 128), nn.SiLU())
        else:
            self.encoder = nn.Sequential(
                nn.Conv2d(10, 24, 3, 2, 1), nn.GroupNorm(6, 24), nn.SiLU(),
                nn.Conv2d(24, 32, 3, 2, 1), nn.GroupNorm(8, 32), nn.SiLU(),
                nn.Conv2d(32, 48, 3, 2, 1), nn.GroupNorm(8, 48), nn.SiLU(),
                nn.Flatten(), nn.Linear(48 * 4 * 4, 128), nn.SiLU(),
            )
        self.output = nn.Linear(128, 5)

    def forward(self, values):
        encoded = self.output(self.encoder(values)).float()
        return F.normalize(encoded[:, :3], dim=1), encoded[:, 3], encoded[:, 4]


def loss_parts(predicted, truth):
    ray, strength, sources = predicted
    single = truth[:, 4]
    layout = 1 - single
    direction_loss = 1 - (ray * truth[:, :3]).sum(1)
    strength_loss = F.smooth_l1_loss(strength, truth[:, 3], beta=.35, reduction="none")
    count_loss = F.binary_cross_entropy_with_logits(sources, truth[:, 5], reduction="none")
    return torch.stack(((direction_loss * single).sum() / single.sum().clamp_min(1),
                        (strength_loss * single).sum() / single.sum().clamp_min(1),
                        (count_loss * layout).sum() / layout.sum().clamp_min(1)))


@torch.inference_mode()
def predict(model, x, indexes, amp):
    model.eval()
    outputs = []
    for group in indexes.split(256):
        with torch.autocast("cuda", torch.bfloat16, enabled=amp):
            ray, strength, sources = model(x[group])
        outputs.append(torch.cat((ray, strength[:, None], sources[:, None]), dim=-1))
    return torch.cat(outputs)


def fit(x, y, groups, kind, seed, epochs, batch):
    torch.manual_seed(seed)
    device = x.device
    model = EyeProbe(kind == "photometry").to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0012, weight_decay=.003)
    latest = np.full(3, np.inf)
    best_epochs = np.zeros(3, dtype=int)
    best = [None] * 3
    amp = device.type == "cuda"
    train, val, test = (groups[k] for k in ("train", "val", "test"))
    for epoch in range(epochs):
        model.train()
        order = train[torch.randperm(len(train), device=device)]
        for group in order.split(batch):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", torch.bfloat16, enabled=amp):
                parts = loss_parts(model(x[group]), y[group])
                loss = 2 * parts[0] + parts[1:].sum()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.)
            optimizer.step()
        optimizer.param_groups[0]["lr"] = .0012 * (.1 + .9 * (1 + np.cos(np.pi * (epoch + 1) / epochs)) / 2)
        prediction = predict(model, x, val, amp)
        score = loss_parts((prediction[:, :3], prediction[:, 3], prediction[:, 4]), y[val]).cpu().numpy()
        if not np.isfinite(score).all():
            raise FloatingPointError(f"Non-finite {kind} validation loss")
        for index in np.flatnonzero(score < latest):
            latest[index] = score[index]
            best_epochs[index] = epoch + 1
            best[index] = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
    prediction = np.empty((len(test), 5), dtype=np.float32)
    for state, columns in zip(best, (slice(0, 3), 3, 4), strict=True):
        model.load_state_dict(state)
        prediction[:, columns] = predict(model, x, test, amp)[:, columns].cpu().numpy()
    return prediction, best, latest.tolist(), best_epochs.tolist()


def load_inputs(root, mode, device):
    name = "ray" if mode == "aperture" else mode
    values = torch.from_numpy(np.load(root / f"{name}.npy")).to(device=device, dtype=torch.float32)
    if mode == "aperture":
        values[:, :4] = 0
        values[:, 5:9] = 0
    return values


def training_targets(rows, device):
    return torch.as_tensor([[*row["direction"], row["stops"], row["task"] == "single",
                             row["layout"] or 0] for row in rows], dtype=torch.float32, device=device)


def per_trial(rows, predict):
    directions = np.asarray([row["direction"] for row in rows])
    stops = np.asarray([row["stops"] for row in rows])
    sources = np.asarray([row["layout"] or 0 for row in rows], dtype=bool)
    return {
        "direction_deg": angular(predict[:, :3], directions),
        "side_correct": (predict[:, 0] >= 0) == (directions[:, 0] >= 0),
        "strength_stops": np.abs(predict[:, 3] - stops),
        "strength_correct": (predict[:, 3] >= 0) == (stops >= 0),
        "structure_correct": (predict[:, 4] >= 0) == sources,
    }


def prior_predictions(rows, train, count):
    single = [rows[i] for i in train if rows[i]["task"] == "single"]
    prior = np.zeros((count, 5), dtype=np.float32)
    prior[:, :3] = unit(np.mean([row["direction"] for row in single], axis=0))
    prior[:, 3] = np.median([row["stops"] for row in single])
    return prior


def train_fold(root, index, output, device, epochs, batch):
    folder = root / f"fold-{index}"
    rows = read_json(folder / "labels.json")
    indices = {part: np.flatnonzero([row["split"] == part for row in rows])
               for part in ("train", "val", "test")}
    groups = {part: torch.as_tensor(keys, device=device) for part, keys in indices.items()}
    for field in ("person", "environment"):
        sets = [{rows[int(i)][field] for i in ids} for ids in indices.values()]
        if sum(map(len, sets)) != len(set.union(*sets)):
            raise ValueError(f"Unexpected {field} overlap for fold {index}")
    test = [rows[i] for i in indices["test"]]
    write_json(output / "test-labels.json", test)
    targets = training_targets(rows, device)
    results = dict()
    prior = prior_predictions(rows, indices["train"], len(test))
    results["prior"] = {key: values.tolist() for key, values in per_trial(test, prior).items()}
    optical = prior.copy()
    for i, row in enumerate(test):
        if row["optical_direction"] is not None:
            optical[i, :3] = row["optical_direction"]
    results["optical"] = {key: val.tolist() for key, val in per_trial(test, optical).items()
                           if key in ("direction_deg", "side_correct")}
    for mode in MODEL_TYPES:
        path = output / f"{mode}-test.json"
        if not path.exists():
            start = monotonic()
            x = load_inputs(folder, mode, device)
            scores, val, epoch_selection = [], [], []
            for seed in SEEDS:
                prediction, weights, losses, chosen_epochs = fit(x, targets, groups, mode, seed, epochs, batch)
                checkpoint(output / f"{mode}-{seed}.pt",
                           {"weights_by_task": dict(zip(TASKS, weights, strict=True)),
                            "selected_epochs": chosen_epochs, "test_predictions": prediction.tolist()})
                val.append(losses)
                epoch_selection.append(chosen_epochs)
                scores.append(per_trial(test, prediction))
            report = {name: np.mean([row[name] for row in scores], axis=0).tolist() for name in scores[0]}
            write_json(path, {"metrics": report, "validation_losses": val, "epochs": epoch_selection})
            print(f"Fold {index} {mode}: {len(test)} predictions in {monotonic() - start:.1f}s", flush=True)
        results[mode] = read_json(path)["metrics"]
    write_json(output / "results.json", results)
    return test, results


def paired_bootstrap(values, rows, seed):
    """Resample people and environments as crossed axes, weighting observed cells by trial count."""
    _, people = np.unique([row["person"] for row in rows], return_inverse=True)
    _, environments = np.unique([row["environment"] for row in rows], return_inverse=True)
    p, e = people.max() + 1, environments.max() + 1
    sums = np.zeros((p, e))
    counts = np.zeros_like(sums)
    np.add.at(sums, (people, environments), values)
    np.add.at(counts, (people, environments), 1)
    rng = np.random.default_rng(seed)
    first = rng.integers(p, size=(6000, p, 1))
    second = rng.integers(e, size=(6000, 1, e))
    total = counts[first, second].sum(axis=(1, 2))
    samples = sums[first, second].sum(axis=(1, 2))[total > 0] / total[total > 0]
    return {"delta": float(np.mean(values)), "ci95": np.quantile(samples, [.025, .975]).tolist(),
            "people": int(p), "environments": int(e)}


def summarize(test, results, output):
    rows = [sample for fold in test for sample in fold]
    values = {mode: {metric: np.concatenate([fold[mode][metric] for fold in results])
                     for metric in results[0][mode]} for mode in results[0]}
    single = np.asarray([row["task"] == "single" for row in rows])
    public = np.asarray([row["visible"] for row in rows])
    layout = np.asarray([row["structure_visible"] for row in rows])
    glint = np.asarray([row["optical_direction"] is not None for row in rows])
    metrics = {"direction_deg": single, "side_correct": single, "strength_stops": single,
               "strength_correct": single, "structure_correct": ~single}
    reports = {
        "trial_counts": {"total": len(rows), "single_lamp": int(single.sum()), "structure": int((~single).sum()),
                         "people": len({row["person"] for row in rows}),
                         "environments": len({row["environment"] for row in rows}),
                         "single_test_leds": len({row["lamps"][0] for row in rows if row["task"] == "single"}),
                         "test_layout_centers": len({row["layout_center"] for row in rows if row["task"] == "structure"}),
                         "test_layout_patterns": len({(row["layout_center"], *row["layout_endpoints"])
                                                      for row in rows if row["task"] == "structure"})},
        "coverage": {"single_within_support": int((single & public).sum()),
                     "structure_all_three_dirs_within_support": int((~single & layout).sum()),
                     "single_glint_accepted": int((single & glint).sum()),
                     "visible_single_glint_accepted": int((single & public & glint).sum()),
                     "samples_with_saturation": sum(row["saturation"] > 0 for row in rows),
                     "mean_saturated_channel_fraction": float(np.mean([row["saturation"] for row in rows]))},
        "results": {},
    }
    for measure, eligible in metrics.items():
        covered = layout if measure == "structure_correct" else public
        conditions = {"all": eligible, "supported": eligible & covered,
                      "unsupported": eligible & ~covered}
        if measure in ("direction_deg", "side_correct"):
            conditions["glint_accepted"] = eligible & glint
        reports["results"][measure] = {}
        for name, keep in conditions.items():
            if not keep.any():
                continue
            scores = {mode: float(np.mean(series[measure][keep])) for mode, series in values.items()
                      if measure in series}
            subset = [row for row, accepted in zip(rows, keep, strict=True) if accepted]
            control = {mode: paired_bootstrap((values["ray"][measure] - values[mode][measure])[keep],
                                              subset, 616)
                       for mode in ("prior", "raw", "shuffle", "snapshot", "photometry")}
            entry = {"trials": int(keep.sum()), "scores": scores, "traced_minus_control": control}
            if measure == "direction_deg":
                entry["medians"] = {mode: float(np.median(series[measure][keep]))
                                    for mode, series in values.items() if measure in series}
            reports["results"][measure][name] = entry
    write_json(output / "summary.json", reports)
    write_json(output / "held-out-trials.json", rows)
    draw_plot(reports, output / "benchmark.png")
    return reports


def draw_plot(report, output):
    names = ["prior", "snapshot", "photometry", "raw", "shuffle", "ray"]
    labels = ["Prior", "On frame", "Brightness", "Raw iris", "Shuffled rays", "Traced rays"]
    colors = ["#848995", "#8fa4bc", "#d89353", "#52849a", "#a7a2bb", "#155969"]
    metrics = (("direction_deg", "Mean direction error (°)", 1),
               ("strength_stops", "Mean strength error (stops)", 1),
               ("structure_correct", "Source-structure accuracy (%)", 100))
    fig, axes = plt.subplots(3, 2, figsize=(13.5, 10.2), layout="constrained")
    fig.suptitle("Lighting estimates from corneal pixels only", fontsize=24, fontweight="bold")
    for row, (field, label, scale) in enumerate(metrics):
        all_scores = report["results"][field]
        ymax = max(max(all_scores[col]["scores"][name] * scale for name in names)
                   for col in ("all", "supported"))
        for col, (subset, title) in enumerate((("all", "All held-out trials"),
                                                ("supported", "Lamp directions within eye support"))):
            ax = axes[row, col]
            record = all_scores[subset]
            vals = [record["scores"][name] * scale for name in names]
            bars = ax.bar(np.arange(len(names)), vals, color=colors, width=.72)
            ax.bar_label(bars, fmt="%.1f" if field != "strength_stops" else "%.2f", fontsize=12, padding=4)
            ax.set_xticks(np.arange(len(names)), labels if row == 2 else [], fontsize=11)
            ax.tick_params(axis="y", labelsize=11)
            ax.set_ylim(0, ymax * 1.27)
            ax.text(.98, .95, f'{record["trials"]:,} trials', transform=ax.transAxes,
                    ha="right", va="top", fontsize=11, color="#434c58")
            if col == 0:
                ax.set_ylabel(label, fontsize=13)
            if row == 0:
                ax.set_title(title, fontsize=16)
            ax.grid(axis="y", alpha=.2)
            ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(output, dpi=160, facecolor="white")
    plt.close(fig)


def run(root, output, device, epochs, batch):
    spec = {"code": file_hash(__file__), "data_protocol": file_hash(root / "protocol.json"),
            "folds": [file_hash(root / f"fold-{i + 1}/provenance.json") for i in range(FOLDS)],
            "epochs": epochs, "batch": batch, "seeds": list(SEEDS), "device": str(device)}
    protocol = output / "training.json"
    if protocol.exists() and read_json(protocol) != spec:
        raise ValueError("Training settings changed. Use a new output directory.")
    write_json(protocol, spec)
    test, results = [], []
    for index in range(1, FOLDS + 1):
        fold = output / f"fold-{index}"
        fold.mkdir(exist_ok=True)
        labels, scores = train_fold(root, index, fold, device, epochs, batch)
        test.append(labels)
        results.append(scores)
    reports = summarize(test, results, output)
    print(reports["trial_counts"], reports["coverage"], flush=True)
    for name, dimensions in reports["results"].items():
        print(name, dimensions["all"]["scores"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--epochs", default=20, type=int)
    parser.add_argument("--batch-size", default=128, type=int)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with workspace_lock(args.output):
        run(args.dataset, args.output, device, args.epochs, args.batch_size)


if __name__ == "__main__":
    main()
