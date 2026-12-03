"""Score fixed training budgets within the same architecture, data, and fold."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from time import sleep

import numpy as np
import torch

from reverse_cinematography.io import read_json, write_json
from scripts import corneal_source_sweep as sweep
from scripts.corneal_source_scale_compare import at_false_alarm_rate
from scripts.corneal_source_scale_train import Batches, LayoutEstimator, evaluate


def preserve(root, epoch):
    current = root / "latest.pt"
    location = root / "budget-checkpoints" / f"epoch-{epoch:02}.pt"
    location.parent.mkdir(exist_ok=True)
    # Checkpoints are published by atomic replacement so a hard link preserves the older inode.
    if not location.exists():
        with TemporaryDirectory(dir=location.parent) as temporary:
            stable = Path(temporary) / "snapshot.pt"
            stable.hardlink_to(current)
            actual = torch.load(stable, weights_only=True, map_location="cpu")["epoch"]
            if actual != epoch:
                raise ValueError(f"Latest complete epoch is {actual}, asked to preserve {epoch}")
            location.hardlink_to(stable)
    else:
        actual = torch.load(location, weights_only=True, map_location="cpu")["epoch"]
        if actual != epoch:
            raise ValueError("Invalid existing budget checkpoint")


def watch(root, folds):
    pending = {(fold, epoch) for fold in folds for epoch in (12, 24)}
    missed = set()
    while pending:
        for fold, epoch in sorted(pending):
            folder = root / "runs" / f"fold-{fold}" / "seed-0"
            if (folder / "budget-checkpoints" / f"epoch-{epoch:02}.pt").is_file():
                pending.remove((fold, epoch))
                continue
            history = folder / "history.json"
            if not history.is_file():
                continue
            current = read_json(history)[-1]["epoch"]
            if current == epoch:
                preserve(folder, epoch)
                print(f"Saved fold {fold}, epoch {epoch}", flush=True)
                pending.remove((fold, epoch))
            elif current > epoch:
                missed.add((fold, epoch))
                pending.remove((fold, epoch))
        if pending:
            sleep(8)
    if missed:
        raise ValueError(f"Training moved past these budgets before they could be saved: {sorted(missed)}")


def run(root, output, fold):
    run = root / "runs" / f"fold-{fold}" / "seed-0"
    spec = read_json(run / "test-report.json")["protocol"]
    folder = root / "trials" / f"fold-{fold}"
    directions = np.array(read_json(folder / "provenance.json")["inputs"]["directions"])
    distances, _ = sweep.angular_grid(directions)
    rows = read_json(folder / "rows.json")
    parts = sweep.folds_parts(rows)
    scopes = {k: [rows[i] for i in parts[k]] for k in ("test", "val")}
    modes = spec["modes"]
    models = {name: LayoutEstimator(name, directions).cuda() for name in modes}
    for model in models.values():
        if model.has_photo:
            model.photo_encoder.to(memory_format=torch.channels_last)
    batch = spec["batch"]
    features = Batches(folder, rows, modes, "cuda")
    targets = sweep.learning_targets(rows, directions, "cuda")
    sources = [*sorted((run / "budget-checkpoints").glob("*.pt")), run / "latest.pt"]
    budgets = {}
    for file in sources:
        weights = torch.load(file, weights_only=True, map_location="cpu")
        for mode in modes:
            models[mode].load_state_dict(weights["models"][mode])
        epoch = weights["epoch"]
        if file == sources[-1] and epoch != spec["epochs"]:
            raise ValueError("Final budget was not completed")
        if epoch in budgets:
            continue
        result, _ = evaluate(models, features, targets, parts["val"], rows, directions, distances, batch, "cuda")
        _, values = evaluate(models, features, targets, parts["test"], rows, directions, distances,
                             batch, "cuda", diagnostics=False)
        metrics = {}
        for name in modes:
            valid = sweep.score_trials(values[name], result[name]["cutoff"], scopes["test"])
            key = [v for v, r in zip(valid, scopes["test"], strict=True) if r["ratio"] is None]
            metrics[name] = {
                "direction_error_deg": float(np.mean([v["direction_error"] for v in key])),
                "width_error_deg": float(np.mean([v["width_error"] for v in key])),
                "descriptive_matched_false_alarms": at_false_alarm_rate(values[name], scopes["test"]),
            }
        budgets[epoch] = {"updates": weights["history"][-1]["updates_per_model"], "methods": metrics}
    write_json(output, {"fold": fold, "budgets": budgets})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--fold", type=int, default=1)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--preserve-epoch", type=int)
    action.add_argument("--watch-folds", type=int, nargs="+", choices=range(1, 6))
    args = parser.parse_args()
    if args.preserve_epoch is not None:
        preserve(args.root / "runs" / f"fold-{args.fold}" / "seed-0", args.preserve_epoch)
    elif args.watch_folds:
        watch(args.root, args.watch_folds)
    else:
        torch.set_num_threads(3)
        torch.set_float32_matmul_precision("high")
        run(args.root, args.output, args.fold)
