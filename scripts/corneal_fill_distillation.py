"""Train a cornea-only fill detector with paired optical supervision."""

import argparse
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from reverse_cinematography.io import file_hash, read_json, workspace_lock, write_json
from reverse_cinematography.model import checkpoint, lock
from scripts import cornea_tasks_data as eyes
from scripts import corneal_source_sweep as sweep
from scripts.corneal_source_scale_train import train_loss

MODES = ("direct", "paired-optics")
CHANNELS = 128


class AngularLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.transform = nn.Sequential(nn.LayerNorm(CHANNELS * 3), nn.Linear(CHANNELS * 3, CHANNELS * 2),
                                       nn.GELU(), nn.Linear(CHANNELS * 2, CHANNELS), nn.Dropout(.10))

    def forward(self, features, near, far):
        return features + self.transform(torch.cat((features, near @ features, far @ features), -1))


class FillNet(nn.Module):
    def __init__(self, directions, distances):
        super().__init__()
        self.register_buffer("directions", torch.as_tensor(directions, dtype=torch.float32))
        for name, radius in (("near", 9), ("far", 25)):
            matrix = np.exp(-.5 * (distances / radius)**2)
            self.register_buffer(name, torch.as_tensor(matrix / matrix.sum(1, keepdims=True), dtype=torch.float32))
        self.encode = nn.Sequential(nn.Linear(15, CHANNELS), nn.LayerNorm(CHANNELS), nn.GELU())
        self.layers = nn.ModuleList(AngularLayer() for _ in range(4))
        self.head = nn.Sequential(nn.LayerNorm(CHANNELS), nn.Linear(CHANNELS, 3))
        self.global_head = nn.Sequential(nn.LayerNorm(CHANNELS * 2), nn.Linear(CHANNELS * 2, 128),
                                         nn.GELU(), nn.Linear(128, 2))

    def forward(self, rays):
        direction = self.directions[None].expand(len(rays), -1, -1)
        x = self.encode(torch.cat((rays, direction), -1))
        for layer in self.layers:
            x = layer(x, self.near, self.far)
        key, fill, response = self.head(x).float().unbind(-1)
        pooled = torch.cat((x.mean(1), x.amax(1)), 1)
        presence, width = self.global_head(pooled).float().unbind(-1)
        return (key, fill, presence, width.sigmoid() * 65 + 3), response


def read_teacher(rows, rays, targets, ids):
    nulls = {(row["render_draw"], row["environment"]): i for i, row in enumerate(rows)
             if row["split"] == "train" and row["ratio"] == 0}
    match_ids = [nulls[rows[i]["render_draw"], rows[i]["environment"]] if rows[i]["ratio"] else i
                 for i in ids]
    positive = targets["presence"][ids]
    near = targets["fill"][ids]
    near /= near.amax(1, keepdims=True)
    # Match a photograph to its no-fill counterpart only during training.
    glint_change = (rays[ids][:, :, [1, 3, 7, 9]] - rays[match_ids][:, :, [1, 3, 7, 9]]).float()
    delta = glint_change.clamp_min(0).mean(-1)
    matched = delta * near
    quality = matched.amax(1) / (delta.amax(1) + .02)
    teacher_rows = matched / matched.sum(1, keepdim=True).clamp_min(1e-8)
    teacher = torch.zeros_like(targets["fill"])
    weight = torch.zeros_like(targets["presence"])
    teacher[ids] = teacher_rows
    weight[ids] = quality.clamp(0, 1) * positive
    return teacher, weight


@torch.inference_mode()
def evaluate(model, rays, ids, directions, distances, batch):
    model.eval()
    pieces = []
    for current in np.array_split(ids, math.ceil(len(ids) / batch)):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred, _ = model(rays[current].float())
        pieces.append([v.cpu().numpy() for v in pred])
    key, fill, presence, width = [np.concatenate(v) for v in zip(*pieces, strict=True)]
    return np.column_stack((sweep.local_centroids(key, directions, distances),
                            sweep.local_centroids(fill, directions, distances), presence, width))


def summarize(prediction, cut, rows):
    scores = sweep.score_trials(prediction, cut, rows)
    primary = [v for v, row in zip(scores, rows, strict=True) if row["ratio"] is None]
    multi = [v for v, row in zip(scores, rows, strict=True) if row["ratio"]]
    null = [v for v, row in zip(scores, rows, strict=True) if row["ratio"] == 0]
    report = {"key_direction": float(np.mean([v["direction_error"] for v in primary])),
              "key_width": float(np.mean([v["width_error"] for v in primary])),
              "weighted_recall": float(np.mean([v["weighted_recall"] for v in multi])),
              "joint_recall": float(np.mean([v["matched"] == 2 for v in multi])),
              "false_alarm": float(np.mean([v["second_reported"] for v in null]))}
    report["selection"] = (report["key_direction"] / 20 + report["key_width"] / 12
                           - report["weighted_recall"] - 2 * report["joint_recall"])
    return report


def run(root, fold, epochs, batch):
    folder = root / "trials" / f"fold-{fold}"
    provenance = read_json(folder / "provenance.json")
    rows = read_json(folder / "rows.json")
    parts = sweep.folds_parts(rows)
    directions = np.array(provenance["inputs"]["directions"])
    distances, _ = sweep.angular_grid(directions)
    rays = torch.from_numpy(np.load(folder / "rays.npy")).cuda()
    targets = sweep.learning_targets(rows, directions, "cuda")
    teacher, confidence = read_teacher(rows, rays, targets, parts["train"])
    validation = [rows[i] for i in parts["val"]]
    output = root / "fill-distillation" / f"fold-{fold}"
    steps = math.ceil(len(parts["train"]) / batch)
    spec = {"code": file_hash(__file__), "stage": provenance["signature"], "epochs": epochs, "batch": batch,
            "updates": steps * epochs, "optical_supervision_coefficient": .8, "modes": list(MODES)}
    lock(output / "protocol.json", spec)
    models, optimizers, schedules = {}, {}, {}
    for name in MODES:
        torch.manual_seed(0)
        models[name] = FillNet(directions, distances).cuda()
        optimizers[name] = torch.optim.AdamW(models[name].parameters(), lr=.00033, fused=True, weight_decay=.015)
        schedules[name] = torch.optim.lr_scheduler.CosineAnnealingLR(optimizers[name], epochs * steps, eta_min=.00002)
    state_file = output / "latest.pt"
    best = {name: float("inf") for name in MODES}
    first, history = 0, []
    if state_file.is_file():
        state = torch.load(state_file, weights_only=True, map_location="cpu")
        first, history, best = state["epoch"], state["history"], state["best"]
        for name in MODES:
            models[name].load_state_dict(state["models"][name])
            optimizers[name].load_state_dict(state["optimizers"][name])
            schedules[name].load_state_dict(state["schedules"][name])
    print(f"{len(parts['train']):,} training renders, {epochs} epochs, {epochs * steps:,} updates per model",
          flush=True)
    for epoch in range(first, epochs):
        start = time.monotonic()
        torch.manual_seed(epoch)
        xs = eyes.rng("paired-distillation", fold, epoch).permutation(parts["train"])
        for model in models.values():
            model.train()
        for cursor in range(0, len(xs), batch):
            ids = xs[cursor:cursor + batch]
            features = rays[ids].float()
            for name in MODES:
                opt = optimizers[name]
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    pred, response = models[name](features)
                loss = train_loss(pred, targets, ids)
                if name == "paired-optics":
                    spatial = -(response.log_softmax(1) * teacher[ids]).sum(1)
                    loss = loss + .8 * (spatial * confidence[ids]).mean()
                loss.backward()
                nn.utils.clip_grad_norm_(models[name].parameters(), 1.5)
                opt.step()
                schedules[name].step()
        results = {}
        for name, model in models.items():
            values = evaluate(model, rays, parts["val"], directions, distances, batch)
            cutoff = sweep.rule_on_validation(values, validation)
            results[name] = summarize(values, cutoff, validation)
            if results[name]["selection"] < best[name]:
                best[name] = results[name]["selection"]
                checkpoint(output / f"best-{name}.pt", {"state": model.state_dict(), "cutoff": cutoff, "epoch": epoch+1})
        elapsed = time.monotonic() - start
        row = {"epoch": epoch + 1, "steps": (epoch + 1) * steps, "seconds": elapsed, "metrics": results}
        history.append(row)
        checkpoint(state_file, {"epoch": epoch + 1, "history": history, "best": best,
                                "models": {n: m.state_dict() for n, m in models.items()},
                                "optimizers": {n: m.state_dict() for n, m in optimizers.items()},
                                "schedules": {n: m.state_dict() for n, m in schedules.items()}})
        write_json(output / "history.json", history)
        print(row, flush=True)
    tests = [rows[i] for i in parts["test"]]
    results = {}
    for name, model in models.items():
        saved = torch.load(output / f"best-{name}.pt", weights_only=True, map_location="cpu")
        model.load_state_dict(saved["state"])
        values = evaluate(model, rays, parts["test"], directions, distances, batch)
        np.save(output / f"test-{name}.npy", values)
        results[name] = summarize(values, saved["cutoff"], tests)
    write_json(output / "test-report.json", {"protocol": spec, "methods": results})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--fold", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch", type=int, default=128)
    args = parser.parse_args()
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("high")
    with workspace_lock(args.root / "fill-distillation"):
        run(args.root, args.fold, args.epochs, args.batch)
