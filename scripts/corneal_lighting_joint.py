"""Train full-batch lighting estimators with the recovered RGB views and correspondence."""

import argparse
import math
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from reverse_cinematography.io import file_hash, read_json, workspace_lock, write_json
from reverse_cinematography.model import checkpoint, lock
from scripts import corneal_source_scale_train as core
from scripts import corneal_source_sweep as sweep
from scripts.paper_scale_lightmatch_data import sh_basis

MODES = ("portrait", "images", "portrait-all")
BATCH = 256
EPOCHS = 48
MAP_SCALE = 40.


class Lighting(nn.Module):
    def __init__(self, mode, directions):
        super().__init__()
        self.has_photo = mode != "images"
        self.has_rgb = mode != "portrait"
        if self.has_photo:
            self.photo = core.PhotoEncoder()
        if self.has_rgb:
            self.images = core.EyeEncoder(28)
        self.register_buffer("directions", torch.as_tensor(directions, dtype=torch.float32))
        self.query = nn.Parameter(torch.randn(len(directions), core.WIDTH) * .025)
        self.direction = nn.Sequential(nn.Linear(15, core.WIDTH), nn.GELU(), nn.Linear(core.WIDTH, core.WIDTH))
        layer = nn.TransformerDecoderLayer(core.WIDTH, 5, core.WIDTH * 3, dropout=.10, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.decoder = nn.TransformerDecoder(layer, 3, norm=nn.LayerNorm(core.WIDTH))
        self.light = nn.Linear(core.WIDTH, 3)
        self.sources = nn.Linear(core.WIDTH, 2)
        self.summary = nn.Sequential(nn.LayerNorm(core.WIDTH), nn.Linear(core.WIDTH, core.WIDTH),
                                     nn.GELU(), nn.Dropout(.1), nn.Linear(core.WIDTH, 2))
        self.view_type = nn.Parameter(torch.zeros(2, 1, core.WIDTH))

    def forward(self, features):
        d = self.directions
        position = torch.cat([d, torch.sin(math.pi * d), torch.cos(math.pi * d),
                              torch.sin(2 * math.pi * d), torch.cos(2 * math.pi * d)], dim=1)
        q = self.query + self.direction(position)
        tokens = []
        if self.has_photo:
            tokens.append(self.photo(features["portrait"]) + self.view_type[0])
        if self.has_rgb:
            independent, simple, epi, matched = [features[mode] for mode in core.STEREO_MODES]
            images = torch.cat([independent[:, :8], simple[:, :8], epi[:, :8], matched[:, 8:]], dim=1)
            tokens.append(self.images(images) + self.view_type[1])
        source = self.decoder(q[None].expand(len(tokens[0]), -1, -1), torch.cat(tokens, dim=1))
        directional = self.sources(source).float()
        global_ = self.summary(source.mean(1)).float()
        map_ = F.softplus(self.light(source).float())
        return (directional[:, :, 0], directional[:, :, 1], global_[:, 0], global_[:, 1].sigmoid() * 65 + 3), map_


def objective(prediction, targets, lighting, ids):
    layout, map_ = prediction
    regression = F.smooth_l1_loss(map_, (lighting[ids].float() * MAP_SCALE).log1p(), beta=.15)
    return core.train_loss(layout, targets, ids) + 3 * regression


@torch.inference_mode()
def infer(models, batches, ids, targets, rows, directions, distances, basis, micro, device):
    predictions = {k: [] for k in models}
    measurements = {k: [] for k in models}
    for model in models.values():
        model.eval()
    for start in range(0, len(ids), micro):
        indices = ids[start:start + micro]
        features = batches(indices)
        truth = batches.brightness[indices].float()
        wanted_sh = torch.einsum("nlc,lk->nkc", truth, basis)
        for name, model in models.items():
            with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
                layout, result = model(features)
            predictions[name].append([v.cpu().numpy() for v in layout])
            radiance = result.clamp_max(8).expm1() / MAP_SCALE
            actual_sh = torch.einsum("nlc,lk->nkc", radiance, basis)
            relative = (radiance - truth).abs().sum((1, 2)) / truth.sum((1, 2)).clamp_min(1e-4)
            sh_error = (actual_sh - wanted_sh).square().mean((1, 2)).sqrt()
            sh_error /= wanted_sh[:, 0].abs().mean(1).clamp_min(1e-4)
            loss = core.train_loss(layout, targets, indices)
            measurements[name].append(np.column_stack([relative.cpu().numpy(), sh_error.cpu().numpy(),
                                                        np.full(len(indices), float(loss))]))
    result = {}
    for name, chunks in predictions.items():
        key, fill, confidence, width = [np.concatenate(parts) for parts in zip(*chunks, strict=True)]
        coords = np.column_stack([sweep.local_centroids(key, directions, distances),
                                  sweep.local_centroids(fill, directions, distances), confidence, width])
        result[name] = (coords, np.concatenate(measurements[name]))
    return result


def metrics(values, rows, cutoff):
    predictions, observed = values
    scored = sweep.score_trials(predictions, cutoff, rows)
    positive = [s["matched"] == 2 for s, r in zip(scored, rows, strict=True) if r["ratio"]]
    null = [s["second_reported"] for s, r in zip(scored, rows, strict=True) if r["ratio"] == 0]
    return {"radiance_relative_l1": float(observed[:, 0].mean()), "sh_normalized_rmse": float(observed[:, 1].mean()),
            "localization_loss": float(observed[:, 2].mean()), "joint_recovery": float(np.mean(positive)),
            "test_or_dev_false_alarm": float(np.mean(null)), "confidence_cutoff": cutoff}


def train(source, stereo_root, output, fold, seed, micro, epochs, device):
    start = source / "trials" / f"fold-{fold}"
    features_root = stereo_root / "stereo" / f"fold-{fold}"
    source_spec = read_json(start / "provenance.json")
    image_spec = read_json(features_root / "provenance.json")
    if image_spec["inputs"]["source"] != source_spec["signature"]:
        raise ValueError("The stereo channels were staged with a different trial manifest")
    rows = read_json(start / "rows.json")
    parts = sweep.folds_parts(rows)
    directions = np.asarray(source_spec["inputs"]["directions"])
    distances, _ = sweep.angular_grid(directions)
    basis = torch.from_numpy(sh_basis(directions)).to(device)
    target = sweep.learning_targets(rows, directions, device)
    batches = core.Batches(start, rows, ("portrait", *core.STEREO_MODES), device, features_root)
    output = output / "runs" / f"fold-{fold}" / f"seed-{seed}"
    updates = len(parts["train"]) // BATCH
    spec = {"code": file_hash(__file__), "lighting_runner": file_hash(core.__file__), "effective_batch": BATCH,
            "microbatch": micro, "epochs": epochs, "training_population": len(parts["train"]),
            "updates_per_epoch": updates, "updates_per_model": epochs * updates, "seed": seed,
            "trials": source_spec["signature"], "stereo": image_spec["signature"], "modes": MODES,
            "targets": ["RGB radiance on rig lamp directions", "key and fill directions", "key width"],
            "selection": "Development RGB map relative L1 plus 0.25 times localization loss"}
    lock(output / "protocol.json", spec)
    models, optimizers, schedulers = {}, {}, {}
    for mode in MODES:
        torch.manual_seed(seed)
        model = Lighting(mode, directions).to(device)
        if model.has_photo:
            model.photo.to(memory_format=torch.channels_last)
        models[mode] = model
        body = [p for name, p in model.named_parameters() if not name.startswith("photo.stem")]
        groups = [{"params": body, "lr": .0006}]
        if model.has_photo:
            groups.append({"params": model.photo.stem.parameters(), "lr": .00016})
        optimizers[mode] = torch.optim.AdamW(groups, weight_decay=.012, fused=device == "cuda")
        schedulers[mode] = torch.optim.lr_scheduler.CosineAnnealingLR(optimizers[mode], updates * epochs,
                                                                    eta_min=.00001)
    history, best = [], dict.fromkeys(MODES, float("inf"))
    resume = output / "latest.pt"
    if resume.exists():
        state = torch.load(resume, map_location="cpu", weights_only=True)
        history, best = state["history"], state["best"]
        for mode, model in models.items():
            model.load_state_dict(state["models"][mode])
            optimizers[mode].load_state_dict(state["optimizers"][mode])
            schedulers[mode].load_state_dict(state["schedulers"][mode])
    print(f"Fold {fold}: {BATCH} effective / {micro} micro, {updates * epochs:,} updates per model", flush=True)
    for epoch in range(len(history), epochs):
        started = monotonic()
        blocks = core.batch_order(parts["train"], batches.people, fold, epoch, seed, BATCH)
        blocks = [ids for ids in blocks if len(ids) == BATCH]
        for model in models.values():
            model.train()
        for step, ids in enumerate(blocks, 1):
            for opt in optimizers.values():
                opt.zero_grad(set_to_none=True)
            for start_ in range(0, len(ids), micro):
                samples = ids[start_:start_ + micro]
                tensors = batches(samples)
                for mode, model in models.items():
                    with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
                        prediction = model(tensors)
                    (objective(prediction, target, batches.brightness, samples) * (len(samples) / BATCH)).backward()
            for mode, opt in optimizers.items():
                nn.utils.clip_grad_norm_(models[mode].parameters(), 2.)
                opt.step()
                schedulers[mode].step()
            if step % 16 == 0:
                print(f"epoch {epoch + 1}/{epochs}, update {step}/{updates}, {monotonic()-started:.1f}s", flush=True)
        dev = infer(models, batches, parts["val"], target, rows, directions, distances, basis, micro, device)
        val_rows = [rows[i] for i in parts["val"]]
        scores = {}
        for mode, values in dev.items():
            cutoff = sweep.rule_on_validation(values[0], val_rows)
            score = metrics(values, val_rows, cutoff)
            scores[mode] = score
            selected = score["radiance_relative_l1"] + .25 * score["localization_loss"]
            if selected < best[mode]:
                best[mode] = selected
                checkpoint(output / f"best-{mode}.pt", {"model": models[mode].state_dict(), "cutoff": cutoff,
                                                          "epoch": epoch + 1})
        history.append({"epoch": epoch + 1, "updates_per_model": (epoch + 1) * updates, "validation": scores})
        checkpoint(resume, {"history": history, "best": best, "models": {k: v.state_dict() for k, v in models.items()},
                            "optimizers": {k: v.state_dict() for k, v in optimizers.items()},
                            "schedulers": {k: v.state_dict() for k, v in schedulers.items()}})
        write_json(output / "history.json", history)
        print(history[-1], flush=True)
    thresholds = {}
    for mode, model in models.items():
        state = torch.load(output / f"best-{mode}.pt", weights_only=True, map_location="cpu")
        model.load_state_dict(state["model"])
        thresholds[mode] = float(state["cutoff"])
    estimates = infer(models, batches, parts["test"], target, rows, directions, distances, basis, micro, device)
    scope = [rows[i] for i in parts["test"]]
    result = {mode: metrics(values, scope, thresholds[mode]) for mode, values in estimates.items()}
    for mode, (layout, lighting) in estimates.items():
        np.savez_compressed(output / f"test-{mode}.npz", layout=layout, lighting_errors=lighting)
    write_json(output / "test-report.json", {"protocol": spec, "test": result})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("stereo", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--micro", type=int, default=64)
    args = parser.parse_args()
    if not 1 <= args.micro <= BATCH or args.epochs < 1:
        parser.error("Expected positive epochs and microbatch size within the effective batch")
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    with workspace_lock(args.output):
        train(args.source, args.stereo, args.output, args.fold, args.seed, args.micro, args.epochs, "cuda")


if __name__ == "__main__":
    main()
