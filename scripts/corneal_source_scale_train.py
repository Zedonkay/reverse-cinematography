"""Train larger, independent source estimators with a directional optical decoder."""

import argparse
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import ResNet18_Weights, resnet18

from reverse_cinematography.io import file_hash, read_json, workspace_lock, write_json
from reverse_cinematography.model import checkpoint, lock
from scripts import cornea_tasks_data as eyes
from scripts import corneal_source_sweep as sweep

MODES = ("portrait", "portrait-raw", "portrait-rays", "rays")
STEREO_MODES = ("portrait-independent", "portrait-simple-stereo",
                "portrait-epipolar", "portrait-epipolar-matched")
STEREO_EYES_MODES = tuple("eyes" + mode.removeprefix("portrait") for mode in STEREO_MODES)
STEREO_INPUTS = {**dict(zip(STEREO_MODES, STEREO_MODES, strict=True)),
                 **dict(zip(STEREO_EYES_MODES, STEREO_MODES, strict=True))}
PRE_STEREO_TRAINER = "f3a82ec3d8f0e0ca10b93c97d0001625df4ce73565f29098ed9ff8ba151ba327"
WIDTH = 160
PHOTO_SIZE = 224
WARMUP_EPOCHS = 2


class PhotoEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        self.stem = nn.Sequential(*list(net.children())[:-2])
        self.projection = nn.Linear(512, WIDTH)
        self.register_buffer("mean", torch.tensor((.485, .456, .406))[None, :, None, None])
        self.register_buffer("std", torch.tensor((.229, .224, .225))[None, :, None, None])
        grid = torch.stack(torch.meshgrid(torch.linspace(-1., 1., 7), torch.linspace(-1., 1., 7),
                                         indexing="ij"), dim=-1)
        self.register_buffer("position", grid.reshape(49, 2))
        self.coordinates = nn.Linear(2, WIDTH)

    def forward(self, photo):
        image = ((photo - self.mean) / self.std).contiguous(memory_format=torch.channels_last)
        map_ = self.stem(image)
        return self.projection(map_.flatten(2).transpose(1, 2)) + self.coordinates(self.position)[None]


class EyeEncoder(nn.Module):
    def __init__(self, channels=6):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(channels, 64, 3, stride=2, padding=1), nn.GroupNorm(8, 64),
                                  nn.GELU(), nn.Conv2d(64, WIDTH, 4, stride=2, padding=1), nn.GroupNorm(8, WIDTH),
                                  nn.GELU())
        self.position = nn.Parameter(torch.randn(1, 64, WIDTH) * .025)

    def forward(self, values):
        return self.stem(values).flatten(2).transpose(1, 2) + self.position


class LayoutEstimator(nn.Module):
    def __init__(self, mode, directions):
        super().__init__()
        self.has_photo = mode.startswith("portrait")
        self.has_raw = mode in ("raw", "portrait-raw")
        self.has_rays = mode.endswith("rays")
        self.stereo = mode if mode in STEREO_INPUTS else None
        self.register_buffer("directions", torch.as_tensor(directions, dtype=torch.float32))
        self.direction_embed = nn.Sequential(nn.Linear(15, WIDTH), nn.GELU(), nn.Linear(WIDTH, WIDTH))
        self.camera_queries = nn.Parameter(torch.randn(len(directions), WIDTH) * .025)
        if self.has_photo:
            self.photo_encoder = PhotoEncoder()
        if self.has_raw:
            self.raw_eye = EyeEncoder()
        if self.has_rays:
            self.ray_encoder = nn.Sequential(nn.Linear(12, WIDTH), nn.LayerNorm(WIDTH), nn.GELU(),
                                             nn.Linear(WIDTH, WIDTH))
            self.ray_evidence = nn.Linear(12, 2, bias=False)
            nn.init.zeros_(self.ray_evidence.weight)
        self.photo_type = nn.Parameter(torch.zeros(1, 1, WIDTH))
        self.eye_type = nn.Parameter(torch.zeros(1, 1, WIDTH))
        layer = nn.TransformerDecoderLayer(WIDTH, 5, WIDTH * 3, dropout=.10, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.decoder = nn.TransformerDecoder(layer, 3, norm=nn.LayerNorm(WIDTH))
        self.source_scores = nn.Linear(WIDTH, 2)
        self.global_predictions = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, WIDTH),
                                                nn.GELU(), nn.Dropout(.1), nn.Linear(WIDTH, 2))
        if self.stereo:
            self.stereo_eye = EyeEncoder(12)

    def forward(self, batch):
        d = self.directions
        pos = torch.cat((d, torch.sin(math.pi*d), torch.cos(math.pi*d),
                         torch.sin(2*math.pi*d), torch.cos(2*math.pi*d)), dim=1)
        direction = self.direction_embed(pos)[None]
        query = self.camera_queries[None] + direction
        tokens = []
        if self.has_photo:
            tokens.append(self.photo_encoder(batch["portrait"]) + self.photo_type)
        if self.has_raw:
            tokens.append(self.raw_eye(batch["raw"]) + self.eye_type)
        if self.stereo:
            tokens.append(self.stereo_eye(batch[self.stereo]) + self.eye_type)
        if self.has_rays:
            physical = self.ray_encoder(batch["rays"])
            tokens.append(physical + direction + self.eye_type)
            query = query + physical
        memory = torch.cat(tokens, dim=1)
        query = query.expand(len(memory), -1, -1)
        decoded = self.decoder(query, memory)
        logits = self.source_scores(decoded)
        if self.has_rays:
            logits = logits + self.ray_evidence(batch["rays"])
        outputs = self.global_predictions(decoded.mean(dim=1)).float()
        return logits[:, :, 0].float(), logits[:, :, 1].float(), outputs[:, 0], outputs[:, 1].sigmoid() * 65 + 3


def train_loss(output, target, ids):
    key, fill, confidence, width = output
    present = target["presence"][ids]
    key_pdf, fill_pdf = target["key"][ids], target["fill"][ids]
    key_location = -(key.log_softmax(1) * key_pdf).sum(1)
    fill_location = -(fill.log_softmax(1) * fill_pdf).sum(1) * present
    heatmap = fill_pdf / fill_pdf.max(1, keepdim=True).values * present[:, None]
    fill_background = F.binary_cross_entropy_with_logits(fill, heatmap, reduction="none")
    fill_background = (fill_background * (1 + 8 * heatmap)).mean(1)
    fill_confidence = F.binary_cross_entropy_with_logits(confidence, present, reduction="none")
    # Give width measurements comparable weight to localization despite their smaller cohort.
    width_error = F.smooth_l1_loss(width / 10, target["width"][ids] / 10, reduction="none")
    return (key_location + fill_location + fill_background + fill_confidence
            + 2. * width_error * target["width_valid"][ids]).mean()


def load_basis(people, device):
    bases = []
    for person in people:
        values = np.load(sweep.PORTRAITS / f"{person}.npy", mmap_mode="r")
        width = math.isqrt(values.shape[-1])
        chunks = []
        for start in range(0, values.shape[1], 24):
            rgb = np.array(values[:, start:start + 24], dtype=np.float32)
            block = torch.from_numpy(rgb.reshape(-1, 1, width, width))
            pooled = F.avg_pool2d(block, width // PHOTO_SIZE)
            chunks.append(pooled.reshape(3, -1, PHOTO_SIZE**2).half())
        bases.append(torch.cat(chunks, dim=1))
    return torch.stack(bases).to(device)


def render_portraits(ids, people, brightness, bases, device):
    result = torch.empty((len(ids), 3, PHOTO_SIZE, PHOTO_SIZE), dtype=torch.float32, device=device)
    for person in np.unique(people[ids]):
        at = np.flatnonzero(people[ids] == person)
        light = brightness[ids[at]].permute(2, 0, 1)
        linear = (light @ bases[person]).permute(1, 0, 2).float().clamp_(0, 1)
        rgb = torch.where(linear <= .0031308, 12.92 * linear, 1.055 * linear.pow(1 / 2.4) - .055)
        result[at] = rgb.reshape(-1, 3, PHOTO_SIZE, PHOTO_SIZE)
    return result


class Batches:
    def __init__(self, folder, rows, modes, device, stereo_folder=None):
        self.device = device
        self.has_photo = any(mode.startswith("portrait") for mode in modes)
        people = sorted({r["person"] for r in rows})
        self.people = np.asarray([people.index(r["person"]) for r in rows])
        self.raw = self.rays = self.brightness = self.bases = None
        if self.has_photo:
            self.bases = load_basis(people, device)
            self.brightness = torch.from_numpy(np.load(folder / "illumination.npy")).to(device)
        if {"raw", "portrait-raw"}.intersection(modes):
            raw = np.load(folder / "raw.npy")
            raw[:, [0, 3]] *= np.float16(3)
            raw[:, [1, 4]] *= np.float16(30)
            self.raw = torch.from_numpy(raw).to(device)
        if any(mode.endswith("rays") for mode in modes):
            self.rays = torch.from_numpy(np.load(folder / "rays.npy")).to(device)
        self.stereo = {}
        for mode in modes:
            if mode in STEREO_INPUTS:
                data = np.load(stereo_folder / f"{STEREO_INPUTS[mode]}.npy", mmap_mode="r")
                if data.shape != (len(rows), 12, 32, 32):
                    raise ValueError(f"Stereo cache is incompatible with the split for {mode}")
                self.stereo[mode] = data

    def __call__(self, ids):
        features = {}
        if self.bases is not None:
            features["portrait"] = render_portraits(ids, self.people, self.brightness, self.bases, self.device)
        if self.raw is not None:
            features["raw"] = self.raw[ids].float()
        if self.rays is not None:
            features["rays"] = self.rays[ids].float()
        for mode, rasters in self.stereo.items():
            features[mode] = torch.from_numpy(rasters[ids]).to(self.device).float() / 255
        return features


def batch_order(indices, people, fold, epoch, seed, size):
    rng = eyes.rng("scale-training", fold, epoch, seed)
    ranked = np.concatenate([rng.permutation(indices[people[indices] == who])
                             for who in rng.permutation(np.unique(people[indices]))])
    # Mixing people over every epoch costs only one or two basis products per step.
    blocks = [ranked[start:start + size] for start in range(0, len(ranked), size)]
    return [blocks[j] for j in rng.permutation(len(blocks))]


@torch.inference_mode()
def evaluate(models, batches, target, indices, rows, directions, distances, size, device, diagnostics=True):
    outputs = {name: [] for name in models}
    losses = {name: 0. for name in models}
    for model in models.values():
        model.eval()
    for start in range(0, len(indices), size):
        ids = indices[start:start + size]
        inputs = batches(ids)
        for name, model in models.items():
            with torch.autocast(device, dtype=torch.bfloat16):
                out = model(inputs)
            if diagnostics:
                losses[name] += float(train_loss(out, target, ids)) * len(ids)
            outputs[name].append([v.cpu().numpy() for v in out])
    report, predictions = {}, {}
    scope = [rows[i] for i in indices]
    for name, chunks in outputs.items():
        key, fill, confidence, width = [np.concatenate(parts) for parts in zip(*chunks, strict=True)]
        pred = np.column_stack((sweep.local_centroids(key, directions, distances),
                                sweep.local_centroids(fill, directions, distances), confidence, width))
        predictions[name] = pred
        if not diagnostics:
            continue
        cutoff = sweep.rule_on_validation(pred, scope)
        scores = sweep.score_trials(pred, cutoff, scope)
        angular = sweep.split_summary([v for v, row in zip(scores, scope, strict=True) if row["ratio"] is None])
        positive = [v for v, row in zip(scores, scope, strict=True) if row["ratio"]]
        null = [v for v, row in zip(scores, scope, strict=True) if row["ratio"] == 0]
        report[name] = {"loss": losses[name]/len(indices), "single_direction_mae": angular["direction_error"],
                        "single_width_mae": angular["width_error"],
                        "weighted_fill_recall": float(np.mean([v["weighted_recall"] for v in positive])),
                        "joint_recovery": float(np.mean([v["matched"] == 2 for v in positive])),
                        "null_false_alarm": float(np.mean([v["second_reported"] for v in null])),
                        "cutoff": cutoff}
        row = report[name]
        row["selection_score"] = (row["single_direction_mae"] / 20 + row["single_width_mae"] / 12
                                  - row["weighted_fill_recall"] - 2 * row["joint_recovery"])
    return report, predictions


def run(root, fold, modes, epochs, size, seed, device, source=None, *, destination=None):
    folder = (source or root) / "trials" / f"fold-{fold}"
    provenance = read_json(folder / "provenance.json")
    directions = np.array(provenance["inputs"]["directions"])
    distances, _ = sweep.angular_grid(directions)
    rows = read_json(folder / "rows.json")
    parts = sweep.folds_parts(rows)
    targets = sweep.learning_targets(rows, directions, device)
    stereo_folder = None
    if any(mode in STEREO_INPUTS for mode in modes):
        stereo_folder = root / "stereo" / f"fold-{fold}"
        stereo_provenance = read_json(stereo_folder / "provenance.json")
        if stereo_provenance["inputs"]["source"] != provenance["signature"]:
            raise ValueError("Stereo raster cache and trial manifest have different provenance")
    batches = Batches(folder, rows, modes, device, stereo_folder)
    output = (destination or root / "runs") / f"fold-{fold}" / f"seed-{seed}"
    steps = math.ceil(len(parts["train"]) / size)
    # Existing suites lock the original training protocol across resumes.
    code = file_hash(__file__)
    locked = output / "protocol.json"
    if stereo_folder is None and locked.exists() and read_json(locked)["code"] == PRE_STEREO_TRAINER:
        code = PRE_STEREO_TRAINER
    spec = {"code": code, "staged": provenance["signature"], "epochs": epochs,
            "modes": list(modes), "batch": size, "seed": seed, "training_examples": len(parts["train"]),
            "validation_examples": len(parts["val"]), "expected_updates_per_model": epochs * steps,
            "params": {}, "image_size": PHOTO_SIZE, "portrait_initialization": "ImageNet ResNet-18",
            "model_selection": "Development direction/20 + width/12 - weighted recall - 2 × joint recall"}
    if stereo_folder is not None:
        spec["stereo_cache"] = stereo_provenance["signature"]
    models, optimizers, schedules = {}, {}, {}
    for mode in modes:
        torch.manual_seed(seed)
        m = LayoutEstimator(mode, directions).to(device)
        if m.has_photo:
            m.photo_encoder.to(memory_format=torch.channels_last)
        models[mode] = m
        spec["params"][mode] = sum(p.numel() for p in m.parameters())
        groups = [{"params": [p for name, p in m.named_parameters() if not name.startswith("photo_encoder.stem")],
                   "lr": .0006}]
        if m.has_photo:
            groups.append({"params": m.photo_encoder.stem.parameters(), "lr": .00016})
        opt = torch.optim.AdamW(groups, weight_decay=.012, fused=device == "cuda")
        optimizers[mode] = opt
        warmup = min(WARMUP_EPOCHS * steps, epochs * steps // 4)
        total = epochs * steps
        def rate(update):
            if update < warmup:
                return .10 + .9 * (update + 1) / warmup
            progress = (update - warmup) / max(total - warmup, 1)
            return .05 + .95 * (1 + math.cos(math.pi * progress)) / 2
        schedules[mode] = torch.optim.lr_scheduler.LambdaLR(opt, rate)
    lock(output / "protocol.json", spec)
    previous = output / "latest.pt"
    history, best, initial = [], {name: float("inf") for name in models}, 0
    if previous.is_file():
        state = torch.load(previous, map_location="cpu", weights_only=True)
        history, best, initial = state["history"], state["best"], state["epoch"]
        for name in modes:
            models[name].load_state_dict(state["models"][name])
            optimizers[name].load_state_dict(state["optimizers"][name])
            schedules[name].load_state_dict(state["schedulers"][name])
    print(f"Training fold {fold}, {len(parts['train']):,} images per epoch, {epochs * steps:,} "
          f"updates per model, parameters {spec['params']}", flush=True)
    for epoch in range(initial, epochs):
        started = time.monotonic()
        torch.manual_seed(seed + 1000 * epoch)
        for model in models.values():
            model.train()
        blocks = batch_order(parts["train"], batches.people, fold, epoch, seed, size)
        aggregate = {name: 0. for name in modes}
        for j, ids in enumerate(blocks, 1):
            features = batches(ids)
            for name, model in models.items():
                opt = optimizers[name]
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device, dtype=torch.bfloat16):
                    output_model = model(features)
                loss = train_loss(output_model, targets, ids)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 2.)
                opt.step()
                schedules[name].step()
                aggregate[name] = aggregate[name] + loss.detach()
            if j % 100 == 0 or j == len(blocks):
                mean = {k: round(float(v) / j, 4) for k, v in aggregate.items()}
                print(f"epoch {epoch+1}/{epochs} step {j}/{steps} "
                      f"({time.monotonic()-started:.0f}s) train {mean}", flush=True)
        metrics, estimates = evaluate(models, batches, targets, parts["val"], rows, directions, distances, size, device)
        for name, report in metrics.items():
            if report["selection_score"] < best[name]:
                best[name] = report["selection_score"]
                checkpoint(output / f"best-{name}.pt", {"state": models[name].state_dict(),
                                                        "epoch": epoch + 1, "validation": report})
                np.save(output / f"validation-{name}.npy", estimates[name])
        record = {"epoch": epoch + 1, "updates_per_model": (epoch + 1) * steps,
                  "seconds": time.monotonic() - started, "validation": metrics}
        history.append(record)
        checkpoint(previous, {"epoch": epoch + 1, "history": history, "best": best,
                              "models": {name: model.state_dict() for name, model in models.items()},
                              "optimizers": {name: x.state_dict() for name, x in optimizers.items()},
                              "schedulers": {name: x.state_dict() for name, x in schedules.items()}})
        write_json(output / "history.json", history)
        print(record, flush=True)
    for name, model in models.items():
        state = torch.load(output / f"best-{name}.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(state["state"])
    _, estimates = evaluate(models, batches, targets, parts["test"], rows, directions, distances,
                            size, device, diagnostics=False)
    validation = [rows[i] for i in parts["val"]]
    test = [rows[i] for i in parts["test"]]
    result = {}
    for name, values in estimates.items():
        cutoff = sweep.rule_on_validation(np.load(output / f"validation-{name}.npy"), validation)
        scored = sweep.score_trials(values, cutoff, test)
        np.save(output / f"test-{name}.npy", values)
        groups = {"key_only": [v for v, row in zip(scored, test, strict=True) if row["ratio"] is None]}
        for ratio in sweep.RATIOS:
            groups[str(ratio)] = [v for v, row in zip(scored, test, strict=True) if row["ratio"] == ratio]
        result[name] = {group: {**sweep.split_summary(samples),
                                "both_sources": float(np.mean([row["matched"] == 2 for row in samples]))}
                        for group, samples in groups.items()}
    write_json(output / "test-report.json", {"protocol": spec, "methods": result})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--fold", type=int, choices=range(1, 6), default=1)
    parser.add_argument("--modes", nargs="+", choices=MODES + ("raw",) + STEREO_MODES + STEREO_EYES_MODES,
                        default=MODES)
    parser.add_argument("--source", type=Path, help="Use the staged trial split from this study")
    parser.add_argument("--output", type=Path, help="Write separate run directories while reusing the staged trial inputs.")
    parser.add_argument("--epochs", type=int, default=36)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch < 2 or len(set(args.modes)) != len(args.modes):
        parser.error("Use a positive budget and unique input configurations")
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = False
    with workspace_lock(args.output or args.root):
        run(args.root, args.fold, args.modes, args.epochs, args.batch, args.seed, "cuda", args.source,
            destination=args.output)


if __name__ == "__main__":
    main()
