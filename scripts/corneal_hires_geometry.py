"""Train an all-transformer corneal geometry model with linear dense prediction."""

import argparse
from pathlib import Path
from time import monotonic

import numpy as np
import timm
import torch
from torch import nn
from torch.nn import functional as F

from reverse_cinematography.io import file_hash, read_json, workspace_lock, write_json
from reverse_cinematography.model import checkpoint, lock
from scripts import corneal_geometry_data as scenes
from scripts import corneal_geometry_train as geometry
from scripts.corneal_hires_geometry_data import ROOT, SIZE

MODES = {"left": (0,), "independent": (0, 1), "simple": (0, 1),
         "epipolar": (2, 3), "full": (0, 1, 2, 3)}
PATCH = 16
WIDTH = 192
BATCH = 256
DEVICE = "cuda"


class GeometryViT(nn.Module):
    def __init__(self, arm):
        super().__init__()
        self.views = MODES[arm]
        self.encoder = timm.create_model("deit_tiny_patch16_224", pretrained=False, num_classes=0,
                                         img_size=SIZE, in_chans=4, drop_path_rate=.1)
        self.encoder.set_grad_checkpointing(True)
        self.arm = arm
        self.view_positions = nn.Parameter(torch.randn(5, 1, WIDTH) * .02)
        count = (SIZE // PATCH) ** 2
        self.query = nn.Parameter(torch.randn(1, count, WIDTH) * .02)
        self.cost = nn.Linear(2 * geometry.DEPTHS * PATCH**2, WIDTH, bias=False)
        layer = nn.TransformerDecoderLayer(WIDTH, 3, WIDTH * 4, dropout=.1, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.decoder = nn.TransformerDecoder(layer, 2, norm=nn.LayerNorm(WIDTH))
        self.head = nn.Linear(WIDTH, PATCH**2 * 6)
        x, y = scenes.pixel_grid(SIZE)
        self.register_buffer("ray_length", torch.from_numpy(np.sqrt(1 + x**2 + y**2)))

    def forward(self, rgb, costs):
        tokens = []
        for view in self.views:
            image = rgb[:, view * 4:view * 4 + 4].mul(2).sub(1)
            data = self.encoder.forward_features(image)[:, self.encoder.num_prefix_tokens:]
            tokens.append(data + self.view_positions[view])
        if costs is not None:
            patches = F.unfold(costs, PATCH, stride=PATCH).transpose(1, 2)
            tokens.append(self.cost(patches) + self.view_positions[4])
        x = self.decoder(self.query.expand(len(rgb), -1, -1), torch.cat(tokens, 1))
        grid = SIZE // PATCH
        x = self.head(x).reshape(-1, grid, grid, PATCH, PATCH, 6)
        x = x.permute(0, 5, 1, 3, 2, 4).reshape(-1, 6, SIZE, SIZE).float()
        return x[:, 0].clamp(-2.3, 2.5), x[:, 1:4].sigmoid(), x[:, 4], 1 + x[:, 5].clamp(-4, 3).exp()


def costs(rgb, centers, origins, arm):
    if arm in ("simple", "full"):
        first = geometry.sweep(rgb, centers)[0]
        second = geometry.sweep(rgb, centers, origins)[0] if arm == "full" else torch.zeros_like(first)
        return torch.cat([first, second], 1)
    return None


def objective(predicted, depth_mm, rgb, surfaces, ray_length):
    log_depth, color, foreground, confidence = predicted
    depth = depth_mm / 1000
    distance = ray_length * (log_depth.exp() - depth).abs()
    # Metric residual in the midpoint camera frame, with DUSt3R-style confidence weighting.
    point_loss = (confidence * distance - .15 * confidence.log()).mean()
    return (point_loss + F.smooth_l1_loss(log_depth, depth.log(), beta=.15)
            + F.l1_loss(color, rgb) + .2 * F.binary_cross_entropy_with_logits(foreground, (surfaces > 0).float()))


@torch.inference_mode()
def score(model, data, phase, arm, micro):
    count = len(data.splits[phase]["rig"])
    values, rigs = {}, []
    model.eval()
    for start in range(0, count, micro):
        ids = np.arange(start, min(start + micro, count))
        rgb, depth, color, surface, rig, centers, origins = data(phase, ids)
        evidence = costs(rgb, centers, origins, arm)
        with torch.autocast(DEVICE, dtype=torch.bfloat16):
            log, novel, foreground, _ = model(rgb, evidence)
        recorded = geometry.measurements(1000 * log.exp(), novel, depth, color, foreground, surface > 0,
                                        torch.ones_like(depth, dtype=torch.bool))
        rigs.extend(rig.cpu().tolist())
        for key, value in recorded.items():
            values.setdefault(key, []).append(value.cpu().numpy())
    rigs = np.asarray(rigs)
    measure = {k: np.concatenate(v) for k, v in values.items()}
    stats = geometry.aggregate(measure, rigs)
    if phase == "test":
        stats["by_rig"] = {str(i): geometry.aggregate({k: v[rigs == i] for k, v in measure.items()}, rigs[rigs == i])
                           for i in np.unique(rigs)}
    return stats


def train(root, arm, micro, epochs):
    directory = root / "runs" / arm
    if (directory / "test-report.json").exists():
        return
    dataset = geometry.Batches(root / "dataset", DEVICE)
    count = len(dataset.splits["train"]["rig"])
    if count % BATCH != 0:
        raise ValueError("Use a training roster divisible by the effective batch")
    spec = {"code": file_hash(__file__), "data": read_json(root / "dataset" / "provenance.json")["signature"],
            "geometry": arm, "epochs": epochs, "batch": BATCH, "microbatch": micro,
            "updates": count // BATCH * epochs, "input_grid": SIZE,
            "architecture": "Random-init DeiT-Ti/16 ViT; two transformer decoder blocks; linear dense patch head",
            "training": "AdamW, wd .05, five-epoch warmup, cosine schedule; metric point loss plus depth/RGB/foreground"}
    lock(directory / "protocol.json", spec)
    torch.manual_seed(750)
    model = GeometryViT(arm).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.00025, weight_decay=.05, fused=True)
    checkpoint_path = directory / "latest.pt"
    history, best = [], float("inf")
    if checkpoint_path.exists():
        state = torch.load(checkpoint_path, weights_only=True, map_location="cpu")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        history, best = state["history"], state["best"]
    for epoch in range(len(history), epochs):
        start = monotonic()
        rng = np.random.default_rng([8521, epoch])
        ordered = rng.permutation(count)
        factor = (epoch + 1)/5 if epoch < 5 else .01 + .99*(1 + np.cos(np.pi*(epoch-5)/max(epochs-5, 1)))/2
        optimizer.param_groups[0]["lr"] = .00025 * factor
        model.train()
        for offset in range(0, count, BATCH):
            ids = ordered[offset:offset+BATCH]
            optimizer.zero_grad(set_to_none=True)
            for i in range(0, BATCH, micro):
                samples = ids[i:i+micro]
                rgb, depth, color, surface, _, centers, origins = dataset("train", samples)
                evidence = costs(rgb, centers, origins, arm)
                with torch.autocast(DEVICE, dtype=torch.bfloat16):
                    outputs = model(rgb, evidence)
                loss = objective(outputs, depth, color, surface, model.ray_length)
                (loss * (len(samples)/BATCH)).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.)
            optimizer.step()
            step = (offset // BATCH + 1)
            if step % 4 == 0:
                print(f"{arm} epoch {epoch+1}/{epochs} update {step}/{count//BATCH}", flush=True)
        valid = score(model, dataset, "val", arm, micro)
        summary = valid["abs_rel"] + .013*(35-valid["rgb_psnr_db"])
        if summary < best:
            best = summary
            checkpoint(directory / "best.pt", {"model": model.state_dict(), "epoch": epoch + 1})
        history.append({"epoch": epoch + 1, "valid": valid, "seconds": monotonic() - start})
        checkpoint(checkpoint_path, {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                                     "history": history, "best": best})
        write_json(directory / "history.json", history)
        print(history[-1], flush=True)
    winner = torch.load(directory / "best.pt", weights_only=True, map_location="cpu")
    model.load_state_dict(winner["model"])
    write_json(directory / "test-report.json", {"test": score(model, dataset, "test", arm, micro),
                                               "selected_epoch": winner["epoch"], "protocol": spec})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", default=ROOT, nargs="?", type=Path)
    parser.add_argument("--modes", nargs="+", choices=MODES, default=("left", "independent"))
    parser.add_argument("--micro", default=8, type=int)
    parser.add_argument("--epochs", default=300, type=int)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    with workspace_lock(args.root / "train-lock"):
        for arm in args.modes:
            train(args.root, arm, args.micro, args.epochs)


if __name__ == "__main__":
    main()
