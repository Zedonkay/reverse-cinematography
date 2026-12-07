"""Learn metric depth and a central scene view from recovered corneal RGB."""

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
from scripts import corneal_geometry_data as data

DEPTHS = 20
MODES = data.MODES


class Batches:
    def __init__(self, folder, device):
        self.device = device
        self.eyes = torch.from_numpy(np.load(folder / "eye_centers.npy")).to(device)
        self.origins = torch.from_numpy(np.load(folder / "noncentral_origins.npy")).to(device)
        self.splits = {}
        for phase in ("train", "val", "test"):
            self.splits[phase] = {key: np.load(folder / phase / f"{key}.npy", mmap_mode="r")
                                  for key in ("rgb", "depth_mm", "novel_rgb", "surface_id", "rig")}

    def __call__(self, phase, ids):
        arrays = self.splits[phase]
        values = {k: torch.from_numpy(v[ids]).to(self.device) for k, v in arrays.items()}
        rig = values["rig"].long()
        return (values["rgb"].float() / 255, values["depth_mm"].float(), values["novel_rgb"].float() / 255,
                values["surface_id"], rig, self.eyes[rig], self.origins[rig])


def sweep(rgb, eye_centers, physical_origins=None):
    """Reproject recovered RGB to the virtual center over metric depth hypotheses."""
    device = rgb.device
    n, _, h, w = rgb.shape
    levels = torch.logspace(math.log10(230.), math.log10(4350.), DEPTHS, device=device)
    coordinates = (torch.arange(h, device=device) + .5) / h * 2 - 1
    v, u = torch.meshgrid(coordinates, coordinates, indexing="ij")
    directions = torch.stack([(data.EXTENT * u).tan(), -(data.EXTENT * v).tan(), torch.ones_like(u)], dim=-1)
    xyz = levels[None, :, None, None, None] * directions[None, None]
    views = []
    for side in range(2):
        observed = rgb[:, side * 4:side * 4 + 4]
        ray = xyz - eye_centers[:, side, None, None, None]

        def grid(vectors):
            ratio = vectors[..., :2] / vectors[..., 2:].clamp_min(.1)
            angle = ratio.atan() * torch.tensor([1., -1.], device=device) / data.EXTENT
            return angle.reshape(n, DEPTHS * h, w, 2)

        grid_xy = grid(ray)
        if physical_origins is not None:
            origins = physical_origins[:, side].permute(0, 3, 1, 2)
            sampled = F.grid_sample(torch.cat([origins, observed[:, 3:4]], 1), grid_xy, align_corners=False)
            color_weight = sampled[:, 3:].clamp_min(.02)
            reflected = (sampled[:, :3] / color_weight).reshape(n, 3, DEPTHS, h, w)
            reflected = reflected.permute(0, 2, 3, 4, 1)
            grid_xy = grid(xyz - reflected)
        values = F.grid_sample(observed, grid_xy, align_corners=False).reshape(n, 4, DEPTHS, h, w)
        views.append(values)
    both = (views[0][:, 3] > .8) & (views[1][:, 3] > .8)
    color = torch.stack([view[:, :3] / view[:, 3:].clamp_min(.1) for view in views])
    diff = (color[0] - color[1]).abs().mean(dim=1)
    valid = both.float()
    mass = F.avg_pool2d(valid, 5, stride=1, padding=2)
    cost = F.avg_pool2d(diff * valid, 5, stride=1, padding=2) / mass.clamp_min(.01)
    cost = torch.where((mass > .45) & both, cost, 1.0)
    return cost, levels, color.mean(0)


def features(rgb, centers, physical):
    simple, levels, color_s = sweep(rgb, centers)
    exact, _, color_e = sweep(rgb, centers, physical)
    values = {}
    for mode in MODES:
        x = torch.zeros_like(rgb)
        if mode == "left":
            x[:, :4] = rgb[:, :4]
        if mode in ("independent", "simple", "all"):
            x[:, :8] = rgb[:, :8]
        if mode in ("epipolar", "all"):
            x[:, 8:] = rgb[:, 8:]
        c = simple if mode in ("simple", "all") else torch.zeros_like(simple)
        e = exact if mode == "all" else torch.zeros_like(exact)
        values[mode] = torch.cat([x, c, e], dim=1)
    return values, (simple, levels, color_s), (exact, levels, color_e)


def block(cin, cout, stride=1):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, stride=stride, padding=1), nn.GroupNorm(8, cout), nn.SiLU(),
                         nn.Conv2d(cout, cout, 3, padding=1), nn.GroupNorm(8, cout), nn.SiLU())


class Reconstructor(nn.Module):
    def __init__(self):
        super().__init__()
        self.high = block(16 + 2 * DEPTHS, 32)
        self.mid = block(32, 48, stride=2)
        self.low = block(48, 64, stride=2)
        self.decode = block(64 + 48, 48)
        self.combine = block(48 + 32, 32)
        self.output = nn.Conv2d(32, 5, 1)

    def forward(self, x):
        high = self.high(x)
        mid = self.mid(high)
        y = self.decode(torch.cat([F.interpolate(self.low(mid), scale_factor=2, mode="nearest"), mid], dim=1))
        out = self.output(self.combine(torch.cat([F.interpolate(y, scale_factor=2, mode="nearest"), high], dim=1)))
        return out[:, 0].float().clamp(-2.3, 2.5), out[:, 1:4].float().sigmoid(), out[:, 4].float()


def loss(pred, depth, rgb, foreground):
    log_depth, novel, fg = pred
    return (F.smooth_l1_loss(log_depth, (depth / 1000).log(), beta=.15)
            + F.l1_loss(novel, rgb) + .2 * F.binary_cross_entropy_with_logits(fg, foreground.float()))


def analytical(geometry, fallback):
    cost, levels, colors = geometry
    index = cost.argmin(dim=1)
    valid = cost.min(dim=1).values < .99
    before = torch.gather(cost, 1, (index - 1).clamp_min(0)[:, None]).squeeze(1)
    center = torch.gather(cost, 1, index[:, None]).squeeze(1)
    after = torch.gather(cost, 1, (index + 1).clamp_max(len(levels) - 1)[:, None]).squeeze(1)
    curve = before + after - 2 * center
    sub_bin = ((before - after) / (2 * curve.clamp_min(.00001))).clamp(-.5, .5)
    sub_bin = torch.where((index > 0) & (index < len(levels) - 1) & (curve > 0), sub_bin, 0.)
    depth = levels[index] * (levels[1] / levels[0]) ** sub_bin
    depth = torch.where(valid, depth, fallback)
    color = torch.gather(colors, 2, index[:, None, None].expand(-1, 3, 1, -1, -1)).squeeze(2)
    return depth, color, valid


def measurements(depth, color, truth, novel, fg, labels, valid):
    error = (depth - truth).abs()
    metrics = {"mae_mm": error.mean((-1, -2)), "abs_rel": (error / truth).mean((-1, -2)),
               "rgb_psnr_db": -10 * (color.sub(novel).square().mean((1, 2, 3)).clamp_min(1e-9)).log10(),
               "depth_coverage": valid.float().mean((-1, -2))}
    for name, subset in {"near": truth < 650, "mid": (truth >= 650) & (truth < 1500),
                         "far": truth >= 1500}.items():
        metrics[f"{name}_error_sum"] = (error * subset).sum((-1, -2))
        metrics[f"{name}_pixels"] = subset.sum((-1, -2))
    q = truth.shape[-1] // 2
    offset = truth[..., :q].mean((-1, -2)) - truth[..., q:].mean((-1, -2))
    prediction = depth[..., :q].mean((-1, -2)) - depth[..., q:].mean((-1, -2))
    difference = offset.abs() >= 200
    metrics["ordering_eligible"] = difference
    metrics["ordering_correct"] = difference & (prediction.sign() == offset.sign())
    if fg is not None:
        fg = fg > 0
        metrics["foreground_intersection"] = (fg & labels).sum((-1, -2))
        metrics["foreground_union"] = (fg | labels).sum((-1, -2))
    return metrics


def aggregate(values, rigs):
    result = {"scenes": int(len(rigs))}
    means = ("mae_mm", "abs_rel", "rgb_psnr_db", "depth_coverage")
    fractions = tuple((f"{zone}_mae_mm", f"{zone}_error_sum", f"{zone}_pixels") for zone in ("near", "mid", "far"))
    fractions += (("ordering_accuracy", "ordering_correct", "ordering_eligible"),
                  ("foreground_iou", "foreground_intersection", "foreground_union"))
    for label in means:
        result[label] = float(values[label].mean())
    for label, numerator, denominator in fractions:
        if numerator in values and values[denominator].sum() > 0:
            result[label] = float(values[numerator].sum() / values[denominator].sum())
    return result


@torch.inference_mode()
def evaluate(models, batches, phase, size, fallback, limit=None):
    count = min(limit or 10**9, len(batches.splits[phase]["rig"]))
    totals, rig_ids = {}, []
    for m in models.values():
        m.eval()
    for start in range(0, count, size):
        images, truth, novel, labels, rig, centers, origins = batches(phase, np.arange(start, min(start + size, count)))
        x, simple, exact = features(images, centers, origins)
        rig_ids.extend(rig.cpu().tolist())
        predictions = {}
        if phase == "test":
            predictions = {"constant_depth": (torch.full_like(truth, fallback), images[:, :3],
                                               torch.zeros_like(truth, dtype=torch.bool), None)}
            for key, value in (("central_sweep", simple), ("noncentral_sweep", exact)):
                d, color, v = analytical(value, fallback)
                predictions[key] = (d, torch.where(v[:, None], color, images[:, :3]), v, None)
        for name, model in models.items():
            depth, rgb, fg = model(x[name])
            predictions[name] = (1000 * depth.exp(), rgb, torch.ones_like(truth, dtype=torch.bool), fg)
        for name, (depth, rgb, valid, fg) in predictions.items():
            values = measurements(depth, rgb, truth, novel, fg, labels > 0, valid)
            report = totals.setdefault(name, {k: [] for k in values})
            for k, v in values.items():
                report[k].append(v.cpu().numpy())
    rigs = np.array(rig_ids)
    result = {}
    for name, data_ in totals.items():
        whole = {k: np.concatenate(v) for k, v in data_.items()}
        result[name] = aggregate(whole, rigs)
        if phase == "test":
            result[name]["by_rig"] = {str(i): aggregate({k: v[rigs == i] for k, v in whole.items()}, rigs[rigs == i])
                                      for i in np.unique(rigs)}
    return result


def run(root, modes, epochs, effective, micro, seed, device):
    batches = Batches(root / "dataset", device)
    training = len(batches.splits["train"]["rig"])
    val_max = len(batches.splits["val"]["rig"])
    fallback = float(np.median(batches.splits["train"]["depth_mm"][::32].astype(np.float32)))
    output = root / "runs" / f"seed-{seed}-batch-{effective}"
    spec = {"code": file_hash(__file__), "data": read_json(root / "dataset/provenance.json")["signature"],
            "modes": modes, "epochs": epochs, "effective_batch": effective, "microbatch": micro,
            "optimizer_updates_per_model": epochs * int(np.ceil(training / effective)), "seed": seed,
            "steps_per_update": int(np.ceil(effective / micro)), "train_scenes": training}
    lock(output / "protocol.json", spec)
    models, opts, schedule = {}, {}, {}
    for name in modes:
        torch.manual_seed(seed)
        models[name] = Reconstructor().to(device)
        opts[name] = torch.optim.AdamW(models[name].parameters(), lr=.0008, fused=device == "cuda")
        schedule[name] = torch.optim.lr_scheduler.CosineAnnealingLR(opts[name], spec["optimizer_updates_per_model"],
                                                                  eta_min=.00004)
    last = output / "latest.pt"
    log, best = [], dict.fromkeys(modes, float("inf"))
    if last.exists():
        state = torch.load(last, map_location="cpu", weights_only=True)
        log, best = state["log"], state["best"]
        for name, model in models.items():
            model.load_state_dict(state["models"][name])
            opts[name].load_state_dict(state["opts"][name])
            schedule[name].load_state_dict(state["schedule"][name])
    for epoch in range(len(log), epochs):
        started = monotonic()
        ids = np.random.default_rng([seed, epoch]).permutation(training)
        for m in models.values():
            m.train()
        for start in range(0, training, effective):
            ids_ = ids[start:start + effective]
            for opt in opts.values():
                opt.zero_grad(set_to_none=True)
            for begin in range(0, len(ids_), micro):
                segment = ids_[begin:begin + micro]
                image, depth, rgb, surface, _, centers, physical = batches("train", segment)
                x, _, _ = features(image, centers, physical)
                for name, model in models.items():
                    with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
                        prediction = model(x[name])
                    objective = loss(prediction, depth, rgb, surface > 0) * (len(segment) / len(ids_))
                    objective.backward()
            for name, opt in opts.items():
                nn.utils.clip_grad_norm_(models[name].parameters(), 2.)
                opt.step()
                schedule[name].step()
            if (start // effective + 1) % 16 == 0:
                print(f"epoch {epoch + 1}/{epochs}, update {start // effective + 1}, {monotonic()-started:.1f}s", flush=True)
        validation = evaluate(models, batches, "val", micro, fallback, limit=val_max)
        for name, value in validation.items():
            score = value["abs_rel"] + .013 * (35 - value["rgb_psnr_db"])
            if score < best[name]:
                best[name] = score
                checkpoint(output / f"best-{name}.pt", models[name].state_dict())
        log.append({"epoch": epoch + 1, "seconds": monotonic() - started, "validation": validation})
        checkpoint(last, {"log": log, "best": best, "models": {k: m.state_dict() for k, m in models.items()},
                          "opts": {k: o.state_dict() for k, o in opts.items()},
                          "schedule": {k: s.state_dict() for k, s in schedule.items()}})
        write_json(output / "history.json", log)
        print(f"checkpoint epoch {epoch + 1}: {validation}", flush=True)
    for name, model in models.items():
        model.load_state_dict(torch.load(output / f"best-{name}.pt", weights_only=True, map_location="cpu"))
    result = evaluate(models, batches, "test", micro, fallback)
    write_json(output / "test-report.json", {"protocol": spec, "test": result})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--epochs", type=int, default=48)
    parser.add_argument("--micro", type=int, default=16)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    parser.add_argument("--physics-only", action="store_true")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.physics_only:
        batches = Batches(args.root / "dataset", args.device)
        values = np.asarray(batches.splits["train"]["depth_mm"][::32], dtype=np.float32)
        prior = float(np.median(values))
        result = evaluate({}, batches, "test", args.micro, prior, args.limit)
        write_json(args.root / "physics-baselines.json", {"train_median_mm": prior, "test": result})
    else:
        if args.epochs < 1 or not 1 <= args.micro <= args.batch:
            parser.error("Expected positive epochs and at most one effective batch per microbatch")
        with workspace_lock(args.root / f"train-seed-{args.seed}-batch-{args.batch}"):
            run(args.root, args.modes, args.epochs, args.batch, args.micro, args.seed, args.device)


if __name__ == "__main__":
    main()
