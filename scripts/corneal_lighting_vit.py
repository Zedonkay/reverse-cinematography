"""Compare a frozen lighting representation and a standalone ViT on the same RGB views."""

import argparse
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from reverse_cinematography.io import file_hash, read_json, workspace_lock, write_json
from reverse_cinematography.model import checkpoint, lock
from scripts import corneal_lighting_joint as joint
from scripts import corneal_lighting_vit_data as stage
from scripts import corneal_source_sweep as sweep
from scripts.paper_scale_lightmatch_data import sh_basis

BATCH = 256
EPOCHS = 24
WIDTH = 96
MODES = {"portrait": (0,), "eyes": (1, 2), "both": (0, 1, 2)}
REGIMES = ("frozen-head", "direct-vit")


class LightReadout(nn.Module):
    def __init__(self, lamps):
        super().__init__()
        self.lamps = lamps
        self.queries = nn.Parameter(torch.randn(3, WIDTH) * .03)
        self.attention = nn.MultiheadAttention(WIDTH, 4, batch_first=True)
        self.norm = nn.LayerNorm(WIDTH)
        self.source = nn.Linear(WIDTH, lamps)
        self.properties = nn.Linear(WIDTH, 2)
        self.radiance = nn.Linear(WIDTH, lamps * 3)

    def forward(self, x):
        q = self.queries[None].expand(len(x), -1, -1)
        pooled = self.norm(self.attention(q, x, x, need_weights=False)[0] + q)
        directions = self.source(pooled[:, :2]).float()
        props = self.properties(pooled[:, 2]).float()
        layout = directions[:, 0], directions[:, 1], props[:, 0], props[:, 1].sigmoid() * 65 + 3
        return layout, F.softplus(self.radiance(pooled[:, 2]).float().reshape(-1, self.lamps, 3) - 2.)


class Lighting(nn.Module):
    def __init__(self, regime, mode, lamps):
        super().__init__()
        # Construct the common readout first so both regimes start from the same head tensors.
        self.readout = LightReadout(lamps)
        self.views = MODES[mode]
        self.frozen = regime == "frozen-head"
        self.position = nn.Parameter(torch.randn(1, stage.TOKENS, WIDTH) * .035)
        self.modality = nn.Parameter(torch.randn(3, 1, WIDTH) * .035)
        if self.frozen:
            self.projection = nn.Linear(768, WIDTH)
        else:
            if 0 in self.views:
                self.portrait_patch = nn.Conv2d(3, WIDTH, 32, stride=32)
            if len(self.views) > 1:
                self.eye_patch = nn.Conv2d(3, WIDTH, 8, stride=8)
            layer = nn.TransformerEncoderLayer(WIDTH, 4, 3 * WIDTH, dropout=.08, activation="gelu",
                                               batch_first=True, norm_first=True)
            self.vit = nn.TransformerEncoder(layer, 3, norm=nn.LayerNorm(WIDTH), enable_nested_tensor=False)

    def forward(self, rgb, frozen):
        blocks = []
        for index in self.views:
            if self.frozen:
                features = self.projection(frozen[:, index])
            else:
                patch = self.portrait_patch if index == 0 else self.eye_patch
                features = patch(rgb[index]).flatten(2).transpose(1, 2)
            blocks.append(features + self.position + self.modality[index])
        tokens = torch.cat(blocks, dim=1)
        if not self.frozen:
            tokens = self.vit(tokens)
        return self.readout(tokens)


class Inputs:
    def __init__(self, path, device):
        self.rows = read_json(path / "rows.json")
        self.parts = sweep.folds_parts(self.rows)
        self.directions = np.load(path / "directions.npy")
        self.distances, _ = sweep.angular_grid(self.directions)
        self.target = sweep.learning_targets(self.rows, self.directions, device)
        self.sh = torch.from_numpy(sh_basis(self.directions)).to(device)
        names = ("portrait", "eyes", "frozen", "illumination")
        self.portrait, self.eyes, self.frozen, self.brightness = (
            torch.from_numpy(np.load(path / (name + ".npy"))).to(device) for name in names)

    def take(self, ids):
        views = ((self.portrait[ids].float() / 255 - .5) * 2,
                 *((self.eyes[ids].float() / 255 - .5) * 2).unbind(1))
        return views, self.frozen[ids]


@torch.inference_mode()
def predict(models, data, part, thresholds=None):
    ids = data.parts[part]
    scope = [data.rows[i] for i in ids]
    outputs = {name: [] for name in models}
    maps = {name: [] for name in models}
    for model in models.values():
        model.eval()
    for start in range(0, len(ids), BATCH):
        group = ids[start:start + BATCH]
        inputs = data.take(group)
        truth = data.brightness[group].float()
        wanted = torch.einsum("nlc,lk->nkc", truth, data.sh)
        for name, model in models.items():
            with torch.autocast("cuda", dtype=torch.bfloat16):
                layout, estimate = model(*inputs)
            radiance = estimate.clamp_max(8).expm1() / joint.MAP_SCALE
            error = (radiance - truth).abs().sum((1, 2)) / truth.sum((1, 2)).clamp_min(1e-4)
            found = torch.einsum("nlc,lk->nkc", radiance, data.sh)
            harmonics = (found - wanted).square().mean((1, 2)).sqrt()
            harmonics = harmonics / wanted[:, 0].abs().mean(1).clamp_min(1e-4)
            outputs[name].append([item.cpu().numpy() for item in layout])
            maps[name].append(torch.stack([error, harmonics], 1).cpu().numpy())
    metrics, arrays = {}, {}
    positive = np.asarray([bool(r["ratio"]) for r in scope])
    single = np.asarray([r["ratio"] is None for r in scope])
    null = np.asarray([r["ratio"] == 0 for r in scope])
    for name, rows in outputs.items():
        key, fill, confidence, width = [np.concatenate(v) for v in zip(*rows, strict=True)]
        layout = np.column_stack([sweep.local_centroids(key, data.directions, data.distances),
                                  sweep.local_centroids(fill, data.directions, data.distances), confidence, width])
        threshold = (sweep.rule_on_validation(layout, scope) if thresholds is None else thresholds[name])
        scores = sweep.score_trials(layout, threshold, scope)
        achieved = np.asarray([v["matched"] == 2 for v in scores])
        direction = np.asarray([v["direction_error"] for v in scores])
        width_error = np.asarray([v["width_error"] for v in scores])
        emitted = np.asarray([v["second_reported"] for v in scores])
        errors = np.concatenate(maps[name])
        report = {"radiance_relative_l1": float(errors[:, 0].mean()), "sh_normalized_rmse": float(errors[:, 1].mean()),
                  "key_direction_mae_deg": float(direction[single].mean()), "key_width_mae_deg": float(width_error[single].mean()),
                  "both_sources": float(achieved[positive].mean()), "false_alarm": float(emitted[null].mean()),
                  "validation_cutoff": threshold}
        report["selection"] = report["radiance_relative_l1"] + report["key_direction_mae_deg"] / 40 - report["both_sources"]
        metrics[name] = report
        arrays[name] = {"layout": layout, "radiance_relative_l1": errors[:, 0], "sh_normalized_rmse": errors[:, 1],
                        "key_direction_mae_deg": direction, "key_width_mae_deg": width_error, "both_sources": achieved,
                        "false_alarm": emitted, "ids": ids}
    return metrics, arrays


def compare(arrays, data, contrasts):
    scope = [data.rows[i] for i in data.parts["test"]]
    panorama = np.asarray([r["environment"] for r in scope])
    people = np.asarray([r["person"] for r in scope])
    measures = {"radiance_relative_l1": np.ones(len(scope), dtype=bool),
                "key_direction_mae_deg": np.asarray([r["ratio"] is None for r in scope]),
                "both_sources": np.asarray([bool(r["ratio"]) for r in scope])}
    result = {}
    for first, second in contrasts:
        values = {}
        for metric, keep in measures.items():
            a = arrays[first][metric][keep].astype(float)
            b = arrays[second][metric][keep].astype(float)
            delta = (a - b) if metric == "both_sources" else (b - a)
            _, group = np.unique(panorama[keep], return_inverse=True)
            sums, counts = np.bincount(group, delta), np.bincount(group)
            sample = np.random.default_rng(1703).integers(len(sums), size=(2000, len(sums)))
            simulated = sums[sample].sum(1) / counts[sample].sum(1)
            values[metric] = {"gain": float(delta.mean()), "panorama_bootstrap_ci95": np.quantile(simulated, [.025, .975]).tolist(),
                              "by_person": {person: float(delta[people[keep] == person].mean()) for person in sorted(set(people[keep]))}}
        result[f"{first} vs {second}"] = values
    return result


def run(root, epochs, seed):
    staged = root / "dataset"
    data = Inputs(staged, "cuda")
    cases = {f"{regime}-{name}": (regime, name) for regime in REGIMES for name in MODES}
    output = root / "runs" / f"seed-{seed}"
    steps = len(data.parts["train"]) // BATCH
    spec = {"code": file_hash(__file__), "data": read_json(staged / "provenance.json")["signature"],
            "seed": seed, "epochs": epochs, "batch": BATCH, "updates_per_model": epochs * steps, "models": cases,
            "validation_selection": "relative RGB light-field error + key angular MAE / 40 - both-source recovery",
            "lighting_target": "149-direction RGB radiance, key/fill direction, fill presence, key width",
            "scope": {k: len(v) for k, v in data.parts.items()}}
    lock(output / "protocol.json", spec)
    models, opts, schedules = {}, {}, {}
    for name, (regime, modality) in cases.items():
        torch.manual_seed(seed)
        model = Lighting(regime, modality, len(data.directions)).cuda()
        models[name] = model
        opts[name] = torch.optim.AdamW(model.parameters(), lr=.00055, weight_decay=.015, fused=True)
        schedules[name] = torch.optim.lr_scheduler.CosineAnnealingLR(opts[name], epochs * steps, eta_min=.00004)
    latest = output / "latest.pt"
    history, best = [], dict.fromkeys(cases, float("inf"))
    if latest.is_file():
        state = torch.load(latest, map_location="cpu", weights_only=True)
        history, best = state["history"], state["best"]
        for name, model in models.items():
            model.load_state_dict(state["models"][name])
            opts[name].load_state_dict(state["optimizers"][name])
            schedules[name].load_state_dict(state["schedulers"][name])
    print(f"{len(models)} matched fits, {BATCH} examples per update, {epochs * steps:,} updates per fit", flush=True)
    for epoch in range(len(history), epochs):
        start = monotonic()
        torch.manual_seed(268 + seed + 1000 * epoch)
        order = np.random.default_rng([seed, 5743, epoch]).permutation(data.parts["train"])
        for model in models.values():
            model.train()
        cumulative = {name: torch.zeros((), device="cuda") for name in models}
        for offset in range(0, len(order), BATCH):
            ids = order[offset:offset + BATCH]
            values = data.take(ids)
            for name, model in models.items():
                opt = opts[name]
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    predictions = model(*values)
                loss = joint.objective(predictions, data.target, data.brightness, ids)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 2.)
                opt.step()
                schedules[name].step()
                cumulative[name] += loss.detach()
        scores, estimates = predict(models, data, "val")
        for name, score in scores.items():
            if score["selection"] < best[name]:
                best[name] = score["selection"]
                checkpoint(output / f"best-{name}.pt", {"model": models[name].state_dict(), "epoch": epoch + 1,
                                                          "cutoff": score["validation_cutoff"]})
                np.savez_compressed(output / f"val-{name}.npz", **estimates[name])
        entry = {"epoch": epoch + 1, "updates_per_model": (epoch + 1) * steps, "seconds": monotonic() - start,
                 "training_loss": {k: float(v / steps) for k, v in cumulative.items()}, "validation": scores}
        history.append(entry)
        checkpoint(latest, {"history": history, "best": best, "models": {k: m.state_dict() for k, m in models.items()},
                            "optimizers": {k: o.state_dict() for k, o in opts.items()},
                            "schedulers": {k: s.state_dict() for k, s in schedules.items()}})
        write_json(output / "history.json", history)
        print(f"Epoch {epoch+1}/{epochs}, {entry['seconds']:.1f}s, validation radiance rel L1 "
              f"{ {k: round(v['radiance_relative_l1'], 3) for k, v in scores.items()} }", flush=True)
    thresholds, selected = {}, {}
    for name, model in models.items():
        state = torch.load(output / f"best-{name}.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
        thresholds[name], selected[name] = state["cutoff"], state["epoch"]
    scores, predictions = predict(models, data, "test", thresholds)
    contrasts = [(f"{regime}-both", f"{regime}-portrait") for regime in REGIMES]
    contrasts += [(f"{regime}-both", f"{regime}-eyes") for regime in REGIMES]
    contrasts += [(f"direct-vit-{name}", f"frozen-head-{name}") for name in MODES]
    for name, values in predictions.items():
        np.savez_compressed(output / f"test-{name}.npz", **values)
    write_json(output / "test-report.json", {"protocol": spec, "selected_epochs": selected, "test": scores,
                                             "positive_gain_favors_first_model": compare(predictions, data, contrasts)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, default=stage.ROOT, nargs="?")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    with workspace_lock(args.root / "train-lock"):
        run(args.root, args.epochs, args.seed)


if __name__ == "__main__":
    main()
