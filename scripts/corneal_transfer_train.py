"""Run matched full-budget ImageNet and scratch comparisons on the frozen datasets."""

import argparse
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from reverse_cinematography.io import file_hash, read_json, workspace_lock, write_json
from reverse_cinematography.model import checkpoint, lock
from scripts import corneal_geometry_train as geo
from scripts import corneal_lighting_joint as joint
from scripts import corneal_source_scale_train as source
from scripts import corneal_source_sweep as sweep
from scripts import corneal_transfer_models as transfer
from scripts.paper_scale_lightmatch_data import sh_basis

BATCH = 256
EPOCHS = 48
MODES = {"stereo": transfer.STEREO, "joint": transfer.JOINT, "geometry": transfer.GEOMETRY}


class LightingData:
    def __init__(self, root, image_root, fold, task, mode, device):
        folder = root / "trials" / f"fold-{fold}"
        tiles = image_root / "stereo" / f"fold-{fold}"
        inputs = read_json(folder / "provenance.json")
        images = read_json(tiles / "provenance.json")
        if images["inputs"]["source"] != inputs["signature"]:
            raise ValueError("The recovered RGB and lighting trial provenance must match")
        self.signatures = {"trials": inputs["signature"], "recovered_images": images["signature"]}
        self.rows = read_json(folder / "rows.json")
        self.parts = sweep.folds_parts(self.rows)
        people = sorted({r["person"] for r in self.rows})
        codes = {p: i for i, p in enumerate(people)}
        self.people = np.array([codes[r["person"]] for r in self.rows])
        self.device = device
        self.brightness = torch.from_numpy(np.load(folder / "illumination.npy")).to(device)
        self.bases = source.load_basis(people, device) if mode != "images" else None
        self.inputs = {}
        self.task, self.mode, self.fold = task, mode, fold
        if mode != "portrait":
            names = source.STEREO_MODES if task == "joint" else (mode,)
            self.inputs = {name: np.load(tiles / f"{name}.npy", mmap_mode="r") for name in names}
        self.directions = np.asarray(inputs["inputs"]["directions"])
        self.distances, _ = sweep.angular_grid(self.directions)
        self.target = sweep.learning_targets(self.rows, self.directions, device)
        self.sh = torch.from_numpy(sh_basis(self.directions)).to(device)

    def orders(self, epoch, seed):
        return [b for b in source.batch_order(self.parts["train"], self.people, self.fold, epoch, seed, BATCH)
                if len(b) == BATCH]

    def input(self, _phase, ids, _jitter=0):
        inputs = {}
        if self.bases is not None:
            inputs["portrait"] = source.render_portraits(ids, self.people, self.brightness, self.bases, self.device)
        if self.inputs and self.task == "stereo":
            inputs["eyes"] = torch.from_numpy(self.inputs[self.mode][ids]).to(self.device).float() / 255
        if self.inputs and self.task == "joint":
            a, b, c, d = self.inputs.values()
            matched = d[ids, 8:]
            if self.mode == "portrait-all-misaligned":
                left = ids % 2 == 0
                matched[left] = np.roll(matched[left], 7, axis=-1)
                matched[~left] = np.roll(matched[~left], -7, axis=-1)
            packed = np.concatenate([a[ids, :8], b[ids, :8], c[ids, :8], matched], axis=1)
            inputs["eyes"] = torch.from_numpy(packed).to(self.device).float() / 255
        return (inputs,)

    def model(self, initialization):
        return transfer.Lighting(self.task, self.mode, self.directions, initialization)

    def loss(self, pred, ids, extra):
        if self.task == "joint":
            return joint.objective(pred, self.target, self.brightness, ids)
        return source.train_loss(pred, self.target, ids)

    @torch.inference_mode()
    def evaluate(self, models, phase, size, cutoffs):
        ids = self.parts[phase]
        scope = [self.rows[i] for i in ids]
        outputs = {k: [] for k in models}
        lighting = {k: [] for k in models}
        for split in range(0, len(ids), size):
            take = ids[split:split + size]
            features, = self.input(phase, take)
            for name, model in models.items():
                with torch.autocast(self.device, dtype=torch.bfloat16, enabled=self.device == "cuda"):
                    pred = model(features)
                if self.task == "joint":
                    layout, radiance = pred
                    truth = self.brightness[take].float()
                    map_ = radiance.clamp_max(8).expm1() / joint.MAP_SCALE
                    relative = (map_ - truth).abs().sum((1, 2)) / truth.sum((1, 2)).clamp_min(1e-4)
                    wanted = torch.einsum("nlc,lk->nkc", truth, self.sh)
                    found = torch.einsum("nlc,lk->nkc", map_, self.sh)
                    sh_error = (found - wanted).square().mean((1, 2)).sqrt() / wanted[:, 0].abs().mean(1).clamp_min(1e-4)
                    lighting[name].append(torch.stack([relative, sh_error], dim=1).cpu().numpy())
                else:
                    layout = pred
                outputs[name].append([item.cpu().numpy() for item in layout])
        results, arrays = {}, {}
        include_key = np.array([r["ratio"] is None for r in scope])
        positive = np.array([bool(r["ratio"]) for r in scope])
        null = np.array([r["ratio"] == 0 for r in scope])
        for name, items in outputs.items():
            key, fill, confidence, width = [np.concatenate(v) for v in zip(*items, strict=True)]
            predictions = np.column_stack([sweep.local_centroids(key, self.directions, self.distances),
                                           sweep.local_centroids(fill, self.directions, self.distances),
                                           confidence, width])
            cutoff = cutoffs[name] if cutoffs is not None else sweep.rule_on_validation(predictions, scope)
            scored = sweep.score_trials(predictions, cutoff, scope)
            matched = np.asarray([s["matched"] == 2 for s in scored])
            de = np.asarray([s["direction_error"] for s in scored])
            we = np.asarray([s["width_error"] for s in scored])
            second = np.asarray([s["second_reported"] for s in scored])
            recall = float(np.mean([s["weighted_recall"] for s, keep in zip(scored, positive, strict=True) if keep]))
            score = {"joint_recovery": float(matched[positive].mean()), "false_alarm": float(second[null].mean()),
                     "key_angular_mae": float(de[include_key].mean()), "key_width_mae": float(we[include_key].mean()),
                     "weighted_recall": recall, "cutoff": cutoff}
            score["selection"] = score["key_angular_mae"] / 20 + score["key_width_mae"] / 12 - recall - 2 * score["joint_recovery"]
            arrays[name] = {"ids": ids, "layout": predictions, "joint_recovery": matched, "second_reported": second,
                            "key_angular_error": de, "key_width_error": we}
            if self.task == "joint":
                error = np.concatenate(lighting[name])
                score["radiance_relative_l1"], score["sh_normalized_rmse"] = map(float, error.mean(0))
                score["selection"] += score["radiance_relative_l1"]
                arrays[name].update(radiance_relative_l1=error[:, 0], sh_normalized_rmse=error[:, 1])
            results[name] = score
        return results, arrays


class GeometryData:
    def __init__(self, root, mode, device):
        self.batches = geo.Batches(root / "dataset", device)
        self.signatures = {"geometry_dataset": read_json(root / "dataset/provenance.json")["signature"]}
        self.parts = {p: np.arange(len(v["rig"])) for p, v in self.batches.splits.items()}
        self.mode, self.device = mode, device

    def model(self, initialization):
        return transfer.Scene(self.mode, initialization)

    def orders(self, epoch, seed):
        ranked = np.random.default_rng([seed, epoch]).permutation(self.parts["train"])
        return [ranked[i:i + BATCH] for i in range(0, len(ranked) // BATCH * BATCH, BATCH)]

    def input(self, phase, ids, jitter=0):
        image, depth, rgb, surface, rig, centers, origins = self.batches(phase, ids)
        values = transfer.scene_features(image, centers, origins, self.mode, jitter)
        return values, depth, rgb, surface, rig

    def loss(self, pred, _ids, extra):
        depth, rgb, surface, _ = extra
        return geo.loss(pred, depth, rgb, surface > 0)

    @torch.inference_mode()
    def evaluate(self, models, phase, size, _cutoffs):
        ids = self.parts[phase]
        reports = {k: {} for k in models}
        rigs = []
        for start in range(0, len(ids), size):
            values, d, novel, segmentation, rig = self.input(phase, ids[start:start + size])
            rigs.append(rig.cpu().numpy())
            for name, model in models.items():
                with torch.autocast(self.device, dtype=torch.bfloat16, enabled=self.device == "cuda"):
                    z, rgb, fg = model(values)
                metrics = geo.measurements(1000 * z.exp(), rgb, d, novel, fg, segmentation > 0, torch.ones_like(d, dtype=torch.bool))
                for key, val in metrics.items():
                    reports[name].setdefault(key, []).append(val.cpu().numpy())
        rigs = np.concatenate(rigs)
        scores, stored = {}, {}
        for name, vals in reports.items():
            arrays = {k: np.concatenate(v) for k, v in vals.items()}
            out = geo.aggregate(arrays, rigs)
            out["selection"] = out["abs_rel"] + .013 * (35 - out["rgb_psnr_db"])
            if phase == "test":
                out["by_rig"] = {str(i): geo.aggregate({k: v[rigs == i] for k, v in arrays.items()}, rigs[rigs == i])
                                 for i in np.unique(rigs)}
            scores[name] = out
            stored[name] = {"ids": ids, "rig": rigs, **arrays}
        return scores, stored


def train(data, output, task, mode, seed, epochs, micro, device):
    if (output / "test-report.json").exists():
        return
    updates = len(data.parts["train"]) // BATCH
    if not updates:
        raise ValueError("The training set is smaller than one full optimizer batch")
    spec = {**data.signatures, "code": file_hash(__file__), "arch": file_hash(transfer.__file__),
            "base": "Torchvision ResNet18_Weights.IMAGENET1K_V1", "task": task, "mode": mode,
            "initializations": list(transfer.INIT), "seed": seed, "epochs": epochs,
            "effective_batch": BATCH, "microbatch": micro, "train_population": len(data.parts["train"]),
            "steps_per_epoch": updates, "optimizer_updates_per_arm": updates * epochs,
            "matched": ["architecture", "heads at initialization", "example order", "optimizer", "learning rates", "budget"]}
    lock(output / "protocol.json", spec)
    models, optimizers, schedulers = {}, {}, {}
    for arm in transfer.INIT:
        torch.manual_seed(seed)
        model = data.model(arm).to(device)
        models[arm] = model
        trunk = [p for n, p in model.named_parameters() if n.startswith(("photo.", "eye.trunk.", "trunk."))]
        trunk_ids = {id(p) for p in trunk}
        heads = [p for p in model.parameters() if id(p) not in trunk_ids]
        optimizers[arm] = torch.optim.AdamW([{"params": trunk, "lr": .0003}, {"params": heads, "lr": .0008}],
                                            fused=device == "cuda", weight_decay=.012)
        schedulers[arm] = torch.optim.lr_scheduler.CosineAnnealingLR(optimizers[arm], updates * epochs, eta_min=.00002)
    path = output / "latest.pt"
    history, best = [], dict.fromkeys(models, float("inf"))
    last_cutoffs = {}
    if path.exists():
        state = torch.load(path, map_location="cpu", weights_only=True)
        history, best, last_cutoffs = state["history"], state["best"], state["cutoffs"]
        for arm, model in models.items():
            model.load_state_dict(state["models"][arm])
            optimizers[arm].load_state_dict(state["optimizers"][arm])
            schedulers[arm].load_state_dict(state["schedulers"][arm])
    print(f"{task}/{mode}: {BATCH} effective, {micro} micro, {updates * epochs:,} updates per arm", flush=True)
    for epoch in range(len(history), epochs):
        started = monotonic()
        torch.manual_seed(seed + 1000 * epoch)
        for model in models.values():
            model.train()
        rng = np.random.default_rng([seed, epoch, 7501])
        for step, ids in enumerate(data.orders(epoch, seed), 1):
            for opt in optimizers.values():
                opt.zero_grad(set_to_none=True)
            for start in range(0, BATCH, micro):
                samples = ids[start:start + micro]
                jitter = int(rng.choice((0, 0, 0, -2, -1, 1, 2))) if mode == "all-calibration-aug" else 0
                inputs, *extra = data.input("train", samples, jitter)
                for arm, model in models.items():
                    with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
                        prediction = model(inputs)
                    (data.loss(prediction, samples, extra) * (len(samples) / BATCH)).backward()
            for arm, opt in optimizers.items():
                torch.nn.utils.clip_grad_norm_(models[arm].parameters(), 2.)
                opt.step()
                schedulers[arm].step()
            if step % 16 == 0 or step == updates:
                print(f"{task}/{mode} epoch {epoch+1}/{epochs}, update {step}/{updates}, {monotonic()-started:.1f}s", flush=True)
        for model in models.values():
            model.eval()
        dev, arrays = data.evaluate(models, "val", micro, None)
        last_cutoffs = {k: v.get("cutoff") for k, v in dev.items()}
        for arm, metrics in dev.items():
            if metrics["selection"] < best[arm]:
                best[arm] = metrics["selection"]
                checkpoint(output / f"best-{arm}.pt", {"model": models[arm].state_dict(), "epoch": epoch + 1,
                                                       "cutoff": metrics.get("cutoff")})
                np.savez_compressed(output / f"validation-{arm}.npz", **arrays[arm])
        history.append({"epoch": epoch + 1, "updates_per_arm": (epoch+1) * updates, "validation": dev})
        checkpoint(path, {"history": history, "best": best, "cutoffs": last_cutoffs,
                          "models": {k: m.state_dict() for k, m in models.items()},
                          "optimizers": {k: v.state_dict() for k, v in optimizers.items()},
                          "schedulers": {k: v.state_dict() for k, v in schedulers.items()}})
        write_json(output / "history.json", history)
        print(history[-1], flush=True)
    for model in models.values():
        model.eval()
    final, _ = data.evaluate(models, "test", micro, last_cutoffs)
    selected, epochs_ = {}, {}
    for arm, model in models.items():
        state = torch.load(output / f"best-{arm}.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
        selected[arm], epochs_[arm] = state["cutoff"], state["epoch"]
    scored, arrays = data.evaluate(models, "test", micro, selected)
    for arm, values in arrays.items():
        np.savez_compressed(output / f"test-{arm}.npz", **values)
    write_json(output / "test-report.json", {"protocol": spec, "selection_epochs": epochs_, "test": scored,
                                             "fixed_final_budget": final})
    path.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=MODES)
    parser.add_argument("mode")
    parser.add_argument("output", type=Path)
    parser.add_argument("--source", type=Path, default=Path("work/corneal-source-scale"))
    parser.add_argument("--images", type=Path, default=Path("work/corneal-stereo-study"))
    parser.add_argument("--geometry", type=Path, default=Path("work/corneal-geometry-study"))
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--micro", type=int, default=16)
    parser.add_argument("--fold", type=int, default=1, choices=range(1, 6))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.mode not in MODES[args.task] or not 1 <= args.micro <= BATCH or args.epochs <= 0:
        parser.error(f"Invalid mode or training budget. Modes for {args.task}: {MODES[args.task]}")
    device = "cuda"
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    output = args.output / args.task / args.mode / f"fold-{args.fold}" / f"seed-{args.seed}"
    with workspace_lock(output):
        if args.task == "geometry":
            study = GeometryData(args.geometry, args.mode, device)
        else:
            study = LightingData(args.source, args.images, args.fold, args.task, args.mode, device)
        train(study, output, args.task, args.mode, args.seed, args.epochs, args.micro, device)


if __name__ == "__main__":
    main()
