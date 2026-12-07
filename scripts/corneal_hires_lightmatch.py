"""Train a LightMatch readout on high-resolution POLAR corneal RGB."""

import argparse
from pathlib import Path
from time import monotonic

import numpy as np
from safetensors.torch import load_file
import timm
import torch
from torch import nn
from torch.nn import functional as F

from reverse_cinematography.io import file_hash, product, read_json, workspace_lock, write_json
from reverse_cinematography.model import checkpoint, lock
from reverse_cinematography.sphere import RGB, angular
from scripts.corneal_hires_lightmatch_data import ROOT, SIZE
from scripts.lightmatch_paired_audit import LightingHead, MODEL, REVISION, lamp_estimate, snapshot_download

MODES = {"portrait": (0,), "eyes": (1, 2), "combined": (0, 1, 2)}
PHASES = (("base", 20, .0003), ("adaptation", 4, .0001))
BATCH = 256
DEVICE = "cuda"


class Dataset:
    def __init__(self, root):
        self.root = root
        self.rows = read_json(root / "rows.json")
        phases = np.asarray([r["phase"] for r in self.rows])
        self.indices = {p: np.flatnonzero(phases == p) for p in ("base", "adaptation", "val", "test")}
        replay = np.random.default_rng(551).choice(self.indices["base"], 2000, replace=False)
        self.indices["adaptation"] = np.r_[self.indices["adaptation"], replay]
        self.refine = torch.from_numpy(phases == "adaptation").to(DEVICE)
        self.weights = torch.from_numpy(np.load(root / "weights.npy")).to(DEVICE)
        self.basis = torch.from_numpy(np.load(root / "basis.npy")).to(DEVICE).permute(0, 2, 1, 3, 4)
        self.basis = self.basis.reshape(3, 3, self.basis.shape[2], SIZE * SIZE).contiguous()
        self.sh = torch.from_numpy(np.load(root / "sh_basis.npy")).to(DEVICE)
        self.exposure = torch.empty(len(self.rows), device=DEVICE)
        self.support = np.load(root / "supports.npy")
        self.tokens = {0: np.arange((SIZE // 16)**2)}
        for i, valid in enumerate(self.support, 1):
            grid = valid.reshape(SIZE // 16, 16, SIZE // 16, 16).any(axis=(1, 3))
            self.tokens[i] = np.flatnonzero(grid.ravel())

    def linear(self, index, view):
        count = len(index)
        weights = self.weights[index].flatten(0, 1).transpose(1, 2).transpose(0, 1)
        image = weights.half() @ self.basis[view]
        return image.permute(1, 0, 2).reshape(count, 2, 3, SIZE, SIZE).float()

    @torch.inference_mode()
    def exposure_and_labels(self):
        for start in range(0, len(self.rows), 64):
            block = np.arange(start, min(start + 64, len(self.rows)))
            render = self.linear(block, 0)
            predicted = torch.quantile(render[:, 1, :, ::4, ::4].flatten(1), .995, dim=1)
            self.exposure[block] = .78 / predicted.clamp_min(.05)
        target = self.weights @ torch.as_tensor(RGB, device=DEVICE)
        return (target @ self.sh) * self.exposure[:, None, None]

    def render(self, index, view, mirror=None):
        rgb = (self.linear(index, view) * self.exposure[index, None, None, None, None]).clamp_(0, 1)
        rgb = torch.where(rgb <= .0031308, 12.92 * rgb, 1.055 * rgb.pow(1. / 2.4) - .055)
        if mirror is not None:
            rgb[mirror] = rgb[mirror].flip(-1)
        image = rgb.flatten(0, 1)
        mean = image.new_tensor([.485, .456, .406])[None, :, None, None]
        std = image.new_tensor([.229, .224, .225])[None, :, None, None]
        return (image - mean) / std


def frozen_backbone(weights):
    net = timm.create_model("vit_base_patch16_dinov3", num_classes=0, pretrained=False, img_size=SIZE)
    net.load_state_dict(load_file(weights), strict=True)
    return net.requires_grad_(False).cuda().eval()


def patch_features(network, image):
    return network.forward_features(image)[:, network.num_prefix_tokens:]


@torch.inference_mode()
def cache_views(root, dataset):
    weights = Path(snapshot_download(MODEL, revision=REVISION, local_files_only=True,
                                     allow_patterns=["model.safetensors"])) / "model.safetensors"
    spec = {"checkpoint": MODEL, "revision": REVISION, "sha256": file_hash(weights), "code": file_hash(__file__),
            "input": read_json(dataset.root / "provenance.json")["signature"],
            "native_grid": SIZE, "cache": "All portrait tokens and all eye patches containing measured RGB"}
    with product(root / "features", spec) as out:
        if out is None:
            return
        base = frozen_backbone(weights)
        for view, tiles in dataset.tokens.items():
            cache = np.lib.format.open_memmap(out / f"view-{view}.npy", "w+", dtype=np.float16,
                                              shape=(len(dataset.rows), 2, len(tiles), 768))
            for start in range(0, len(cache), 24):
                index = np.arange(start, min(start + 24, len(cache)))
                with torch.autocast(DEVICE, dtype=torch.bfloat16):
                    values = patch_features(base, dataset.render(index, view))[:, tiles]
                cache[index] = values.reshape(len(index), 2, len(tiles), 768).cpu().half().numpy()
                if start % 960 == 0 or start + len(index) == len(cache):
                    print(f"DINOv3 view {view}: {start+len(index)}/{len(cache)}, {len(tiles)} patch tokens", flush=True)
            cache.flush()


class Model(nn.Module):
    def __init__(self, scratch):
        super().__init__()
        self.head = LightingHead()
        self.image = None
        if scratch:
            self.image = timm.create_model("deit_tiny_patch16_224", num_classes=0, pretrained=False, img_size=SIZE,
                                           drop_path_rate=.1)
            self.image.set_grad_checkpointing(True)
            self.head.project = nn.Linear(192, 512)

    def forward(self, images, tiles):
        if self.image is not None:
            features = [patch_features(self.image, image)[:, keep] if keep is not None
                        else patch_features(self.image, image) for image, keep in zip(images, tiles, strict=True)]
        else:
            features = [img.flatten(0, 1) for img in images]
        return self.head(torch.cat(features, dim=1)).reshape(-1, 2, 9)


def input_batch(dataset, cache, mode, indices, mirror=None):
    views = MODES[mode]
    if cache is not None:
        return [torch.from_numpy(cache[view][indices]).to(DEVICE) for view in views], ()
    return [dataset.render(indices, view, mirror) for view in views], tuple(
        dataset.tokens[view] if mirror is None else None for view in views)


@torch.inference_mode()
def predict(model, dataset, cache, mode, index, micro):
    model.eval()
    results = []
    for i in range(0, len(index), micro):
        ids = index[i:i + micro]
        with torch.autocast(DEVICE, dtype=torch.bfloat16):
            results.append(model(*input_batch(dataset, cache, mode, ids)).cpu().numpy())
    return np.concatenate(results)


def train(root, dataset, targets, mode, regime, micro):
    directory = root / "runs" / regime / mode
    if (directory / "test-report.json").exists():
        return
    scratch = regime == "deit"
    phases = (("base", 300, .00025),) if scratch else PHASES
    if scratch:
        pool = np.unique(np.r_[dataset.indices["base"], dataset.indices["adaptation"]])
    cache = None if scratch else {i: np.load(root / "features" / f"view-{i}.npy", mmap_mode="r") for i in MODES[mode]}
    spec = {"regime": regime, "mode": mode, "image_size": SIZE, "batch": BATCH, "microbatch": micro,
            "phases": list([list(v) for v in phases]), "code": file_hash(__file__),
            "data": read_json(dataset.root / "provenance.json")["signature"],
            "targets": "nine luminance SH coefficients per photo, lowest four on adaptation-only rows",
            "scratch_recipe": "DeiT-Ti/16, AdamW, wd .05, 5-epoch warmup, cosine, paired horizontal flip"}
    lock(directory / "protocol.json", spec)
    torch.manual_seed(48)
    model = Model(scratch).cuda()
    latest = directory / "latest.pt"
    history, best = [], {}
    prior = None
    if latest.exists():
        prior = torch.load(latest, weights_only=True, map_location="cpu")
        model.load_state_dict(prior["model"])
        history, best = prior["history"], prior["best"]
    validation = dataset.indices["val"]
    for phase, epochs, lr in phases:
        done = sum(v["phase"] == phase for v in history)
        if done == epochs:
            continue
        ids = pool if scratch else dataset.indices[phase]
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=.05 if scratch else .01, fused=True)
        if done:
            opt.load_state_dict(prior["optimizer"])
        elif phase == "adaptation":
            ckpt = torch.load(directory / "best-base.pt", weights_only=True, map_location="cpu")
            model.load_state_dict(ckpt["model"])
        for epoch in range(done, epochs):
            start = monotonic()
            rng = np.random.default_rng([6809, epoch, int(phase == "adaptation")])
            ordered = rng.permutation(ids)
            if scratch:
                rate = ((epoch + 1) / 5 if epoch < 5 else .01 + .99 * (1 + np.cos(np.pi*(epoch-5)/(epochs-5)))/2)
                opt.param_groups[0]["lr"] = lr * rate
            model.train()
            for offset in range(0, len(ordered), BATCH):
                block = ordered[offset:offset + BATCH]
                opt.zero_grad(set_to_none=True)
                for i in range(0, len(block), micro):
                    group = block[i:i + micro]
                    flip = rng.random(len(group)) < .5 if scratch else None
                    truth = targets[group]
                    if flip is not None:
                        truth[flip] *= truth.new_tensor([1, -1, 1, 1, -1, 1, 1, -1, 1])
                    with torch.autocast(DEVICE, dtype=torch.bfloat16):
                        result = model(*input_batch(dataset, cache, mode, group, flip))
                    square = (result - truth).square()
                    loss = torch.where(dataset.refine[group], square[..., :4].mean((1, 2)), square.mean((1, 2)))
                    (loss.sum() / len(block)).backward()
                nn.utils.clip_grad_norm_(model.parameters(), 2.)
                opt.step()
            estimates = predict(model, dataset, cache, mode, validation, micro)
            score = float(np.mean((estimates - targets[validation].cpu().numpy()) ** 2))
            if not np.isfinite(score):
                raise ValueError("Non-finite lighting score")
            if score < best.get(phase, np.inf):
                best[phase] = score
                checkpoint(directory / f"best-{phase}.pt", {"model": model.state_dict(), "epoch": epoch + 1})
            history.append({"phase": phase, "epoch": epoch + 1, "validation_sh_mse": score,
                            "seconds": monotonic() - start})
            checkpoint(latest, {"model": model.state_dict(), "optimizer": opt.state_dict(), "history": history, "best": best})
            write_json(directory / "history.json", history)
            print(f"{regime}/{mode} {phase} {epoch+1}/{epochs} validation SH MSE {score:.6f}", flush=True)
    test = dataset.indices["test"]
    chosen = torch.load(directory / f"best-{phases[-1][0]}.pt", weights_only=True, map_location="cpu")
    model.load_state_dict(chosen["model"])
    inferred = predict(model, dataset, cache, mode, test, micro)
    reference = targets[test].cpu().numpy()
    found, zeros = lamp_estimate(inferred)
    actual, _ = lamp_estimate(reference)
    np.save(directory / "test-sh.npy", inferred)
    write_json(directory / "test-report.json", {"test_pairs": len(test), "people": 1,
                                                "sh_mse": float(np.mean((inferred - reference)**2)),
                                                "median_added_light_error_deg": float(np.median(angular(found, actual))),
                                                "zero_difference_count": zeros, "protocol": spec})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", type=Path, default=ROOT)
    parser.add_argument("--regime", choices=("frozen", "deit"), default="frozen")
    parser.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    parser.add_argument("--micro", type=int)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    with workspace_lock(args.root / f"{args.regime}-lock"):
        dataset = Dataset(args.root / "dataset")
        targets = dataset.exposure_and_labels()
        if args.regime == "frozen":
            cache_views(args.root, dataset)
        for mode in args.modes:
            train(args.root, dataset, targets, mode, args.regime, args.micro or (24 if args.regime == "frozen" else 8))


if __name__ == "__main__":
    main()
