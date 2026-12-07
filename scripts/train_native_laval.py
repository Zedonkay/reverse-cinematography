"""Compare Laval Indoor and Poly Haven training with native-resolution POLAR inputs."""

import argparse
import math
from pathlib import Path
import sys
from time import monotonic

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from reverse_cinematography.io import file_hash, product, read_json, workspace_lock, write_json
from reverse_cinematography.model import checkpoint, lock
from reverse_cinematography.scratch import direction_error
from scripts import lighting_modalities as lighting
from scripts.stage_native_laval import REFERENCE


EPOCHS = 20
BATCH = 80
SEEDS = (0, 1)
PATCH = 16
CONDITIONS = {
    "full": ("full",), "cornea": ("cornea",), "combined": ("full", "cornea"),
    "raw-eye": ("full", "cornea"), "shuffled-rays": ("full", "cornea"),
}


def aggregate_native_patches(pixels):
    """Average corresponding native patch coordinates before the linear patch projection."""
    pixels = pixels.permute(0, 3, 1, 2).float() / 255
    h, w = pixels.shape[-2:]
    if h != 1024 or w != 750:
        raise ValueError("Expected a complete upright 750 by 1024 POLAR raster")
    pad = (h - w) // 2
    pixels = F.pad(pixels, (pad, pad, 0, 0))
    mean = pixels.new_tensor([.485, .456, .406]).view(1, 3, 1, 1)
    std = pixels.new_tensor([.229, .224, .225]).view(1, 3, 1, 1)
    packed = F.pixel_unshuffle((pixels - mean) / std, PATCH)
    stride = h // PATCH // lighting.GRID
    return F.avg_pool2d(packed, stride).flatten(2).transpose(1, 2)


class NativePatchProjection(nn.Module):
    def __init__(self, patch_embed, dynamic):
        super().__init__()
        self.patch_embed = patch_embed
        self.grid_size = patch_embed.grid_size
        self.dynamic = dynamic

    def forward(self, pixels):
        if pixels.ndim != 3:
            return self.patch_embed(pixels)
        projection = self.patch_embed.proj
        tokens = self.patch_embed.norm(F.linear(pixels, projection.weight.flatten(1), projection.bias))
        if self.dynamic:
            tokens = tokens.reshape(len(tokens), *self.grid_size, tokens.shape[-1])
        return tokens


def native_encoder(weights=None):
    model = lighting.make_backbone("small", weights)
    model.patch_embed = NativePatchProjection(model.patch_embed, model.dynamic_img_size)
    return model.cuda()


def encode(encoder, values, modality):
    if modality == "full":
        return encoder.forward_features(values)[:, encoder.num_prefix_tokens:]
    return lighting.patches(encoder, values)


def modality_batch(data, name, indices, scratch):
    if not scratch or name == "full":
        return torch.from_numpy(data[name][indices]).to("cuda", dtype=torch.float32)
    return lighting.image_tensor(data[name], indices, name, "cuda")


class NativeEstimator(nn.Module):
    def __init__(self, scratch, output_size):
        super().__init__()
        self.head = lighting.SphericalEstimator(False, output_size, "small")
        self.encoder = native_encoder() if scratch else None

    def forward(self, data, modalities, indices):
        batch = {}
        for name in modalities:
            values = modality_batch(data, name, indices, self.encoder is not None)
            batch[name] = encode(self.encoder, values, name) if self.encoder is not None else values
        return self.head(batch)


def prepare_native_features(data, compact, fingerprint):
    with product(compact, {"code": file_hash(__file__), "native_data": fingerprint}) as output:
        if output is not None:
            with torch.inference_mode():
                raw = np.load(data / "full.npy", mmap_mode="r")
                shape = (len(raw), lighting.GRID**2, 3 * PATCH**2)
                blocks = np.lib.format.open_memmap(output / "full.npy", "w+", dtype=np.float16, shape=shape)
                for start in range(0, len(raw), 16):
                    stop = min(start + 16, len(raw))
                    pixels = torch.from_numpy(raw[start:stop].copy()).cuda()
                    blocks[start:stop] = aggregate_native_patches(pixels).to(torch.float16).cpu().numpy()
                blocks.flush()
                print(f"Pooled native patch inputs for {len(raw)} portraits", flush=True)
    return np.load(compact / "full.npy", mmap_mode="r")


def frozen_features(raw, directory, weights, fingerprints):
    settings = {"code": file_hash(__file__), "weights": file_hash(weights), "inputs": fingerprints}
    with product(directory, settings) as output:
        if output is not None:
            encoder = native_encoder(weights).eval()
            for name, array in raw.items():
                modality = "full" if name == "full" else "cornea"
                shape = (len(array), lighting.GRID**2, encoder.num_features)
                features = np.lib.format.open_memmap(output / f"{name}.npy", "w+", dtype=np.float16, shape=shape)
                with torch.inference_mode(), lighting.autocast("cuda"):
                    for start in range(0, len(array), 128):
                        stop = min(start + 128, len(array))
                        values = modality_batch({modality: array}, modality, slice(start, stop), True)
                        features[start:stop] = encode(encoder, values, modality).to(torch.float16).cpu().numpy()
                features.flush()
                print(f"Encoded frozen {name} features", flush=True)
    return {name: np.load(directory / f"{name}.npy", mmap_mode="r") for name in raw}


@torch.inference_mode()
def score(model, data, labels, indices, modalities, anchors):
    model.eval()
    predictions = []
    for start in range(0, len(indices), BATCH):
        idx = indices[start:start + BATCH]
        with lighting.autocast("cuda"):
            logits = model(data, modalities, idx)
        predictions.append(F.normalize(logits.softmax(dim=1) @ anchors, dim=1).cpu().numpy())
    return direction_error(np.concatenate(predictions), labels[indices].cpu().numpy())


def fit(model, data, labels, splits, modalities, anchors, seed, resume):
    rate = 5e-4 if model.encoder is not None else 3e-4
    optimizer = torch.optim.AdamW(model.parameters(), lr=rate, weight_decay=.02)
    steps = math.ceil(len(splits["train"]) / BATCH)
    targets = (32 * (labels @ anchors.T)).softmax(dim=1)
    best, weights, history = float("inf"), None, []
    if resume.is_file():
        previous = torch.load(resume, map_location="cpu", weights_only=True)
        model.load_state_dict(previous["model"])
        optimizer.load_state_dict(previous["optimizer"])
        best, weights, history = previous["best"], previous["weights"], previous["history"]
        del previous
    started = monotonic()
    for epoch in range(len(history), EPOCHS):
        model.train()
        order = np.random.default_rng([seed, epoch]).permutation(splits["train"])
        for step, start in enumerate(range(0, len(order), BATCH)):
            idx = order[start:start + BATCH]
            progress = ((epoch - 1) * steps + step) / ((EPOCHS - 1) * steps)
            scale = (step + 1) / steps if epoch == 0 else .1 + .9 * (1 + math.cos(math.pi * progress)) / 2
            optimizer.param_groups[0]["lr"] = rate * scale
            optimizer.zero_grad(set_to_none=True)
            with lighting.autocast("cuda"):
                logits = model(data, modalities, idx)
            estimate = F.normalize(logits.softmax(dim=1) @ anchors, dim=1)
            classification = -(targets[idx] * logits.log_softmax(dim=1)).sum(dim=1)
            cosine = (estimate * labels[idx]).sum(dim=1)
            (classification + 1 - cosine).mean().backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
        error = float(score(model, data, labels, splits["val"], modalities, anchors).mean())
        history.append(error)
        if error < best:
            best = error
            weights = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
        checkpoint(resume, {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                            "best": best, "weights": weights, "history": history})
        if epoch == 0 or (epoch + 1) % 5 == 0:
            print(f"{resume.stem}: epoch {epoch + 1}/{EPOCHS}, val {error:.2f}°, "
                  f"{monotonic() - started:.0f}s", flush=True)
    return {"weights": weights, "history": history, "best_epoch": int(np.argmin(history)) + 1}


def train(root):
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    data = root / "dataset"
    rows = read_json(data / "labels.json")
    cohort = {key: np.array(indices) for key, indices in read_json(data / "split.json").items()}
    if set(cohort) != {"laval", "poly-haven", "val", "test"} or len(cohort["laval"]) != len(cohort["poly-haven"]):
        raise ValueError("Expected matched training cohorts and a common validation and outdoor test")
    people = {key: {rows[i]["person"] for i in indices} for key, indices in cohort.items()}
    if people["laval"] != people["poly-haven"]:
        raise ValueError("Training cohorts must use the same people")
    holdouts = [people[name] for name in ("laval", "val", "test")]
    if len(set.union(*holdouts)) != sum(map(len, holdouts)):
        raise ValueError("Expected matched training people and disjoint validation and test subjects")
    envs = [{rows[i]["environment"] for i in indices} for indices in cohort.values()]
    if len(set.union(*envs)) != sum(map(len, envs)):
        raise ValueError("Environment crosses partitions")
    subject = [rows[i]["person"] for i in cohort["test"]]
    panorama = [rows[i]["environment"] for i in cohort["test"]]

    fingerprints = {name: file_hash(data / f"{name}.npy") for name in ("full", "cornea", "raw-eye", "shuffled-rays")}
    raw = {name: np.load(data / f"{name}.npy", mmap_mode="r") for name in ("cornea", "raw-eye", "shuffled-rays")}
    raw["full"] = prepare_native_features(data, root / "native-patches", fingerprints["full"])
    architecture, revision, _ = lighting.BACKBONES["small"]
    location = lighting.snapshot_download(f"timm/{architecture}.lvd1689m", revision=revision,
                                          allow_patterns=["model.safetensors"], local_files_only=True)
    weights = Path(location) / "model.safetensors"
    frozen = frozen_features(raw, root / "dinov3-features", weights, fingerprints)
    anchors = lighting.directions().cuda()
    labels = torch.tensor([row["direction"] for row in rows], dtype=torch.float32, device="cuda")
    runs = root / "runs"
    lock(runs / "protocol.json", {
        "code": file_hash(__file__), "split": file_hash(data / "split.json"), "labels": file_hash(data / "labels.json"),
        "inputs": fingerprints, "backbone": revision, "epochs": EPOCHS, "seeds": list(SEEDS), "batch": BATCH,
        "portrait_processing": "Native 16-pixel patches, fixed spatial pooling before the equivalent linear projection",
    })
    sys.path.insert(0, str(REFERENCE))
    from ambient_results import crossed_interval
    from summarize import summary

    scores = {source: {} for source in ("laval", "poly-haven")}
    for regime, inputs in (("frozen-dinov3", frozen), ("scratch", raw)):
        for source in scores:
            splits = {"train": cohort[source], "val": cohort["val"], "test": cohort["test"]}
            scores[source][regime] = {}
            for condition, modalities in CONDITIONS.items():
                eye = condition if condition in ("raw-eye", "shuffled-rays") else "cornea"
                arrays = {"full": inputs["full"], "cornea": inputs[eye]}
                errors = []
                for seed in SEEDS:
                    torch.manual_seed(seed)
                    model = NativeEstimator(regime == "scratch", len(anchors)).cuda()
                    path = runs / f"{source}-{regime}-{condition}-{seed}.pt"
                    resume = path.with_suffix(".resume")
                    if not path.exists():
                        checkpoint(path, fit(model, arrays, labels, splits, modalities, anchors, seed, resume))
                    resume.unlink(missing_ok=True)
                    saved = torch.load(path, map_location="cpu", weights_only=True)
                    model.load_state_dict(saved["weights"])
                    errors.append(score(model, arrays, labels, splits["test"], modalities, anchors).tolist())
                    del model, saved
                scores[source][regime][condition] = errors
                print(f"{source} {regime} {condition}: {summary(errors, subject)['error']:.2f}° test MAE",
                      flush=True)
                write_json(runs / "scores-in-progress.json", scores)

    comparison = {}
    for regime in ("frozen-dinov3", "scratch"):
        comparison[regime] = {}
        for condition in CONDITIONS:
            laval = scores["laval"][regime][condition]
            poly = scores["poly-haven"][regime][condition]
            comparison[regime][condition] = {
                "laval": summary(laval, subject), "poly_haven": summary(poly, subject),
                "laval_minus_poly_haven": crossed_interval(laval, poly, subject, panorama),
            }
    geometry = {}
    for source, regimes in scores.items():
        geometry[source] = {}
        for regime, cases in regimes.items():
            geometry[source][regime] = {
                condition: crossed_interval(cases["combined"], cases[condition], subject, panorama)
                for condition in ("full", "raw-eye", "shuffled-rays")
            }
    write_json(runs / "test.json", {"labels": [rows[i] for i in cohort["test"]], "scores": scores})
    write_json(root / "report.json", {
        "rows": {key: len(indices) for key, indices in cohort.items()},
        "people": {key: len(value) for key, value in people.items()},
        "comparison": comparison, "traced_minus_control": geometry,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    root = args.output.resolve()
    with workspace_lock(root):
        train(root)


if __name__ == "__main__":
    main()
