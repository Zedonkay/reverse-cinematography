"""Rank two matched lighting layouts from masked face and/or eye evidence."""

import argparse
from pathlib import Path
from time import monotonic

import numpy as np
from scipy.sparse import csr_matrix
import torch
from torch import nn
from torch.nn import functional as F

from reverse_cinematography.io import file_hash, product, read_json, workspace_lock, write_json
from reverse_cinematography.model import checkpoint, lock
from reverse_cinematography.sphere import xyz
from scripts.cornea_tasks_data import rng
from scripts.cornea_tasks_study import paired_bootstrap
from scripts.lighting_ambiguity_trials import LEVELS, VIEWS


MODES = ("face", "raw", "ray", "face+raw", "face+ray", "face+shuffle")
SEEDS = (0, 1)
GRID = 16
BATCH = 64


class CandidateRanker(nn.Module):
    def __init__(self, mode, lamps, face_features):
        super().__init__()
        self.face = None
        self.eye = None
        if mode.startswith("face"):
            self.face = nn.Sequential(nn.LayerNorm(face_features), nn.Linear(face_features, 24), nn.GELU(),
                                      nn.Flatten(), nn.Linear(64*24, 64), nn.GELU())
            self.photometry = nn.Sequential(nn.Linear(3*GRID**2, 64), nn.GELU(), nn.Linear(64, 64))
        if mode != "face":
            self.eye = nn.Sequential(
                nn.Conv2d(6, 24, 5, stride=2, padding=2), nn.GroupNorm(6, 24), nn.GELU(),
                nn.Conv2d(24, 32, 3, stride=2, padding=1), nn.GroupNorm(8, 32), nn.GELU(),
                nn.Conv2d(32, 32, 3, stride=2, padding=1), nn.GroupNorm(8, 32), nn.GELU(),
                nn.Flatten(), nn.Linear(32*4*4, 64), nn.GELU(),
            )
        width = 64 * (int(self.face is not None) + int(self.eye is not None))
        self.evidence = nn.Sequential(nn.Linear(width, 64), nn.LayerNorm(64), nn.GELU())
        self.hypothesis = nn.Sequential(nn.Linear(lamps, 64), nn.LayerNorm(64), nn.GELU())
        self.rank = nn.Sequential(nn.Linear(192, 96), nn.GELU(), nn.Linear(96, 1))

    def forward(self, values):
        images = []
        if self.face is not None:
            features = self.face(values["face"].flatten(0, 1))
            shading = self.photometry(values["shading"].flatten(0, 1))
            images.append(features + shading)
        if self.eye is not None:
            images.append(self.eye(values["eyes"].flatten(0, 1)))
        image = self.evidence(torch.cat(images, 1)).reshape(-1, 2, 1, 64)
        # Same scorer for either candidate and either observed image.
        lamps = self.hypothesis(values["candidates"])[:, None]
        interaction = image * lamps
        combined = torch.cat((image.expand_as(interaction), lamps.expand_as(interaction), interaction), dim=-1)
        score = self.rank(combined).squeeze(-1)
        return (score[:, :, 0] - score[:, :, 1]).float()


def stage_photometry(face_basis, destination, people):
    settings = {"code": file_hash(__file__), "basis": file_hash(face_basis / "provenance.json"), "grid": GRID}
    with product(destination, settings) as out:
        if out is None:
            return
        for person in people:
            mask = np.load(face_basis / f"{person}-mask.npy")
            y, x = np.nonzero(mask)
            h, w = mask.shape
            cell = (y*GRID//h)*GRID + x*GRID//w
            count = np.bincount(cell, minlength=GRID**2)
            operator = csr_matrix((1./count[cell].astype(np.float32), (cell, np.arange(len(cell)))),
                                  shape=(GRID**2, len(cell)))
            rgb = np.load(face_basis / f"{person}-rgb.npy").astype(np.float32)
            values = rgb.transpose(1, 0, 2).reshape(len(cell), -1)
            response = (operator @ values).reshape(GRID**2, len(rgb), 3).transpose(1, 0, 2)
            np.save(out / f"{person}.npy", response)


def shading_inputs(folder, rows, bases):
    radiance = np.load(folder / "radiance.npy")
    result = np.zeros((len(rows), 2, GRID**2*3), dtype=np.float32)
    for person in sorted({row["person"] for row in rows}):
        ids = np.flatnonzero([row["person"] == person for row in rows])
        basis = np.load(bases / f"{person}.npy")
        result[ids] = np.einsum("nklc,lpc->nkpc", radiance[ids], basis, optimize=True).reshape(len(ids), 2, -1)
    return result


def batch_inputs(tensors, mode, indexes, view="native"):
    values = {"candidates": tensors["candidates"][indexes]}
    if mode.startswith("face"):
        values["face"] = tensors["face"][indexes]
        values["shading"] = tensors["shading"][indexes]
    if mode != "face":
        values["eyes"] = tensors[f"{mode.split('+')[-1]}-{view}"][indexes]
    return values


def amp():
    return torch.autocast("cuda", dtype=torch.bfloat16)


@torch.inference_mode()
def score(model, tensors, mode, indices, view):
    model.eval()
    output = []
    for ids in np.array_split(indices, max(1, (len(indices) + BATCH-1)//BATCH)):
        with amp():
            output.append(model(batch_inputs(tensors, mode, ids, view)).cpu().numpy())
    logits = np.concatenate(output)
    signed = logits * np.array([1, -1])
    accuracy = ((signed > 0).astype(np.float32) + .5*(signed == 0)).mean(axis=1)
    return accuracy, logits


def fit(tensors, mode, split, seed, epochs):
    torch.manual_seed(seed)
    model = CandidateRanker(mode, tensors["candidates"].shape[-1], tensors["face"].shape[-1]).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.015)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=.0001)
    answer = torch.tensor([1., 0.], device="cuda")
    best_loss, best, history = float("inf"), None, []
    for epoch in range(epochs):
        model.train()
        order = rng("ambiguity-fit", seed, epoch).permutation(split["train"])
        for begin in range(0, len(order), BATCH):
            ids = order[begin:begin+BATCH]
            with amp():
                logits = model(batch_inputs(tensors, mode, ids))
            loss = F.binary_cross_entropy_with_logits(logits, answer.expand_as(logits))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.)
            optimizer.step()
        schedule.step()
        _, logits = score(model, tensors, mode, split["val"], "native")
        margins = logits * np.array([1, -1])
        loss = np.logaddexp(0, -margins).mean()
        history.append(float(loss))
        if loss < best_loss:
            best_loss = loss
            best = {name: tensor.cpu().clone() for name, tensor in model.state_dict().items()}
    if best is None:
        raise ValueError(f"Nonfinite validation losses for {mode}")
    return {"weights": best, "validation_losses": history}


def run_fold(root, fold, folder, out, epochs, directions):
    rows = read_json(folder / "rows.json")
    split = {part: np.flatnonzero([row["split"] == part for row in rows]) for part in ("train", "val", "test")}
    for field in ("person", "family", "scene"):
        groups = [{rows[i][field] for i in ids} for ids in split.values()]
        if len(set.union(*groups)) != sum(map(len, groups)):
            raise ValueError(f"Fold {fold} has overlapping {field}")
    queries = np.load(folder / "layouts.npy")
    kernel = np.exp((directions @ directions.T-1)/np.deg2rad(8)**2).astype(np.float32)
    np.testing.assert_allclose(queries.sum(axis=-1), 1., atol=1e-6)
    names = ["face", "shuffle-native", *[f"{mode}-{view}" for mode in ("raw", "ray") for view in VIEWS]]
    tensors = {name: torch.from_numpy(np.load(folder / f"{name}.npy")).cuda() for name in names}
    tensors["candidates"] = torch.from_numpy(queries @ kernel).cuda()
    tensors["shading"] = torch.from_numpy(shading_inputs(folder, rows, root / "face-pooling")).cuda()
    for name in names[1:]:
        # The image tensors are low radiance and local high-pass terms plus valid sample masks.
        tensors[name] = tensors[name].float()
    optical = np.load(folder / "optical.npy")[split["test"]] * np.array([1, -1])
    predictions = {"native": {"physical rays": ((optical>0)+.5*(optical==0)).mean(axis=1).tolist()}}
    for mode in MODES:
        started = monotonic()
        candidate = CandidateRanker(mode, tensors["candidates"].shape[-1], tensors["face"].shape[-1]).cuda()
        scores = {}
        views = VIEWS if mode in ("raw", "ray", "face+raw", "face+ray") else ("native",)
        for seed in SEEDS:
            path = out / f"{mode}-{seed}.pt"
            if not path.is_file():
                checkpoint(path, fit(tensors, mode, split, seed, epochs))
            state = torch.load(path, map_location="cpu", weights_only=True)
            candidate.load_state_dict(state["weights"])
            for view in views:
                scores.setdefault(view, []).append(score(candidate, tensors, mode, split["test"], view)[0])
        for view, values in scores.items():
            predictions.setdefault(view, {})[mode] = np.mean(values, axis=0).tolist()
        print(f"Fold {fold} {mode}: {np.mean(scores['native']):.1%} ({monotonic()-started:.0f}s)", flush=True)
    write_json(out / "held-out.json", {
        "pairs": [{"fold": fold, "index": int(i), **rows[i]} for i in split["test"]],
        "validation_face_rms": [rows[i]["native_face_rms"] for i in split["val"] if rows[i]["level"]=="face-matched"],
        "scores": predictions,
    })


def summarize(runs):
    payload = [read_json(runs / f"fold-{fold}" / "held-out.json") for fold in range(1, 6)]
    rows = [pair for fold in payload for pair in fold["pairs"]]
    if len({(row["fold"], row["index"]) for row in rows}) != len(rows):
        raise ValueError("Duplicate held-out samples")
    values = {view: {mode: np.concatenate([fold["scores"][view][mode] for fold in payload])
                     for mode in payload[0]["scores"][view]} for view in VIEWS}
    for view in VIEWS[1:]:
        values[view]["face"] = values["native"]["face"]
    lens = np.asarray([row["native_face_rms"] for row in rows])
    levels = np.asarray([row["level"] for row in rows])
    support = np.asarray([row["within_eye_support"] for row in rows])
    thresholds = np.quantile(sum([fold["validation_face_rms"] for fold in payload], []), [1/3, 2/3])
    matches = levels == "face-matched"
    partitions = {
        "by_design": {level: levels == level for level in LEVELS},
        "face_matched_by_similarity": {"most similar": matches & (lens <= thresholds[0]),
                                      "middle": matches & (lens > thresholds[0]) & (lens <= thresholds[1]),
                                      "least similar": matches & (lens > thresholds[1])},
        "face_matched_by_support": {"low": matches & (support < .65), "high": matches & (support >= .65)},
    }
    result = {"held_out_pairs": len(rows), "people": len({row["person"] for row in rows}),
              "families": len({row["family"] for row in rows}), "panoramas": len({row["scene"] for row in rows}),
              "face_similarity_thresholds": thresholds.tolist(), "results": {}}
    for group, settings in partitions.items():
        output = result["results"][group] = {}
        for name, include in settings.items():
            if not np.any(include):
                continue
            subset = [dict(person=row["person"], environment=str(row["family"])) for row, use in zip(rows, include) if use]
            summary = output[name] = {"pairs": len(subset), "median_face_rms": float(np.median(lens[include])),
                                     "median_eye_support": float(np.median(support[include])), "views": {}}
            for view, modes in values.items():
                comparisons = {}
                for first, second in (("face+raw", "face"), ("face+ray", "face"), ("face+ray", "face+raw"),
                                      ("face+shuffle", "face")):
                    if first in modes:
                        comparisons[f"{first} vs {second}"] = paired_bootstrap(
                            (modes[first]-modes[second])[include], subset, 12)
                summary["views"][view] = {"accuracy": {mode: float(np.mean(x[include])) for mode, x in modes.items()},
                                          "paired": comparisons}
    write_json(runs / "report.json", result)
    for name, row in result["results"]["by_design"].items():
        print(name, row["pairs"], row["median_face_rms"], row["views"]["native"]["accuracy"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--epochs", type=int, default=20)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("epochs must be positive")
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    root = args.output.resolve()
    with workspace_lock(root):
        protocol = read_json(root / "protocol.json")
        basis = root / "face-basis"
        stage_photometry(basis, root / "face-pooling", sorted(read_json(basis / "subjects.json")))
        directions = xyz(*np.deg2rad(np.asarray(protocol["lamp_degrees"]).T))
        runs = root / "runs"
        lock(runs / "study.json", {"code": file_hash(__file__), "trials": file_hash(root / "protocol.json"),
                                  "eyes": list(VIEWS), "modes": list(MODES), "seeds": list(SEEDS), "epochs": args.epochs})
        for fold in range(1, 6):
            out = runs / f"fold-{fold}"
            out.mkdir(exist_ok=True)
            if not (out / "held-out.json").is_file():
                run_fold(root, fold, root / f"fold-{fold}", out, args.epochs, directions)
        summarize(runs)


if __name__ == "__main__":
    main()
