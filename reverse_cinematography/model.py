"""Matched map heads, development-only selection, and epoch-level restart."""

from pathlib import Path
import os

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .ingest import SPLITS, partition
from .io import atomic_file, file_hash, manifest, read_json, signature, write_json
from .sphere import AREA, RGB, normalize

CONDITIONS = ("face-only", "face-cornea", "cornea-only")


def cohort(root, study_path, splits):
    study = read_json(study_path)
    study_sig = signature(study)
    identities, setups = partition(study)
    expected = {f"{person}--{setup_id}": (person, setup_id, spec, split)
                for person, split in identities.items() if split in splits
                for setup_id, (setup_split, spec) in setups.items() if split == setup_split}
    all_rows = manifest(Path(root) / "prepared")
    rows = []
    for row in all_rows:
        if row["dataset"] in {"film", "split-measured"}:
            continue
        if row["id"] not in expected:
            if row["split"] in splits:
                raise ValueError(f"Unexpected portrait in the requested cohort: {row['id']}")
            continue
        if row.get("study") != study_sig:
            raise ValueError(f"Prepared portrait {row['id']} was rendered under a different study")
        person, setup_id, spec, split = expected.pop(row["id"])
        if (row["identity"], row["setup"], row["family"], row["origin"], row["split"]) != (
                person, setup_id, spec["family"], spec.get("origin", spec["family"]), split):
            raise ValueError(f"Prepared manifest disagrees with locked split for {row['id']}")
        rows.append(row)
    if expected:
        raise ValueError(f"Prepare all planned portraits first. Missing {len(expected)}, including {next(iter(expected))}")
    if not rows:
        raise ValueError("No samples in the requested cohort")
    for field in ("fit_protocol", "baseline_protocol", "dataset"):
        if len({row[field] for row in rows}) != 1:
            raise ValueError(f"Mixed {field} within the paired cohort")
    return rows



def measured_cohort(root, study_path, splits):
    """Room-disjoint standalone adaptation when no light-stage cohort is usable."""
    rooms = read_json(study_path)["rooms"]
    roster = {}
    for split in SPLITS:
        if not rooms[split]:
            raise ValueError("Measured room adaptation needs train, validation, and test rooms")
        for room in rooms[split]:
            if room in roster:
                raise ValueError(f"Room crosses splits: {room}")
            roster[room] = split
    rows = []
    for row in manifest(Path(root) / "prepared"):
        if row["dataset"] != "split-measured":
            continue
        room, split = row["room"], row["split"]
        if roster.get(room) != split:
            raise ValueError(f"Measured portrait {row['id']} disagrees with the room roster")
        if split in splits:
            rows.append(row)
    missing = {room for room, split in roster.items() if split in splits} - {row["room"] for row in rows}
    if missing:
        raise ValueError(f"No prepared portraits in planned rooms: {', '.join(sorted(missing))}")
    if len({(row["fit_protocol"], row["baseline_protocol"]) for row in rows}) != 1:
        raise ValueError("Mixed fit or baseline protocols within the paired cohort")
    return rows


def eligible(row):
    return row["eye"] is not None and not row.get("baseline_failure")


def observe(row):
    with np.load(row["path"] / "maps.npz", allow_pickle=False) as data:
        return {key: np.asarray(value, dtype=np.float32) for key, value in data.items()}


def block(input_channels, output_channels):
    return nn.Sequential(
        nn.Conv2d(input_channels, output_channels, 3, padding=1), nn.GroupNorm(8, output_channels), nn.ReLU(),
        nn.Conv2d(output_channels, output_channels, 3, padding=1), nn.GroupNorm(8, output_channels), nn.ReLU())


class UNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.low = block(7, 32)
        self.middle = block(32, 64)
        self.deep = block(64, 128)
        self.up_middle = block(128 + 64, 64)
        self.up_low = block(64 + 32, 32)
        self.output = nn.Conv2d(32, 3, 1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)
        self.register_buffer("area", torch.tensor(AREA.copy(), dtype=torch.float32))
        self.register_buffer("rgb", torch.tensor(RGB).reshape(1, 3, 1, 1))

    @staticmethod
    def up(value, skip):
        return torch.cat([F.interpolate(value, size=skip.shape[-2:], mode="nearest"),
                          skip], dim=1)

    def normalize(self, image):
        mean = ((image * self.rgb).sum(dim=1) * self.area).sum(dim=(1, 2)) / self.area.sum()
        return image / torch.where(mean > 0, mean, 1)[:, None, None, None]

    def forward(self, inputs, base):
        low = self.low(inputs)
        middle = self.middle(F.max_pool2d(low, 2))
        deep = self.deep(F.max_pool2d(middle, 2))
        decoded = self.up_middle(self.up(deep, middle))
        residual = self.output(self.up_low(self.up(decoded, low)))
        prediction = torch.expm1((torch.log1p(base) + residual).clamp(0, 15))
        return self.normalize(prediction)

    def loss(self, prediction, target):
        error = (torch.log1p(prediction) - torch.log1p(target)).abs().mean(dim=1)
        return ((error * self.area).sum(dim=(1, 2)) / self.area.sum()).mean()


def inputs(obs, condition):
    face = normalize(obs["face"])
    mask = obs["valid"][..., None]
    cornea = obs["cornea"] * mask
    if condition == "cornea-only":
        face = np.zeros_like(face)
        base = np.ones_like(face)
    elif condition == "face-only":
        cornea = np.zeros_like(cornea)
        mask = np.zeros_like(mask)
        base = face
    else:
        base = face
    return (np.moveaxis(np.concatenate([face, cornea, mask], axis=-1), -1, 0).astype(np.float32),
            np.moveaxis(base, -1, 0).astype(np.float32))


def lock(path, spec):
    if path.exists():
        if read_json(path) != spec:
            raise ValueError(f"Inputs changed for {path}. Use a new run directory.")
    else:
        write_json(path, spec)


def checkpoint(path, value):
    with atomic_file(path) as temp:
        with temp.open("wb") as file:
            torch.save(value, file)


def tensor_batch(batch, condition, device):
    pairs = [inputs(obs, condition) for obs in batch]
    x, base = (torch.from_numpy(np.stack(value)).to(device) for value in zip(*pairs))
    y = torch.from_numpy(np.stack([np.moveaxis(normalize(obs["target"]), -1, 0) for obs in batch]))
    return x, base, y.to(device)


def train_one(train_set, val_set, condition, seed, config, path, device):
    torch.manual_seed(seed)
    model = UNet().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
    epochs, batch_size = config["epochs"], config["batch_size"]
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    state = {"epoch": 0, "best_loss": float("inf"), "best_epoch": 0, "history": []}
    if path.exists():
        state = torch.load(path, map_location="cpu", weights_only=True)
        model.load_state_dict(state["weights"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
    for epoch in range(state["epoch"], epochs):
        if epoch - state["best_epoch"] >= 8:
            break
        model.train()
        order = np.random.default_rng([seed, epoch]).permutation(len(train_set))
        for offset in range(0, len(order), batch_size):
            batch = [train_set[index] for index in order[offset:offset + batch_size]]
            x, base, y = tensor_batch(batch, condition, device)
            optimizer.zero_grad(set_to_none=True)
            loss = model.loss(model(x, base), y)
            loss.backward()
            optimizer.step()
        scheduler.step()
        model.eval()
        total = 0.
        with torch.inference_mode():
            for offset in range(0, len(val_set), batch_size):
                batch = val_set[offset:offset + batch_size]
                x, base, y = tensor_batch(batch, condition, device)
                total += model.loss(model(x, base), y).item() * len(batch)
        loss = total / len(val_set)
        if not np.isfinite(loss):
            raise ValueError("Validation loss is nonfinite")
        state["epoch"] = epoch + 1
        state["history"].append(loss)
        if loss < state["best_loss"]:
            state["best_loss"] = loss
            state["best_epoch"] = epoch + 1
            state["best_weights"] = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        state.update(weights=model.state_dict(), optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict())
        checkpoint(path, state)
    return {"best_epoch": state["best_epoch"], "val_loss": state["best_loss"], "history": state["history"]}


def train(root, study_path, run, seeds=(0, 1, 2), epochs=40, batch_size=32, device="cpu", measured=False):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    if not (1 <= epochs <= 40 and batch_size >= 1 and seeds and min(seeds) >= 0 and len(seeds) == len(set(seeds))):
        raise ValueError("Expected 1–40 epochs, a positive batch size and distinct nonnegative seeds")
    run = Path(run)
    load_cohort = measured_cohort if measured else cohort
    rows = load_cohort(root, study_path, ("train", "val"))
    config = {"study": signature(read_json(study_path)), "mode": "measured" if measured else "olat", "seeds": list(seeds), "epochs": epochs,
              "batch_size": batch_size, "device": device, "torch": str(torch.__version__),
              "fit_protocol": rows[0]["fit_protocol"], "baseline_protocol": rows[0]["baseline_protocol"],
              "development": {row["id"]: read_json(row["path"] / "provenance.json")["signature"] for row in rows}}
    data = {split: [observe(row) for row in rows if eligible(row) and row["split"] == split]
            for split in ("train", "val")}
    if not all(data.values()):
        raise ValueError("Train and validation both need portraits with usable eyes")
    lock(run / "training.json", config)
    results = {}
    for seed in seeds:
        for condition in CONDITIONS:
            name = f"{condition}-{seed}"
            results[name] = train_one(data["train"], data["val"], condition, seed, config,
                                      run / (name + ".pt"), device)
    write_json(run / "validation.json", results)
    return results


def load_heads(run, device):
    run = Path(run)
    config = read_json(run / "training.json")
    read_json(run / "validation.json")
    heads, hashes = {}, {}
    for seed in config["seeds"]:
        for condition in CONDITIONS:
            name = f"{condition}-{seed}"
            path = run / (name + ".pt")
            state = torch.load(path, map_location="cpu", weights_only=True)
            head = UNet().to(device)
            head.load_state_dict(state["best_weights"])
            heads[(condition, seed)] = head.eval()
            hashes[name] = file_hash(path)
    return config, heads, hashes


@torch.inference_mode()
def infer(head, obs, condition, device):
    x, base = [torch.from_numpy(value[None]).to(device) for value in inputs(obs, condition)]
    return np.moveaxis(head(x, base)[0].cpu().numpy(), 0, -1)
