"""Train image-to-light models with paired random initializations."""

import os
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F

from .ingest import SPLITS
from .io import file_hash, ident, product, read_json, signature, write_json
from .model import checkpoint, lock
from .sphere import angular


CONDITIONS = ("face-only", "eyes-only", "face-eyes")
FACE_SIZE = 96
EYE_SIZE = 48


def box(image, coords):
    x0, y0, x1, y1 = coords
    if not (0 <= x0 < x1 <= image.width and 0 <= y0 < y1 <= image.height):
        raise ValueError(f"Crop outside {image.size}: {coords}")
    return tuple(coords)


def stage_take(spec_path, root):
    """Compile aligned single-light images using fixed, native-pixel crop boxes."""
    spec = read_json(spec_path)
    name = ident(spec["take"])
    ident(spec["identity"])
    frames = spec["frames"]
    ids = [ident(frame["light"]) for frame in frames]
    directions = np.asarray([frame["direction"] for frame in frames], dtype=np.float32)
    if (not ids or len(set(ids)) != len(ids) or directions.shape != (len(ids), 3)
            or not np.isfinite(directions).all() or not np.allclose(np.linalg.norm(directions, axis=1), 1)):
        raise ValueError(f"Expected unique single lights with unit directions for {name}")
    paths = [Path(spec_path).parent / frame["image"] for frame in frames]
    dest = Path(root) / name
    inputs = {"spec": spec, "stage_code": file_hash(__file__), "images": [file_hash(path) for path in paths]}
    with product(dest, inputs) as temp:
        if temp is None:
            return dest
        eyes, faces = [], []
        for path in paths:
            with Image.open(path) as original:
                rgb = Image.fromarray(np.rot90(np.asarray(original.convert("RGB")), spec["rotation_ccw"]))
            eye_boxes = [box(rgb, coords) if coords is not None else None for coords in spec["eyes"]]
            if len(eye_boxes) != 2 or not any(eye_boxes):
                raise ValueError(f"Expected two eye slots and at least one observed eye for {name}")
            patches = [np.asarray(rgb.crop(bounds).resize((EYE_SIZE, EYE_SIZE), Image.Resampling.LANCZOS))
                       if bounds else np.zeros((EYE_SIZE, EYE_SIZE, 3), dtype=np.uint8) for bounds in eye_boxes]
            eyes.append(np.concatenate(patches, axis=-1))
            for bounds in filter(None, eye_boxes):
                rgb.paste((0, 0, 0), bounds)
            face = rgb.crop(box(rgb, spec["face"])).resize((FACE_SIZE, FACE_SIZE), Image.Resampling.LANCZOS)
            faces.append(np.asarray(face))
        np.savez(temp / "images.npz", face=np.asarray(faces), eyes=np.asarray(eyes), direction=directions)
        write_json(temp / "record.json", {key: spec[key] for key in ("take", "identity", "camera", "coordinates")}
                   | {"lights": ids, "archive_sha256": file_hash(temp / "images.npz")})
    return dest


class ScratchNet(nn.Module):
    def __init__(self):
        super().__init__()

        def encoder(channels, pool):
            return nn.Sequential(
                nn.Conv2d(channels, 24, 5, stride=2, padding=2), nn.GroupNorm(6, 24), nn.ReLU(),
                nn.Conv2d(24, 36, 3, stride=2, padding=1), nn.GroupNorm(6, 36), nn.ReLU(),
                nn.Conv2d(36, 48, 3, stride=2, padding=1), nn.GroupNorm(6, 48), nn.ReLU(),
                nn.AvgPool2d(pool), nn.Flatten(),
            )
        self.face = encoder(3, 3)
        self.eyes = encoder(6, 1)
        self.predict = nn.Sequential(nn.Linear(48 * (4 * 4 + 6 * 6), 128), nn.ReLU(), nn.Linear(128, 3))

    def forward(self, face, eyes, condition):
        if condition == "face-only":
            eyes = torch.zeros_like(eyes)
        elif condition == "eyes-only":
            face = torch.zeros_like(face)
        elif condition != "face-eyes":
            raise ValueError(f"Unknown scratch condition {condition}")
        return F.normalize(self.predict(torch.cat([self.face(face), self.eyes(eyes)], dim=1)), dim=1)


def roster(study_path):
    study = read_json(study_path)
    identities = [ident(person) for split in SPLITS for person in study["identities"][split]]
    if len(set(identities)) != len(identities) or any(not study["identities"][split] for split in SPLITS):
        raise ValueError("Expected nonempty, disjoint identity groups")
    if len(study["takes"]) != len(set(study["takes"])):
        raise ValueError("Duplicate take in the study roster")
    return study


def dataset(root, study, split):
    people = set(study["identities"][split])
    allowed = study.get("lights", {}).get(split)
    files, labels, data = {}, [], []
    for take in study["takes"]:
        path = Path(root) / ident(take)
        row = read_json(path / "record.json")
        if row["identity"] not in people:
            continue
        if row["take"] != take or row["coordinates"] != study["coordinates"]:
            raise ValueError(f"Take or directional coordinates disagree with the study: {take}")
        select = [index for index, light in enumerate(row["lights"]) if allowed is None or light in allowed]
        if not select:
            raise ValueError(f"No requested lights found in {take}")
        digest = file_hash(path / "images.npz")
        if digest != row["archive_sha256"]:
            raise ValueError(f"Image archive changed for {take}")
        files[take] = {"record": signature(row), "data": digest}
        with np.load(path / "images.npz", allow_pickle=False) as archive:
            data.append([archive[key][select] for key in ("face", "eyes", "direction")])
        labels.extend((row["identity"], take, row["lights"][index]) for index in select)
    if {person for person, _, _ in labels} != people:
        raise ValueError(f"Missing staged takes for some {split} identities")
    return [np.concatenate(tensors) for tensors in zip(*data)], labels, files


def batch(data, indices, device):
    face, eyes = (torch.from_numpy(value[indices]).to(device).permute(0, 3, 1, 2).float() / 255
                  for value in data[:2])
    return face, eyes, torch.from_numpy(data[2][indices]).to(device)


@torch.inference_mode()
def predict(net, data, condition, batch_size, device):
    net.eval()
    output = []
    for start in range(0, len(data[0]), batch_size):
        face, eyes, _ = batch(data, slice(start, start + batch_size), device)
        output.append(net(face, eyes, condition).cpu().numpy())
    return np.concatenate(output)


def direction_error(prediction, truth):
    error = np.full(len(truth), 180.)
    valid = np.linalg.norm(prediction, axis=1) > 1e-6
    error[valid] = angular(prediction[valid], truth[valid])
    return error


def train(root, study_path, run, seeds, epochs, batch_size, device):
    if not seeds or len(seeds) != len(set(seeds)) or min(seeds) < 0 or min(epochs, batch_size) < 1:
        raise ValueError("Use distinct nonnegative seeds and positive epochs and batch size")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(4)
    study = roster(study_path)
    training, _, train_files = dataset(root, study, "train")
    validation, _, val_files = dataset(root, study, "val")
    config = {"study": signature(study), "source": file_hash(__file__), "torch": str(torch.__version__),
              "train": train_files, "val": val_files, "device": device,
              "batch_size": batch_size, "epochs": epochs, "seeds": list(seeds)}
    lock(run / "training.json", config)
    results = {}
    for condition in CONDITIONS:
        for seed in seeds:
            torch.manual_seed(seed)
            net = ScratchNet().to(device)
            optimizer = torch.optim.AdamW(net.parameters(), lr=.001, weight_decay=.0001)
            name = f"{condition}-{seed}"
            path = run / f"{name}.pt"
            state = {"history": [], "best_error": float("inf")}
            if path.is_file():
                state = torch.load(path, map_location="cpu", weights_only=True)
                net.load_state_dict(state["last"])
                optimizer.load_state_dict(state["optimizer"])
            for epoch in range(len(state["history"]), epochs):
                net.train()
                order = np.random.default_rng([seed, epoch]).permutation(len(training[0]))
                for start in range(0, len(order), batch_size):
                    face, eyes, truth = batch(training, order[start:start + batch_size], device)
                    loss = (1 - (net(face, eyes, condition) * truth).sum(dim=1)).mean()
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    optimizer.step()
                prediction = predict(net, validation, condition, batch_size, device)
                error = float(direction_error(prediction, validation[2]).mean())
                state["history"].append(error)
                if error < state["best_error"]:
                    state.update(best_error=error, best_epoch=epoch + 1,
                                 best={key: value.detach().cpu().clone() for key, value in net.state_dict().items()})
                state.update(last=net.state_dict(), optimizer=optimizer.state_dict())
                checkpoint(path, state)
            results[name] = {"best_epoch": state["best_epoch"], "val_mean_deg": state["best_error"]}
    write_json(run / "validation.json", results)
    return results


def evaluate(root, study_path, run, device):
    study = roster(study_path)
    config = read_json(run / "training.json")
    if config["study"] != signature(study) or config["source"] != file_hash(__file__):
        raise ValueError("Scratch evaluation protocol differs from training")
    selection = read_json(run / "validation.json")
    data, labels, files = dataset(root, study, "test")
    lock(run / "test-protocol.json", {"study": signature(study), "test": files, "device": device,
                                     "heads": {name: file_hash(run / f"{name}.pt") for name in selection}})
    results = {}
    for condition in CONDITIONS:
        predictions = []
        for seed in config["seeds"]:
            name = f"{condition}-{seed}"
            state = torch.load(run / f"{name}.pt", map_location="cpu", weights_only=True)
            if (len(state["history"]) != config["epochs"] or selection[name]["best_epoch"] != state["best_epoch"]
                    or selection[name]["val_mean_deg"] != state["best_error"]):
                raise ValueError(f"Checkpoint differs from validation record: {name}")
            net = ScratchNet().to(device)
            net.load_state_dict(state["best"])
            prediction = predict(net, data, condition, config["batch_size"], device)
            predictions.append(direction_error(prediction, data[2]))
        errors = np.asarray(predictions)
        averaged = errors.mean(axis=0)
        results[condition] = {"mean_deg": float(averaged.mean()), "median_deg": float(np.median(averaged)),
                              "by_seed_deg": errors.mean(axis=1).tolist(),
                              "samples": [{"identity": person, "take": take, "light": light, "mean_deg": float(error)}
                                          for (person, take, light), error in zip(labels, averaged, strict=True)]}
    summary = {"coordinates": study["coordinates"], "identities": study["identities"]["test"],
               "samples": len(labels), "conditions": results}
    write_json(run / "test-report.json", summary)
    return {condition: {key: value for key, value in result.items() if key != "samples"}
            for condition, result in results.items()}
