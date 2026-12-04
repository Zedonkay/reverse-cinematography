"""Train and score matched corneal representation and pretraining controls."""

import argparse
from collections import defaultdict
from hashlib import sha256
from io import BytesIO
import os
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image
import torch

from reverse_cinematography import ray_learning as rl
from reverse_cinematography.io import file_hash, product, read_json, signature, workspace_lock, write_json
from reverse_cinematography.model import checkpoint, lock
from reverse_cinematography.scratch import direction_error
from reverse_cinematography.sphere import xyz
from scripts.yale_glint_expanded import REJECTED_CAPTURE, frames
from scripts.yale_glint_pilot import FOCAL_OVER_WIDTH


SETTINGS = ("held-out-people", "held-out-people-and-lamps", "held-out-people-and-expression")
DEFAULT_REGIMES = (*rl.REGIMES, "finetuned-pretrained")
REGIMES = (*DEFAULT_REGIMES, "finetuned-synthetic")


def encoded(image, eyes, ratio, key):
    width, height = image.size
    focal = ratio * width
    k = np.array([[focal, 0, (width - 1) / 2], [0, focal, (height - 1) / 2], [0, 0, 1.]])
    projectors = [rl.projector(iris, k, image.size) for iris in eyes]
    seed = int(signature(key)[:16], 16)
    inputs = [rl.inputs(image, projectors, eyes, np.random.default_rng(seed), reduction) for reduction in (1, 2)]
    return [inputs[0][0], *inputs[0][1:], *inputs[1][1:]]


def stage(archive_path, anchors_path, output):
    inputs = {"data": file_hash(archive_path), "anchors": file_hash(anchors_path), "entrypoint": file_hash(__file__),
              "geometry": file_hash(rl.__file__)}
    with product(output, inputs) as temp:
        if temp is None:
            return
        anchors = read_json(anchors_path)
        fields = ("face", *rl.CONDITIONS[1:], *(f"{name}-half" for name in rl.CONDITIONS[1:]))
        images = defaultdict(list)
        labels = []
        with ZipFile(archive_path) as archive:
            for person, az, el, name in frames(archive):
                if person not in anchors or (az, el) == (0, 0) or (person, az, el) in REJECTED_CAPTURE:
                    continue
                with Image.open(BytesIO(archive.read(name))) as image:
                    values = encoded(image, anchors[person], FOCAL_OVER_WIDTH, [person, az, el])
                for field, array in zip(fields, values, strict=True):
                    images[field].append(array)
                # Yale's azimuth sign is opposite to image-right in the bench convention.
                labels.append({"person": person, "az": az, "el": el, "direction": xyz(*np.radians([-az, el])).tolist()})
        for field, arrays in images.items():
            np.save(temp / f"{field}.npy", np.stack(arrays))
        write_json(temp / "labels.json", labels)


def split(labels, setting, people):
    identities = {row["person"] for row in labels}
    polar = people is not None
    if people is None:
        ordered = sorted(identities, key=lambda person: sha256(f"ray-study/{person}".encode()).digest())
        people = {"test": ordered[:8], "val": ordered[8:14], "train": ordered[14:]}
    roster = [person for group in people.values() for person in group]
    if set(people) != {"train", "val", "test"} or set(roster) != identities or len(roster) != len(identities):
        raise ValueError("Splits must assign each identity exactly once to train, val or test")
    if setting == "held-out-people-and-expression" and not polar:
        raise ValueError("The expression holdout needs the staged POLAR dataset")
    assignment = {person: name for name, group in people.items() for person in group}
    samples = {name: [] for name in people}
    for index, row in enumerate(labels):
        bucket = assignment[row["person"]]
        condition = bucket
        if setting == "held-out-people-and-expression":
            condition = {"05": "val", "07": "test"}.get(row["expression"], "train")
        elif setting == "held-out-people-and-lamps":
            if polar:
                # Hold out continuous elevation bands on the ring light stage, including all azimuths.
                condition = "test" if row["el"] in (15, 30) else "val" if row["el"] == -15 else "train"
            else:
                magnitude = abs(row["az"])
                condition = "test" if 35 <= magnitude <= 60 else "val" if 25 <= magnitude <= 30 else "train"
        if condition == bucket:
            samples[bucket].append(index)
    if not all(samples.values()):
        raise ValueError(f"Empty portrait split for {setting}")
    return people, {key: np.array(value) for key, value in samples.items()}


def batch(face, eyes, target, indices, device):
    face_batch = (torch.from_numpy(face[indices]).to(device).permute(0, 3, 1, 2).float().div_(255)
                  if face is not None else None)
    eye_batch = (torch.from_numpy(eyes[indices]).to(device).permute(0, 3, 1, 2).float().div_(255)
                 if eyes is not None else torch.zeros((len(indices), 6, rl.GRID, rl.GRID), device=device))
    return face_batch, eye_batch, torch.from_numpy(target[indices]).to(device)


@torch.inference_mode()
def predict(model, face, eyes, target, indices, batch_size, device):
    model.eval()
    results = []
    for start in range(0, len(indices), batch_size):
        images, eye, _ = batch(face, eyes, target, indices[start:start + batch_size], device)
        results.append(model(images, eye).cpu().numpy())
    return direction_error(np.concatenate(results), target[indices])


def train_model(model, face, eyes, target, splits, epochs, batch_size, seed, device):
    optim = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=.0007, weight_decay=.0001)
    best, state, history = float("inf"), None, []
    for epoch in range(epochs):
        model.train()
        indices = np.random.default_rng([seed, epoch]).permutation(splits["train"])
        for start in range(0, len(indices), batch_size):
            images, eye, truth = batch(face, eyes, target, indices[start:start + batch_size], device)
            loss = (1 - (model(images, eye) * truth).sum(dim=1)).mean()
            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()
        val_loss = float(predict(model, face, eyes, target, splits["val"], batch_size, device).mean())
        history.append(val_loss)
        if val_loss < best:
            best = val_loss
            state = {"best_epoch": epoch + 1,
                     "weights": {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}}
    return {**state, "history": history}


def build_model(regime, auxiliary_weights=None):
    if regime == "finetuned-synthetic":
        model = rl.DirectionNet("scratch")
        model.face.load_state_dict(auxiliary_weights)
        return model
    if regime != "finetuned-pretrained":
        return rl.DirectionNet(regime)
    model = rl.DirectionNet("frozen-pretrained")
    model.face.requires_grad_(True)
    model.frozen = False
    return model


def run(data, output, epochs, batch_size, seeds, device, settings, regimes, auxiliary_checkpoint):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(4)
    labels = read_json(data / "labels.json")
    roster = data / "identity-splits.json"
    people = read_json(roster) if roster.is_file() else None
    face = np.load(data / "face.npy", mmap_mode="r")
    target = np.asarray([row["direction"] for row in labels], dtype=np.float32)
    protocol = {"weights": "torchvision ResNet18_Weights.IMAGENET1K_V1", "entrypoint": file_hash(__file__),
                "geometry_model": file_hash(rl.__file__), "data": {p.name: file_hash(p) for p in sorted(data.glob("*"))},
                "torch": str(torch.__version__), "epochs": epochs, "batch_size": batch_size,
                "seeds": seeds, "device": device, "settings": settings, "regimes": regimes}
    auxiliary_weights = None
    if auxiliary_checkpoint is not None:
        protocol["auxiliary_checkpoint"] = file_hash(auxiliary_checkpoint)
        state = torch.load(auxiliary_checkpoint, map_location="cpu", weights_only=True)
        auxiliary_weights = {key.removeprefix("face."): value for key, value in state["weights"].items()
                             if key.startswith("face.")}
    lock(output / "protocol.json", protocol)
    for setting in settings:
        directory = output / setting
        identities, splits = split(labels, setting, people)
        lock(directory / "split.json", {"people": identities, "indices": {key: value.tolist() for key, value in splits.items()}})
        conditions = {name: None if name == "face-only" else np.load(data / f"{name}.npy", mmap_mode="r")
                      for name in rl.CONDITIONS}
        # Select every checkpoint on validation before evaluating held-out data.
        for regime in regimes:
            for condition, eyes in conditions.items():
                for seed in seeds:
                    path = directory / f"{regime}-{condition}-{seed}.pt"
                    if path.exists():
                        continue
                    torch.manual_seed(seed)
                    model = build_model(regime, auxiliary_weights).to(device)
                    result = train_model(model, face, eyes, target, splits, epochs, batch_size, seed, device)
                    checkpoint(path, result)
                    print(setting, regime, condition, seed, result["best_epoch"], flush=True)
        lock(directory / "held-out-protocol.json", {p.name: file_hash(p) for p in sorted(directory.glob("*.pt"))})
        scores = {}
        for regime in regimes:
            scores[regime] = {}
            for condition, eyes in conditions.items():
                half = None if eyes is None else np.load(data / f"{condition}-half.npy", mmap_mode="r")
                results = defaultdict(list)
                for seed in seeds:
                    model = build_model(regime, auxiliary_weights).to(device)
                    state = torch.load(directory / f"{regime}-{condition}-{seed}.pt", map_location="cpu", weights_only=True)
                    model.load_state_dict(state["weights"])
                    for stage_name, data_array in (("native", eyes), ("half", half)):
                        results[stage_name].append(predict(model, face, data_array, target, splits["test"], batch_size, device))
                scores[regime][condition] = {name: np.asarray(values).tolist() for name, values in results.items()}
        write_json(directory / "test.json", {"labels": [labels[i] for i in splits["test"]], "scores": scores})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    staging = commands.add_parser("stage")
    for value in ("archive", "anchors", "output"):
        staging.add_argument(value, type=Path)
    training = commands.add_parser("run")
    for value in ("data", "output"):
        training.add_argument(value, type=Path)
    training.add_argument("--epochs", type=int, default=18)
    training.add_argument("--batch-size", type=int, default=64)
    training.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    training.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    training.add_argument("--settings", choices=SETTINGS, nargs="+", default=list(SETTINGS[:2]))
    training.add_argument("--regimes", choices=REGIMES, nargs="+", default=list(DEFAULT_REGIMES))
    training.add_argument("--auxiliary-checkpoint", type=Path)
    args = parser.parse_args()
    if args.action == "stage":
        stage(args.archive, args.anchors, args.output)
    else:
        if ("finetuned-synthetic" in args.regimes) != (args.auxiliary_checkpoint is not None):
            training.error("The finetuned-synthetic regime requires --auxiliary-checkpoint")
        with workspace_lock(args.output):
            run(args.data, args.output, args.epochs, args.batch_size, args.seeds, args.device, args.settings,
                args.regimes, args.auxiliary_checkpoint)


if __name__ == "__main__":
    main()
