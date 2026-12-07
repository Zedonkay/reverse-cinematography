"""Train the same lighting head on frozen DINOv2 portrait features."""

import argparse
import os
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from reverse_cinematography.io import file_hash, read_json, workspace_lock, write_json
from reverse_cinematography.model import checkpoint, lock
from reverse_cinematography.ray_learning import CONDITIONS, DirectionNet
from scripts import ray_training_probe as probe


REPO = "facebook/dinov2-small"
REVISION = "ed25f3a31f01632728cabb09d1542f84ab7b0056"


class SpatialDino(nn.Module):
    """Keep the global token and a 2-by-2 summary of signed spatial evidence."""

    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder

    @torch.no_grad()
    def forward(self, images):
        images = F.interpolate(images, size=(112, 112), mode="bilinear", align_corners=False, antialias=True)
        tokens = self.encoder(pixel_values=images).last_hidden_state
        patches = tokens[:, 1:].transpose(1, 2).reshape(len(images), -1, 8, 8)
        quadrants = F.avg_pool2d(patches, 4).flatten(1)
        return torch.cat((tokens[:, 0], quadrants), dim=1)


def build(encoder, seed, device):
    torch.manual_seed(seed)
    model = DirectionNet("scratch")
    model.face = SpatialDino(encoder)
    model.face_projection[0] = nn.Linear(5 * encoder.config.hidden_size, 96)
    model.frozen = True
    return model.to(device)


def run(data, output, settings, epochs, seed_count, device):
    from huggingface_hub import snapshot_download
    from transformers import AutoModel

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(4)
    weights = Path(snapshot_download(REPO, revision=REVISION, allow_patterns=["config.json", "model.safetensors"]))
    encoder = AutoModel.from_pretrained(weights, attn_implementation="eager").to(device).eval().requires_grad_(False)
    labels = read_json(data / "labels.json")
    roster = data / "identity-splits.json"
    people = read_json(roster) if roster.is_file() else None
    face = np.load(data / "face.npy", mmap_mode="r")
    target = np.asarray([row["direction"] for row in labels], dtype=np.float32)
    seeds = list(range(seed_count))
    protocol = {"encoder": REPO, "revision": REVISION, "weights": file_hash(weights / "model.safetensors"),
                "code": file_hash(__file__), "training": file_hash(probe.__file__),
                "data": {p.name: file_hash(p) for p in sorted(data.glob("*"))}, "epoch_limit": epochs,
                "batch_size": 64, "settings": settings, "seeds": seeds, "device": device}
    lock(output / "protocol.json", protocol)
    for setting in settings:
        directory = output / setting
        identities, splits = probe.split(labels, setting, people)
        lock(directory / "split.json", {"people": identities, "indices": {k: v.tolist() for k, v in splits.items()}})
        for condition in CONDITIONS:
            eyes = None if condition == "face-only" else np.load(data / f"{condition}.npy", mmap_mode="r")
            for seed in seeds:
                path = directory / f"{condition}-{seed}.pt"
                if path.exists():
                    continue
                model = build(encoder, seed, device)
                result = probe.train_model(model, face, eyes, target, splits, epochs, 64, seed, device)
                result["weights"] = {key: value for key, value in result["weights"].items() if not key.startswith("face.")}
                checkpoint(path, result)
                print(setting, condition, seed, result["best_epoch"], flush=True)
        lock(directory / "held-out-protocol.json", {p.name: file_hash(p) for p in sorted(directory.glob("*.pt"))})
        scores = {}
        for condition in CONDITIONS:
            scores[condition] = {}
            for resolution, suffix in (("native", ""), ("half", "-half")):
                eyes = None if condition == "face-only" else np.load(data / f"{condition}{suffix}.npy", mmap_mode="r")
                errors = []
                for seed in seeds:
                    model = build(encoder, seed, device)
                    state = torch.load(directory / f"{condition}-{seed}.pt", map_location="cpu", weights_only=True)
                    full_state = model.state_dict()
                    full_state.update(state["weights"])
                    model.load_state_dict(full_state)
                    errors.append(probe.predict(model, face, eyes, target, splits["test"], 64, device).tolist())
                scores[condition][resolution] = errors
        write_json(directory / "test.json", {"labels": [labels[i] for i in splits["test"]], "scores": {"DINOv2": scores}})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--settings", choices=probe.SETTINGS, nargs="+", default=list(probe.SETTINGS[:2]))
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--seed-count", type=int, default=3)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    with workspace_lock(args.output):
        run(args.data, args.output, args.settings, args.epochs, args.seed_count, args.device)


if __name__ == "__main__":
    main()
