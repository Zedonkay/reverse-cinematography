"""Stage and learn from isolated LightYourFace disk-light renders."""

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
from tarfile import open as open_tar

import numpy as np
from PIL import Image
import torch

from reverse_cinematography.io import file_hash, product, read_json, workspace_lock, write_json
from reverse_cinematography.model import checkpoint, lock
from reverse_cinematography.ray_learning import FACE_SIZE
from reverse_cinematography.scratch import direction_error
from scripts import ray_training_probe as probe


def resize_component(payload):
    with Image.open(BytesIO(payload)) as image:
        face = image.convert("L").resize((FACE_SIZE, FACE_SIZE), Image.Resampling.BOX)
        return face.tobytes()


def stage(archive, output, workers=1):
    with product(output, {"archive": file_hash(archive), "stage": file_hash(__file__)}) as temporary:
        if temporary is None:
            return
        names, metadata = [], {}
        pending = deque()
        with (open_tar(archive, "r|gz", bufsize=2**20) as source,
              (temporary / "face.uint8").open("wb") as pixels,
              ThreadPoolExecutor(max_workers=workers) as pool):
            for member in source:
                if member.name == "metadata.jsonl":
                    for line in source.extractfile(member):
                        row = json.loads(line)
                        params = row["light_params"]
                        vector = np.asarray([params["lamp_offset_x"], params["lamp_offset_y"], params["plane_distance_px"]])
                        if not np.isfinite(vector).all() or vector[2] <= 0:
                            raise ValueError(f"Invalid labeled lamp for {row['component']}")
                        metadata[row["component"]] = {"source": f"{row['source_dataset']}/{row['source_id']}",
                                                       "direction": (vector / np.linalg.norm(vector)).tolist()}
                elif member.isfile() and member.name.endswith(("_cool.png", "_warm.png", "_white.png")):
                    pending.append(pool.submit(resize_component, source.extractfile(member).read()))
                    if len(pending) >= 2 * workers:
                        pixels.write(pending.popleft().result())
                    names.append(member.name)
            while pending:
                pixels.write(pending.popleft().result())
        if len(set(names)) != len(names) or set(names) != set(metadata) or not names:
            raise ValueError("Released component images and lamp annotations must match one to one")
        write_json(temporary / "labels.json", [metadata[name] for name in names])


def source_split(labels):
    buckets = {"train": [], "val": [], "test": []}
    for index, row in enumerate(labels):
        bucket = sha256(row["source"].encode()).digest()[0] % 10
        name = "test" if bucket == 0 else "val" if bucket == 1 else "train"
        buckets[name].append(index)
    return {name: np.asarray(indices) for name, indices in buckets.items()}


def run(data, output, epochs, device):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(4)
    labels = read_json(data / "labels.json")
    target = np.asarray([row["direction"] for row in labels], dtype=np.float32)
    gray = np.memmap(data / "face.uint8", mode="r", shape=(len(labels), FACE_SIZE, FACE_SIZE), dtype=np.uint8)
    face = np.broadcast_to(gray[..., None], (*gray.shape, 3))
    splits = source_split(labels)
    protocol = {"data": file_hash(data / "face.uint8"), "labels": file_hash(data / "labels.json"),
                "training": file_hash(probe.__file__), "entrypoint": file_hash(__file__), "batch_size": 128,
                "device": device, "epoch_limit": epochs, "seed": 0}
    lock(output / "protocol.json", protocol)
    lock(output / "split.json", {name: indices.tolist() for name, indices in splits.items()})
    cpu_checkpoint = output / "scratch-face.pt"
    model = probe.build_model("scratch").to(device)
    if not cpu_checkpoint.is_file():
        torch.manual_seed(0)
        model = probe.build_model("scratch").to(device)
        trained = probe.train_model(model, face, None, target, splits, epochs, 128, 0, device)
        checkpoint(cpu_checkpoint, trained)
    state = torch.load(cpu_checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state["weights"])
    held_out = splits["test"]
    predictions = probe.predict(model, face, None, target, held_out, 128, device)
    mean = target[splits["train"]].mean(axis=0)
    prior = np.broadcast_to(mean / np.linalg.norm(mean), (held_out.size, 3))
    prior_error = direction_error(prior, target[held_out])
    sources = np.array([labels[i]["source"] for i in held_out])
    group = lambda x: float(np.mean([x[sources == source].mean() for source in np.unique(sources)]))
    write_json(output / "test.json", {"frames": {name: len(indices) for name, indices in splits.items()},
                                      "sources": {name: len({labels[i]["source"] for i in indices})
                                                  for name, indices in splits.items()},
                                      "best_epoch": state["best_epoch"], "prior_deg": group(prior_error),
                                      "scratch_deg": group(predictions), "checkpoint": file_hash(cpu_checkpoint)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    staging = commands.add_parser("stage")
    training = commands.add_parser("run")
    staging.add_argument("archive", type=Path)
    staging.add_argument("--workers", type=int, default=1)
    training.add_argument("data", type=Path)
    for command in (staging, training):
        command.add_argument("output", type=Path)
    training.add_argument("--epochs", type=int, default=12)
    training.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    if args.command == "stage":
        if args.workers < 1:
            staging.error("workers must be positive")
        stage(args.archive, args.output, args.workers)
    else:
        with workspace_lock(args.output):
            run(args.data, args.output, args.epochs, args.device)


if __name__ == "__main__":
    main()
