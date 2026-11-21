"""Tiny deterministic portraits for a CPU integration run."""

from pathlib import Path

import numpy as np

from .gallery import FILMS
from .io import write_json
from .sphere import xyz


def create(root):
    root = Path(root)
    source = root / "fixture-inputs"
    source.mkdir(parents=True, exist_ok=True)
    geometry = {}
    for name, azimuth, elevation in (
        ("left", -38, 0), ("right", 34, 3), ("high", -1, 30),
        ("wide1", -1.4, -2.8), ("wide2", 1.4, -2.8), ("wide3", -1.4, 2.8), ("wide4", 1.4, 2.8),
    ):
        geometry[name] = xyz(np.radians(azimuth), np.radians(elevation))
    eye_x, eye_y, radius = 61, 40, 17
    y, x = np.mgrid[:82, :122]
    dx, dy = x - eye_x, eye_y - y
    iris = dx**2 + dy**2 <= radius**2
    theta = np.arange(40) * 2 * np.pi / 40
    box = [40, 19, 83, 62]
    markings = {
        "box": box,
        "limbus": np.stack([21 + radius * np.cos(theta), 21 + radius * np.sin(theta)], axis=-1).tolist(),
        "visible": np.stack([21 + radius * np.cos(theta), 21 + radius * np.sin(theta)], axis=-1).tolist(),
    }
    second = {"box": [0, 12, 32, 44]}
    splits = {"train": ["person-a", "person-b"], "val": ["person-c"], "test": ["person-d", "person-e"]}
    family = {split: [f"{split}-single", f"{split}-multi"] for split in splits}
    setups = []
    arrangements = [("left", "right"), ("right", "high"), ("high", "left")]
    for (split, families), (key, fill) in zip(family.items(), arrangements):
        broad = [{"wide1": [1, 1, 1], "wide2": [1, 1, 1], "wide3": [1, 1, 1], "wide4": [1, 1, 1]}]
        setups.extend([
            {"id": f"{split}-hard", "family": families[0], "groups": [{key: [1, 1, 1]}]},
            {"id": f"{split}-wide", "family": families[0], "groups": broad},
            {"id": f"{split}-mixed", "family": families[1], "groups": [{key: [1, 1, 1]}, {fill: [.28, .28, .28]}]},
        ])
    # The same wide arrangement must remain in the same split. Offset the
    # development families by using different basis weights and lights.
    setups[1]["groups"] = [{"left": [1, 1, 1], "wide1": [.3, .3, .3]}]
    setups[4]["groups"] = [{"right": [1, 1, 1], "wide2": [.4, .4, .4]}]
    study = {"identities": splits, "families": family, "setups": setups,
             "appearance": {"exposure": .8, "tone": "reinhard"}, "face_max_side": 94}
    write_json(source / "study.json", study)
    write_json(source / "fit.json", {"backend": "manual"})
    write_json(source / "metrics.json", {"smoothing_deg": 3, "match_deg": 17})
    write_json(source / "gallery.json", {film: {} for film in FILMS})
    for index, person in enumerate(name for people in splits.values() for name in people):
        folder = source / person
        folder.mkdir(exist_ok=True)
        lights = []
        for name, direction in geometry.items():
            # A frontal sphere gives an independent approximate glint placement.
            half = direction + [0, 0, 1]
            half /= np.linalg.norm(half)
            cx, cy = half[:2] * (7.8 / 5.5) * radius
            glint = np.exp(-((dx - cx)**2 + (dy - cy)**2) / 6) * iris
            face = np.exp(-((x - 62 - 16 * direction[0])**2 + (y - 42 + 8 * direction[1])**2) / 1600)
            rgb = (.025 + .11 * face * ~iris + .03 * index + 1.4 * glint)[..., None]
            path = name + ".npy"
            frame = (rgb * [1, .8, .7]).astype(np.float32)
            if not (folder / path).exists():
                np.save(folder / path, frame)
            lights.append({"id": name, "frame": path, "direction": direction.tolist(),
                           "incident_rgb": [1, 1, 1], "capture_gain": 1})
        # Exercise a predeclared unusable eye cohort without dropping a test identity upstream.
        eyes = {"camera-right": markings, "camera-left": second} if index != 4 else {"camera-left": second}
        write_json(folder / "take.json", {
            "dataset": "fixture", "identity": person, "take": person + "-neutral", "transfer": "linear",
            "camera": {"id": "front", "K": [[630, 0, eye_x], [0, 630, eye_y], [0, 0, 1]]},
            "eyes": eyes, "lights": lights,
        })
    return source


def run(root):
    import torch

    from .evaluate import evaluate
    from .ingest import render
    from .model import train
    from .prepare import FixtureSplit, prepare

    root = Path(root)
    source = create(root)
    torch.set_num_threads(2)
    for take in sorted(source.glob("*/take.json")):
        render(source / "study.json", take, root)
    prepare(root, source / "fit.json", FixtureSplit())
    training = root / "training"
    train(root, source / "study.json", training, seeds=[0], epochs=2, batch_size=2)
    evaluate(root, source / "study.json", training, source / "metrics.json", "val", "cpu")
    report = evaluate(root, source / "study.json", training, source / "metrics.json", "test", "cpu")
    return {"fixture": str(root), "coverage": report["coverage"], "paired_by_seed": report["paired_by_seed"]}
