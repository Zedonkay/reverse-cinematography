"""Command line for the complete experiment."""

import argparse
import json
from pathlib import Path

from . import scratch
from .evaluate import evaluate, plot, transfer
from .fixture import run as smoke
from .gallery import FILMS, gallery
from .ingest import becominglit, faceolat, import_portrait, render, stage
from .io import TB, workspace_lock, write_json
from .model import train
from .prepare import FixtureSplit, FrozenSplit, optics_pilot, prepare


def main():
    parser = argparse.ArgumentParser(prog="reverse-cinematography")
    commands = parser.add_subparsers(dest="command", required=True)
    definitions = {
        "stage": ("root", "spec"),
        "render": ("root", "study", "take"),
        "becominglit-manifest": ("config", "output"),
        "faceolat-manifest": ("config", "output"),
        "optics-pilot": ("root", "fit"),
        "import-portrait": ("root", "spec"),
        "prepare": ("root", "fit"),
        "train": ("root", "study", "run"),
        "evaluate": ("root", "study", "run", "metrics"),
        "transfer": ("root", "output", "metrics"),
        "plot": ("report", "output"),
        "scratch-stage": ("root", "take"),
        "scratch-train": ("root", "study", "run"),
        "scratch-evaluate": ("root", "study", "run"),
        "gallery-template": ("output",),
        "gallery": ("root", "roster", "output"),
        "smoke": ("root",),
    }
    options = {}
    for command, fields in definitions.items():
        sub = options[command] = commands.add_parser(command)
        for field in fields:
            sub.add_argument(field, type=Path)
    for command in ("stage", "render", "import-portrait", "prepare"):
        options[command].add_argument("--budget-bytes", type=int, default=TB)
    for command in ("train", "evaluate", "transfer", "gallery", "scratch-train", "scratch-evaluate"):
        options[command].add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    for command in ("transfer", "gallery"):
        options[command].add_argument("--run", type=Path)
    prep = options["prepare"]
    backend = prep.add_mutually_exclusive_group(required=True)
    backend.add_argument("--split-repo", type=Path)
    backend.add_argument("--fixture-baseline", action="store_true")
    prep.add_argument("--split-python")
    prep.add_argument("--ids", nargs="+")
    options["optics-pilot"].add_argument("--ids", nargs="+")
    prep.add_argument("--annotations", type=Path)
    prep.add_argument("--batch-size", type=int, default=16)
    options["train"].add_argument("--measured", action="store_true")
    options["train"].add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    options["train"].add_argument("--epochs", type=int, default=40)
    options["train"].add_argument("--batch-size", type=int, default=32)
    options["evaluate"].add_argument("--split", choices=("val", "test"), required=True)
    options["scratch-train"].add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    options["scratch-train"].add_argument("--epochs", type=int, default=30)
    options["scratch-train"].add_argument("--batch-size", type=int, default=64)
    options["gallery"].add_argument("--seed", type=int, default=0)
    options["gallery"].add_argument("--transfer-protocol", type=Path)
    a = parser.parse_args()
    if a.command in {"stage", "render", "import-portrait", "prepare", "optics-pilot", "smoke"}:
        with workspace_lock(a.root, ("stage", "rendered", "prepared", "training")):
            result = dispatch(a)
    elif a.command in {"train", "evaluate", "scratch-train", "scratch-evaluate"}:
        with workspace_lock(a.run):
            result = dispatch(a)
    elif a.command == "scratch-stage":
        with workspace_lock(a.root):
            result = dispatch(a)
    elif a.command in {"transfer", "gallery"}:
        with workspace_lock(a.output):
            result = dispatch(a)
    else:
        result = dispatch(a)
    print(json.dumps(result, indent=2, default=str))


def dispatch(a):
    if a.command == "stage":
        result = stage(a.spec, a.root, a.budget_bytes)
    elif a.command == "render":
        result = render(a.study, a.take, a.root, a.budget_bytes)
    elif a.command == "becominglit-manifest":
        result = becominglit(a.config, a.output)
    elif a.command == "faceolat-manifest":
        result = faceolat(a.config, a.output)
    elif a.command == "optics-pilot":
        result = optics_pilot(a.root, a.fit, a.ids)
    elif a.command == "import-portrait":
        result = import_portrait(a.spec, a.root, a.budget_bytes)
    elif a.command == "prepare":
        baseline = FixtureSplit() if a.fixture_baseline else FrozenSplit(a.split_repo, a.split_python)
        result = prepare(a.root, a.fit, baseline, a.ids, a.batch_size, a.budget_bytes, a.annotations)
    elif a.command == "train":
        result = train(a.root, a.study, a.run, a.seeds, a.epochs, a.batch_size, a.device, a.measured)
    elif a.command == "evaluate":
        report = evaluate(a.root, a.study, a.run, a.metrics, a.split, a.device)
        result = {key: report[key] for key in ("coverage", "paired_by_seed")}
    elif a.command == "transfer":
        report = transfer(a.root, a.output, a.metrics, a.run, a.device)
        result = {key: report[key] for key in ("alpha", "coverage", "by_room")}
    elif a.command == "plot":
        result = plot(a.report, a.output)
    elif a.command == "scratch-stage":
        result = scratch.stage_take(a.take, a.root)
    elif a.command == "scratch-train":
        result = scratch.train(a.root, a.study, a.run, a.seeds, a.epochs, a.batch_size, a.device)
    elif a.command == "scratch-evaluate":
        result = scratch.evaluate(a.root, a.study, a.run, a.device)
    elif a.command == "gallery-template":
        write_json(a.output, {film: {} for film in FILMS})
        result = a.output
    elif a.command == "gallery":
        result = gallery(a.root, a.roster, a.output, a.run, a.seed, a.device, a.transfer_protocol)
    else:
        result = smoke(a.root)
    return result


if __name__ == "__main__":
    main()
