"""Recalibrate source presence on development images after changing the eye pose."""

import argparse
from pathlib import Path

import numpy as np
import torch

from reverse_cinematography.io import read_json, write_json
from scripts import corneal_source_sweep as sweep
from scripts import corneal_fill_distillation as eye_model
from scripts.corneal_source_scale_compare import at_false_alarm_rate
from scripts.corneal_source_scale_train import Batches, LayoutEstimator


@torch.inference_mode()
def predictions(model, features, rays, indices, batch, directions, distances):
    pieces = []
    for start in range(0, len(indices), batch):
        ids = indices[start:start + batch]
        inputs = features(ids)
        inputs["rays"] = torch.as_tensor(rays[ids], dtype=torch.float32, device="cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pieces.append([x.cpu().numpy() for x in model(inputs)])
    key, fill, confidence, width = (np.concatenate(parts) for parts in zip(*pieces, strict=True))
    return np.column_stack((sweep.local_centroids(key, directions, distances),
                            sweep.local_centroids(fill, directions, distances), confidence, width))


def fixed_metrics(values, cutoff, rows):
    score = sweep.score_trials(values, cutoff, rows)
    joint = [s["matched"] == 2 for r, s in zip(rows, score, strict=True) if r["ratio"]]
    alarms = [s["second_reported"] for r, s in zip(rows, score, strict=True) if r["ratio"] == 0]
    return {"cutoff": cutoff, "joint_recovery": float(np.mean(joint)), "false_alarm_rate": float(np.mean(alarms))}


def run(source, staged, output, fold, distillation):
    checkpoint = (source / "fill-distillation" / f"fold-{fold}" if distillation
                  else source / "runs" / f"fold-{fold}" / "seed-0")
    original = source / "trials" / f"fold-{fold}"
    spec = read_json(checkpoint / "test-report.json")["protocol"]
    trial = staged / "shared-pose" / "trials" / f"fold-{fold}"
    personal = staged / "personal-pose" / "trials" / f"fold-{fold}"
    rows = read_json(trial / "rows.json")
    if rows != read_json(personal / "rows.json"):
        raise ValueError("Both calibrations must use identical cohort rows")
    directions = np.asarray(read_json(trial / "provenance.json")["inputs"]["directions"])
    distances, _ = sweep.angular_grid(directions)
    parts = sweep.folds_parts(rows)
    scopes = {split: [rows[i] for i in parts[split]] for split in ("val", "test")}
    maps = {name: np.load(folder / "rays.npy", mmap_mode="r") for name, folder in (
        ("original", original), ("shared pose, matched pixels", trial), ("personal pose, matched pixels", personal))}
    features = None if distillation else Batches(original, rows, ("portrait",), "cuda")
    comparisons = {}
    modes = eye_model.MODES if distillation else ("portrait-rays", "rays")
    for mode in modes:
        state = torch.load(checkpoint / f"best-{mode}.pt", weights_only=True, map_location="cpu")
        if distillation:
            model = eye_model.FillNet(directions, distances).cuda()
            original_cutoff = state["cutoff"]
        else:
            model = LayoutEstimator(mode, directions).cuda()
            if model.has_photo:
                model.photo_encoder.to(memory_format=torch.channels_last)
            original_cutoff = state["validation"]["cutoff"]
        model.load_state_dict(state["state"])
        model.eval()
        comparisons[mode] = {}
        for name, rays in maps.items():
            values = {}
            for split in ("val", "test"):
                if distillation:
                    observations = torch.as_tensor(rays[parts[split]], device="cuda")
                    values[split] = eye_model.evaluate(model, observations, np.arange(len(observations)),
                                                      directions, distances, spec["batch"])
                else:
                    values[split] = predictions(model, features, rays, parts[split], spec["batch"], directions, distances)
            cutoff = sweep.rule_on_validation(values["val"], scopes["val"])
            comparisons[mode][name] = {"development_selected_cutoff": fixed_metrics(values["test"], cutoff, scopes["test"]),
                                        "original_cutoff": fixed_metrics(values["test"], original_cutoff, scopes["test"]),
                                        "at_matched_test_fpr": at_false_alarm_rate(values["test"], scopes["test"])}
    write_json(output, {"fold": fold, "validation_trials": len(scopes["val"]), "test_trials": len(scopes["test"]),
                        "results": comparisons})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("staged", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--fold", type=int, choices=range(1, 6), default=1)
    parser.add_argument("--distillation", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("high")
    run(args.source, args.staged, args.output, args.fold, args.distillation)


if __name__ == "__main__":
    main()
