"""Fit monotone portrait/optical fusion and test it on held-out layout decisions."""

import argparse
from itertools import groupby
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
import torch

from reverse_cinematography.io import read_json, write_json
from reverse_cinematography.sphere import xyz
from scripts import cornea_tasks_data as eyes
from scripts.corneal_source_report import crossed_interval
from scripts.lighting_ambiguity_expanded import NativeRanker, predict
from scripts.lighting_ambiguity_expanded_data import populate_eyes
from scripts.lighting_ambiguity_physics import accuracy, template_kernel
from scripts.paper_scale_lightmatch_data import sh_basis
from scripts.polar_calibration_audit import robust_rotation, target, trace


SH_MATCH_TOLERANCE = 2.e-6


def learned_weights(features):
    signed = features.reshape(-1, features.shape[-1]) * np.tile([1., -1.], len(features))[:, None]

    def objective(coefficients):
        margin = signed @ coefficients
        loss = np.logaddexp(0, -margin).mean() + .01 * np.dot(coefficients, coefficients)
        gradient = -(signed.T @ np.exp(-np.logaddexp(0, margin))) / len(margin) + .02 * coefficients
        return loss, gradient

    result = minimize(objective, np.ones(features.shape[-1]), jac=True,
                      bounds=[(0, None)] * features.shape[-1], method="L-BFGS-B")
    if not result.success:
        raise ValueError(f"Fusion fit failed: {result.message}")
    return result.x


def cue_difference(queries, directions):
    broad = queries @ sh_basis(directions)
    return np.linalg.norm(broad[:, 0] - broad[:, 1], axis=1) / np.linalg.norm(broad, axis=2).sum(1).clip(1.e-7)


def outdoor_rays(root, protocol, directions, fold, rows, scenes):
    roster = protocol["folds"][fold - 1]
    reference = root / f"fold-{fold}"
    trial = np.load(reference / "layouts.npy", mmap_mode="r")
    layouts = {r["family"]: trial[i] for i, r in enumerate(read_json(reference / "rows.json"))
               if r["level"] == "face-matched" and r["split"] == "test"}
    available = [protocol["lamp_names"][i] for i in roster["val"]["families"] + roster["test"]["families"]]
    geometry = read_json(eyes.GEOMETRY)
    glints = read_json(eyes.GLINTS)
    rays, valid = trace(glints, geometry, "limbus")
    use = valid & np.asarray([r["person"] in roster["train"]["people"] and r["lamp"] not in available for r in glints])
    registration = robust_rotation(rays[use], target(glints)[use])
    queries, radiance = [], []
    for environment, group in groupby(rows, key=lambda r: r["environment"]):
        rng = eyes.rng("native-outdoor-pair", environment)
        ambient = scenes[environment]
        for _person, pictures in groupby(group, key=lambda r: r["person"]):
            for row, family in zip(pictures, rng.choice(sorted(layouts), 2, replace=False), strict=True):
                if row["family"] != family:
                    raise ValueError("Outdoor comparison order changed")
                strength = float(rng.uniform(.85, 2.15))
                exposure = .82 / (float(ambient.sum(axis=0).max()) + strength)
                layout = layouts[family]
                queries.append(layout)
                radiance.append((ambient + strength * layout[..., None]) * exposure)
    queries, radiance = np.asarray(queries), np.asarray(radiance, dtype=np.float32)
    generated = {f"{method}-{view}": np.empty((len(rows), 2, 6, eyes.GRID, eyes.GRID), dtype=np.float16)
                 for method in ("raw", "ray") for view in ("native", "quarter", "occluded")}
    generated["shuffle-native"] = np.empty_like(generated["raw-native"])
    margin = np.empty((len(rows), 2), dtype=np.float32)
    for person in roster["test"]["people"]:
        ids = np.flatnonzero([r["person"] == person for r in rows])
        if len(ids):
            populate_eyes(rows, ids, queries, radiance, geometry, registration, directions, generated, margin)
    return queries, margin


@torch.inference_mode()
def evaluate_fold(root, fold, directions, kernel, protocol, scenes):
    folder = root / "expanded" / "data" / f"fold-{fold}"
    weights = root / "expanded" / "runs" / f"fold-{fold}" / "imagenet-face.pt"
    model = NativeRanker("face", len(kernel), "imagenet").cuda().to(memory_format=torch.channels_last)
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True)["weights"])
    optical = np.load(folder / "optical.npy", mmap_mode="r")
    layouts = np.load(folder / "layouts.npy", mmap_mode="r")
    face = np.load(folder / "face.npy", mmap_mode="r")
    rows = read_json(folder / "rows.json")
    cases = {}
    for split in ("val", "test"):
        ids = np.flatnonzero([r["split"] == split for r in rows])
        variables = {"face": torch.from_numpy(face[ids]).cuda(), "candidates": torch.from_numpy(layouts[ids] @ kernel).cuda()}
        logits = predict(model, variables, "face", torch.arange(len(ids), device="cuda"))
        cases[split] = ([{**rows[i], "environment": str(rows[i]["scene"])} for i in ids],
                        np.stack((logits, optical[ids]), axis=-1), cue_difference(layouts[ids], directions))
    outdoor = root / "outdoor-native" / "evaluation" / f"fold-{fold}"
    external_rows = read_json(outdoor / "rows.json")
    queries, scores = outdoor_rays(root, protocol, directions, fold, external_rows, scenes)
    with np.load(outdoor / "native-inputs.npz") as data:
        np.testing.assert_allclose(queries @ kernel, data["candidates"], atol=2.e-6)
        variables = {name: torch.from_numpy(data[name]).cuda() for name in ("face", "candidates")}
    logits = predict(model, variables, "face", torch.arange(len(external_rows), device="cuda"))
    cases["outdoor"] = (external_rows, np.stack((logits, scores), axis=-1), cue_difference(queries, directions))
    return cases


def run(root, output):
    protocol = read_json(root / "protocol.json")
    directions = xyz(*np.deg2rad(np.asarray(protocol["lamp_degrees"]).T))
    kernel = template_kernel(directions, directions, 8)
    scenes = {r["member"]: np.asarray(r["weights"], dtype=np.float32)
              for r in read_json(root / "outdoor-native" / "panoramas" / "scenes.json")}
    collected = {"test": [], "outdoor": []}
    for fold in range(1, 6):
        cases = evaluate_fold(root, fold, directions, kernel, protocol, scenes)
        _, validation, difference = cases["val"]
        scaling = np.sqrt((validation**2).mean(axis=(0, 1))).clip(1.e-6)
        typical = float(np.median(difference[difference > 1.e-4]))

        def context(features, distances):
            weight = np.exp(-distances / max(typical, 1.e-5))[:, None, None]
            return np.concatenate((features * weight, features * (1 - weight)), axis=-1)

        fit = learned_weights(validation / scaling)
        fit_context = learned_weights(context(validation / scaling, difference))
        for tag in collected:
            rows, values, dissimilarity = cases[tag]
            features = values / scaling
            contextual = accuracy(context(features, dissimilarity) @ fit_context)
            pure_optics = accuracy(values[..., 1])
            entries = {"portrait": accuracy(values[..., 0]), "physical rays": pure_optics,
                       "global fusion": accuracy(features @ fit), "ambiguity-aware fusion": contextual,
                       "optics on matched shading": np.where(dissimilarity <= SH_MATCH_TOLERANCE, pure_optics, contextual)}
            collected[tag].append((rows, entries))
        print(f"Fold {fold}: fixed optical and learned fusion evaluated", flush=True)
    results = {}
    for label, items in collected.items():
        rows = [row for piece, _m in items for row in piece]
        methods = {k: np.concatenate([piece[k] for _r, piece in items]) for k in items[0][1]}
        filters = {"all": np.ones(len(rows), dtype=bool)}
        if label == "test":
            for k in ("unmatched", "sh-matched", "face-matched"):
                filters[k] = np.array([r["level"] == k for r in rows])
        else:
            filters["unseen HDRIs"] = np.array([r["prior_benchmark"] is None for r in rows])
        results[label] = {}
        for group, keep in filters.items():
            subset = [row for row, use in zip(rows, keep, strict=True) if use]
            reference = methods["physical rays"][keep]
            results[label][group] = {"pairs": len(subset), "accuracy": {k: float(x[keep].mean()) for k, x in methods.items()},
                                     "difference_vs_optics": {k: crossed_interval(x[keep] - reference, subset) for k, x in methods.items()}}
    write_json(output, {"scope": "Known layouts. Nonnegative fusion weights fitted on the in-domain validation folds.",
                        "sh_match_tolerance": SH_MATCH_TOLERANCE,
                        "results": results})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("high")
    run(args.root, args.output)


if __name__ == "__main__":
    main()
