"""Rank measured SPLiT panoramas with a room-held-out fusion model."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from reverse_cinematography.io import manifest, write_json
from scripts import cornea_tasks_data as optics
from scripts.corneal_panorama_retrieval import encode, paired_rooms


def data(catalog):
    groups = defaultdict(list)
    batches = []
    for row in manifest(catalog):
        path = row["path"] / "maps.npz"
        digest = row.get("reference_sha256")
        if digest is None or not path.is_file():
            continue
        with np.load(path) as archive:
            arrays = {name: archive[name] for name in ("target", "face", "cornea", "valid")}
        groups[digest].append(arrays["target"])
        if row["eye"] is not None and row.get("baseline_failure") is None and arrays["valid"].sum() >= 30:
            batches.append((row, arrays))
    gallery = sorted(groups)
    return batches, gallery, [np.mean(groups[k], axis=0) for k in gallery]


def evidence(rows, gallery, references):
    features, records = [], []
    for row, arrays in rows:
        visible = arrays["valid"].astype(bool)
        scrambled = arrays["cornea"].copy()
        cells = np.argwhere(visible)
        source = cells[optics.rng("split-room-rank-shuffle", row["id"]).permutation(len(cells))]
        scrambled[tuple(cells.T)] = scrambled[tuple(source.T)]
        scores = []
        for high in (False, True):
            encoded = encode([arrays["face"], arrays["cornea"], scrambled, *references], visible, high)
            scores.append((encoded[:3] @ encoded[3:].T).T)
        features.append(np.concatenate(scores, axis=1))
        records.append({"id": row["id"], "room": row["room"], "target": gallery.index(row["reference_sha256"]),
                        "ray_cells": int(visible.sum())})
    return np.asarray(features), records


def fit(values, truth):
    difference = values[np.arange(len(values)), truth, None] - values
    difference = difference[truth[:, None] != np.arange(values.shape[1])]

    def objective(weights):
        margins = difference @ weights
        loss = np.logaddexp(0, -margins).mean() + .01 * (weights @ weights)
        gradient = -(difference.T @ np.exp(-np.logaddexp(0, margins))) / len(margins) + .02 * weights
        return loss, gradient

    result = minimize(objective, np.zeros(values.shape[-1]), jac=True,
                      bounds=[(0., None)] * values.shape[-1], method="L-BFGS-B")
    if not result.success:
        raise ValueError(f"Unable to learn development fusion weights: {result.message}")
    return result.x


def run(catalog, output):
    batches, gallery, references = data(catalog)
    values, rows = evidence(batches, gallery, references)
    rooms = np.asarray([r["room"] for r in rows])
    targets = np.asarray([r["target"] for r in rows])
    raw = values[:, :, 0]
    scores = {"portrait": raw, "cornea": values[:, :, 1]}
    methods = {"portrait, learned bands": (0, 3), "cornea, learned bands": (1, 4),
               "portrait + cornea": (0, 1, 3, 4),
               "portrait + shuffled cornea": (0, 2, 3, 5)}
    coefficients = {}
    for method, columns in methods.items():
        use = values[:, :, columns]
        scores[method] = np.empty_like(raw)
        coefficients[method] = {}
        for group in np.unique(rooms):
            held = rooms == group
            train = ~held & ~np.isin(targets, targets[held])
            if not train.any():
                raise ValueError(f"No independent calibration portraits for {group}")
            weights = fit(use[train], targets[train])
            coefficients[method][group] = weights.tolist()
            scores[method][held] = use[held] @ weights
    report = {}
    for method, estimates in scores.items():
        known = estimates[np.arange(len(rows)), targets, None]
        ranks = 1 + (estimates > known + 1.e-9).sum(1) + .5 * ((np.abs(estimates - known) <= 1.e-9).sum(1) - 1)
        report[method] = {"top1": float(np.mean(ranks == 1)), "top3": float(np.mean(ranks <= 3)),
                          "median_rank": float(np.median(ranks))}
        for row, rank in zip(rows, ranks, strict=True):
            row.setdefault("ranks", {})[method] = float(rank)
    room_tests = {name: paired_rooms(rows, "ranks", name) for name in methods}
    write_json(output, {"scope": "Known reference gallery; room and its reference images excluded from fusion fitting.",
                        "photos": len(rows), "rooms": len(np.unique(rooms)), "candidates": len(gallery),
                        "results": report, "top1_room_bootstrap_vs_portrait": room_tests,
                        "development_weights": coefficients, "predictions": rows})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("catalog", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.catalog, args.output)


if __name__ == "__main__":
    main()
