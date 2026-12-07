"""Compare portrait and optical inputs on the complete Gros–Straub capture roster."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.linalg import eigh

from reverse_cinematography.io import read_json, write_json
from scripts import gros_lighting_transfer as measured
from scripts.gros_lighting_captures import ARCHIVES


ALPHAS = (.003, .03, .3, 3.)


def train_predict(kernel, labels, chosen, train, development, test):
    values, vectors = eigh(kernel[np.ix_(train, train)], overwrite_a=True, check_finite=False)
    projection = vectors.T @ labels[train]
    held = np.r_[development, test]
    basis = kernel[np.ix_(held, train)] @ vectors
    denominator = np.maximum(values, 0)[:, None]
    estimates = [basis @ (projection / (denominator + alpha)) for alpha in ALPHAS]
    n = len(development)
    index = int(np.argmax([measured.pair_accuracy(v[:n], chosen[development])[0].mean() for v in estimates]))
    return estimates[index][n:], estimates[index][:n], ALPHAS[index]


def summary(scores, chosen, people, photo_mask, candidate_mask, baseline, label):
    accuracy, counts = measured.pair_accuracy(scores, chosen, candidate_mask)
    reference, _ = measured.pair_accuracy(baseline, chosen, candidate_mask)
    keep = photo_mask & (counts > 0)
    if not keep.any():
        return {"photos": 0, "decisions": 0, "accuracy": None, "change_ci95": None}
    participants, group = np.unique(people[keep], return_inverse=True)
    total = np.bincount(group, weights=counts[keep])
    delta = np.bincount(group, weights=((accuracy - reference) * counts)[keep])
    draw = measured.rng("gros-factorial-bootstrap", label).integers(len(total), size=(6000, len(total)))
    distribution = delta[draw].sum(1) / total[draw].sum(1)
    return {"photos": int(keep.sum()), "decisions": int(total.sum()), "people": len(participants),
            "accuracy": float(np.average(accuracy[keep], weights=counts[keep])),
            "change_vs_portrait": float(delta.sum() / total.sum()), "change_ci95": np.quantile(distribution, [.025, .975]).tolist()}


def assay(root):
    folders = [root / "features" / archive for archive in ARCHIVES]
    complete = [r for folder in folders for r in read_json(folder / "rows.json")]
    rows = [r for r in complete if r["face"]]
    with np.load(folders[0] / "inputs.npz") as first:
        names = first.files
    shards = {name: [] for name in names}
    for folder in folders:
        with np.load(folder / "inputs.npz") as archive:
            for name in names:
                shards[name].append(archive[name])
    data = {name: np.concatenate(parts) for name, parts in shards.items()}
    del shards
    people = np.array([r["person"] for r in rows])
    roster = np.asarray(sorted(set(people), key=int))
    chosen = np.array([r["lamp"] - 1 for r in rows])
    pose = np.array([r["pose"] for r in rows])
    condition = np.array([r["condition"] for r in rows])
    usable = np.array([any("samples" in eye for eye in r["eyes"]) for r in rows])
    glints = measured.binocular_glints(rows)
    binocular = np.isfinite(glints[:, 0])
    azimuth = measured.rig_azimuths()
    labels = np.exp(-.5 * ((azimuth[chosen, None] - azimuth[None]) / 18.)**2).astype(np.float32)
    optical = measured.optical_scores(data["optical"])
    shading_groups = np.array([f'{r["person"]}/{r["condition"]}/{r["pose"]}' for r in rows])
    shading = measured.nearest_shading(data["portrait"], shading_groups, chosen)
    kernels = {name: measured.gram(data[name]) for name in ("portrait", "raw", "rays")}
    kernels["shuffled rays"] = measured.gram(measured.shuffled(data["rays"], rows))
    for mode in ("raw", "rays"):
        kernels[f"portrait-{mode}"] = (kernels["portrait"] + kernels[mode]) / 2
    scores = {name: np.zeros_like(labels) for name in (*kernels, "portrait-optical", "optical")}
    variants = {}
    similar = np.zeros_like(labels, dtype=bool)
    for i, person in enumerate(roster):
        held_dev = roster[(np.arange(1, 3) + i) % len(roster)]
        development = np.flatnonzero(np.isin(people, held_dev) & usable)
        train = np.flatnonzero(~np.isin(people, [person, *held_dev]) & usable)
        test = np.flatnonzero(people == person)
        widths = shading[development]
        filters = (chosen[development, None] != np.arange(len(azimuth))) & np.isfinite(widths)
        threshold = float(np.quantile(widths[filters], .25))
        similar[test] = shading[test] <= threshold
        variants[person] = {"development_people": held_dev.tolist(), "shading_cutoff": threshold}
        for name, kernel in kernels.items():
            scores[name][test], valid, alpha = train_predict(kernel, labels, chosen, train, development, test)
            variants[person][name] = alpha
            if name == "portrait":
                valid_portrait = measured.optical_scores(valid)
        optical_weight = max((0., .25, .5, 1.), key=lambda w: measured.pair_accuracy(
            valid_portrait + w * optical[development], chosen[development])[0].mean())
        scores["portrait-optical"][test] = measured.optical_scores(scores["portrait"][test]) + optical_weight * optical[test]
        scores["optical"][test] = optical[test]
        variants[person]["optical_weight"] = optical_weight
        print(f"Scored held-out participant {person}", flush=True)
    all_photos = np.ones(len(rows), dtype=bool)
    all_candidates = np.ones_like(labels, dtype=bool)
    near = np.abs(azimuth[chosen, None] - azimuth[None]) <= 38
    test_groups = {"all detected faces": (all_photos, all_candidates), "usable eye": (usable, all_candidates),
                   "similar photographed shading": (all_photos, similar), "nearby candidate directions": (all_photos, near),
                   "binocular glints": (binocular, all_candidates)}
    test_groups.update({f"{name} at pose {angle}": ((condition == name) & (pose == angle), all_candidates)
                        for name in ("vanilla", "glasses", "hat") for angle in range(5)})
    results = {name: {method: summary(value, chosen, people, photos, candidates, scores["portrait"], name)
                      for method, value in scores.items()}
               for name, (photos, candidates) in test_groups.items()}
    coverage = {}
    for name in ("vanilla", "glasses", "hat"):
        for angle in range(5):
            matches = (condition == name) & (pose == angle)
            coverage[f"{name} at pose {angle}"] = {
                "published_photos": sum(r["condition"] == name and r["pose"] == angle for r in complete),
                "face_detections": int(matches.sum()), "usable_eye": int((matches & usable).sum()),
                "binocular_glints": int((matches & binocular).sum())}
    write_json(root / "report.json", {"people": len(roster), "published_photos": len(complete),
                                      "face_detections": len(rows), "coverage": coverage,
                                      "frame_rejections": [r["name"] for r in complete if "frame_rejection" in r],
                                      "results": results, "selection_by_person": variants})
    np.savez(root / "held-out.npz", person=people, chosen=chosen, pose=pose, condition=condition,
             usable=usable, binocular=binocular, **scores)


def audit_glints(root):
    with np.load(root / "held-out.npz") as data:
        fields = ("person", "pose", "condition", "chosen")
        accepted = data["binocular"]
        groups = defaultdict(list)
        for i, values in enumerate(zip(*(data[key] for key in fields), strict=True)):
            groups[values].append(i)
        methods = ("portrait", "portrait-rays", "portrait-raw")
        correct = {name: measured.pair_accuracy(data[name], data["chosen"])[0] for name in methods}
    comparisons = {}
    for method in methods[1:]:
        gains = correct[method] - correct["portrait"]
        grouped = defaultdict(lambda: np.zeros(3))
        matched_cells = 0
        for (person, _pose, _condition, _lamp), ids in groups.items():
            pool = np.asarray(ids)
            detected, no_pair = pool[accepted[pool]], pool[~accepted[pool]]
            if not len(detected) or not len(no_pair):
                continue
            matched_cells += 1
            count = len(detected)
            grouped[person] += np.array([count, gains[detected].sum(), count * gains[no_pair].mean()])
        scores = np.stack(list(grouped.values()))
        draw = measured.rng("gros-exact-match-glint-bootstrap").integers(len(scores), size=(6000, len(scores)))
        distribution = scores[draw].sum(1)
        intervals = (distribution[:, 1] - distribution[:, 2]) / distribution[:, 0]
        count, available, control = scores.sum(0)
        comparisons[method] = {"matched_cells": matched_cells, "subjects": len(scores), "glint_photos": int(count),
                               "gain_with_agreeing_glint": available / count,
                               "gain_without_agreeing_glint": control / count,
                               "interaction_ci95_subject_bootstrap": np.quantile(intervals, [.025, .975]).tolist()}
    write_json(root / "binocular-matched.json", {"scope": "Exact matching by person, pose, occlusion and active lamp.",
                                                 "results": comparisons})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--audit-glints", action="store_true")
    args = parser.parse_args()
    if args.audit_glints:
        audit_glints(args.root)
    else:
        assay(args.root)


if __name__ == "__main__":
    main()
