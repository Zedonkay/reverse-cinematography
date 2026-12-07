"""Check whether a known change in lighting registers in the native-eye features."""

import argparse
from pathlib import Path

import numpy as np

from reverse_cinematography.io import read_json, write_json
from reverse_cinematography.sphere import angular
from scripts.corneal_source_sweep import MATCH_DEG, RATIOS


def observation(folder, split="val"):
    rows = read_json(folder / "rows.json")
    spec = read_json(folder / "provenance.json")
    directions = np.asarray(spec["inputs"]["directions"])
    ray_values = np.load(folder / "rays.npy", mmap_mode="r")
    distances = angular(directions[:, None], directions[None])
    groups = {}
    for index, row in enumerate(rows):
        if row["split"] == split and row["ratio"] is not None:
            group = groups.setdefault(row["environment"], {})
            if row["ratio"] in group:
                raise ValueError("Repeated fill ratio for a validation portrait")
            group[row["ratio"]] = index
    all_pairs = [value for value in groups.values() if all(ratio in value for ratio in RATIOS)]
    if len(all_pairs) != len(groups):
        raise ValueError("Missing matched no-fill reference")
    controls = ray_values[[pair[0.] for pair in all_pairs]].reshape(-1, len(directions), 2, 6).astype(np.float32)
    values = {}
    for ratio in RATIOS[1:]:
        ids = [pair[ratio] for pair in all_pairs]
        observed = ray_values[ids].reshape(-1, len(directions), 2, 6).astype(np.float32)
        fill_dirs = np.array([rows[i]["fill"] for i in ids])
        key_dirs = np.array([rows[i]["key"] for i in ids])
        people = np.array([rows[i]["person"] for i in ids])
        key = (key_dirs @ directions.T).argmax(1)
        acceptable = angular(fill_dirs[:, None], directions[None]) <= MATCH_DEG
        supported = (observed[..., 4] >= np.exp(-.5 * (8 / 5)**2)).any(2)
        choices = supported & (distances[key] > 20)
        eligible = (choices & acceptable).any(1)
        difference = observed - controls
        signals = {"single_image_contrast": observed[..., 1].sum(2),
                   "matched_contrast_difference": difference[..., 1].sum(2),
                   "matched_rms_contrast_difference": difference[..., 3].sum(2)}
        hits = {}
        for name, evidence in signals.items():
            peak = np.where(choices, evidence, -np.inf).argmax(1)
            hits[name] = acceptable[np.arange(len(ids)), peak] & eligible
        by_person = {}
        for person in np.unique(people):
            selected = people == person
            by_person[person] = {"portraits": int(selected.sum()), "eligible": int((eligible & selected).sum()),
                                 "correct": {name: int((hit & selected).sum()) for name, hit in hits.items()}}
        values[str(ratio)] = {"portraits": len(ids), "eligible": int(eligible.sum()),
                              "correct": {name: int(hit.sum()) for name, hit in hits.items()}, "by_person": by_person}
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("folds", nargs="+", type=Path)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    args = parser.parse_args()
    if args.split == "test":
        for folder in args.folds:
            if not (folder.parents[1] / "fill-distillation" / folder.name / "test-report.json").is_file():
                parser.error(f"Complete the cornea-only holdout run for {folder.name} first")
    folds = {folder.name: observation(folder, args.split) for folder in args.folds}
    pooled = {}
    for ratio in RATIOS[1:]:
        entries = [value[str(ratio)] for value in folds.values()]
        eligible = sum(entry["eligible"] for entry in entries)
        correct = {method: sum(entry["correct"][method] for entry in entries)
                   for method in entries[0]["correct"]}
        pooled[str(ratio)] = {"portraits": sum(entry["portraits"] for entry in entries),
                              "eligible": eligible,
                              "accuracy_given_support": {m: count / eligible for m, count in correct.items()}}
    write_json(args.output, {"split": args.split,
                            "scope": "The intended key direction excludes nearby candidates. "
                                     "The differential methods also receive a matched no-fill render.",
                             "folds": folds, "pooled": pooled})


if __name__ == "__main__":
    main()
