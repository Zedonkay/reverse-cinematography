"""Intervene on the corneal ray maps while keeping the portrait fixed."""

import argparse
from pathlib import Path

import numpy as np
import torch

from reverse_cinematography.io import read_json, write_json
from reverse_cinematography.sphere import angular
from scripts import corneal_source_sweep as sweep
from scripts.corneal_source_scale_train import Batches, LayoutEstimator


CAP_DEG = 15.
LOCAL_CONDITIONS = ("remove fill near true direction", "remove fill near mirrored direction")


def clean_matches(rows, ids):
    controls = {rows[i]["environment"]: i for i in ids if rows[i]["ratio"] == 0}
    references = []
    for i in ids:
        row = rows[i]
        match = controls[row["environment"]] if row["ratio"] else i
        if row["ratio"]:
            control = rows[match]
            if any(row[key] != control[key] for key in ("key", "fill", "person", "width", "family")):
                raise ValueError("The no-fill image does not share the rest of the lighting setup")
        references.append(match)
    return np.asarray(references)


@torch.inference_mode()
def run(root, output, fold, split, batch):
    folder = root / "trials" / f"fold-{fold}"
    trained = root / "runs" / f"fold-{fold}" / "seed-0"
    if split == "test" and not (trained / "test-report.json").is_file():
        raise ValueError("Wait for the locked held-out evaluation before running the test ablation")
    if batch is None:
        batch = read_json(trained / "protocol.json")["batch"]
    rows = read_json(folder / "rows.json")
    directions = np.array(read_json(folder / "provenance.json")["inputs"]["directions"])
    mirror = np.array([-1., 1., 1.])
    reflected = directions * mirror
    permutation = (reflected @ directions.T).argmax(axis=1)
    if not np.allclose(directions[permutation], reflected, atol=1.e-6):
        raise ValueError("Lamp grid must be horizontally symmetric for the mirrored-eye control")
    permutation = torch.as_tensor(permutation, device="cuda")
    distances, _ = sweep.angular_grid(directions)
    ids = sweep.folds_parts(rows)[split]
    replace = clean_matches(rows, ids)
    modes = ("portrait-rays", "rays")
    features = Batches(folder, rows, modes, "cuda")
    selected_rows = [rows[i] for i in ids]
    references = np.asarray([r["fill"] for r in selected_rows])
    key_reference = np.asarray([r["key"] for r in selected_rows])
    mirrored_reference = references * mirror
    ratios = np.asarray([np.nan if r["ratio"] is None else r["ratio"] for r in selected_rows])
    people = np.asarray([r["person"] for r in selected_rows])
    present, no_fill = ratios > 0, ratios == 0
    lateral = present & (angular(references, mirrored_reference) >= 2 * CAP_DEG)
    away_from_key = (angular(key_reference, references) > 2 * CAP_DEG) & (
        angular(key_reference, mirrored_reference) > 2 * CAP_DEG)
    support = (features.rays[ids][:, :, [4, 10]] >= np.exp(-.5 * (8 / 5)**2)).any(dim=2).cpu().numpy()
    true_bin = (references @ directions.T).argmax(1)
    mirror_bin = (mirrored_reference @ directions.T).argmax(1)
    at = np.arange(len(ids))
    local = lateral & away_from_key & support[at, true_bin] & support[at, mirror_bin]
    true_cap = angular(references[:, None], directions[None]) <= CAP_DEG
    # The exact reflection of the cap has the same number of lamp bins.
    mirror_cap = true_cap[:, permutation.cpu().numpy()]
    if (true_cap[local] & mirror_cap[local]).any():
        raise ValueError("True and control caps must be disjoint")
    masks = [torch.as_tensor((cap & local[:, None])[:, :, None], device="cuda")
             for cap in (true_cap, mirror_cap)]
    report = {}
    for mode in modes:
        state = torch.load(trained / f"best-{mode}.pt", map_location="cpu", weights_only=True)
        model = LayoutEstimator(mode, directions).cuda()
        if model.has_photo:
            model.photo_encoder.to(memory_format=torch.channels_last)
        model.load_state_dict(state["state"])
        model.eval()
        conditions = ("original eye", "eye from matched no-fill render", "horizontally mirrored eyes",
                      *LOCAL_CONDITIONS)
        held = {condition: [] for condition in conditions}
        for start in range(0, len(ids), batch):
            at = ids[start:start + batch]
            altered = replace[start:start + batch]
            inputs = features(at)
            reflected_rays = inputs["rays"].reshape(len(at), len(directions), 2, 6)
            reflected_rays = reflected_rays[:, permutation].flip((2,)).flatten(2)
            no_fill_rays = features.rays[altered].float()
            local_swaps = [{**inputs, "rays": torch.where(mask[start:start + batch], no_fill_rays, inputs["rays"])}
                           for mask in masks]
            examples = (inputs, {**inputs, "rays": no_fill_rays}, {**inputs, "rays": reflected_rays}, *local_swaps)
            for key, current in zip(held, examples, strict=True):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    estimated = model(current)
                held[key].append([v.cpu().numpy() for v in estimated])
        cutoff = state["validation"]["cutoff"]
        report[mode] = {"checkpoint_epoch": state["epoch"]}
        for condition, pieces in held.items():
            key, fill, confidence, width = [np.concatenate(x) for x in zip(*pieces, strict=True)]
            fill_direction = sweep.local_centroids(fill, directions, distances)
            values = np.column_stack((sweep.local_centroids(key, directions, distances),
                                      fill_direction, confidence, width))
            if condition == "original eye":
                original = values
            if condition in LOCAL_CONDITIONS:
                values[~local] = original[~local]
                fill_direction, confidence = values[:, 3:6], values[:, 6]
            scores = sweep.score_trials(values, cutoff, selected_rows)
            joint = np.asarray([row["matched"] == 2 for row in scores])
            error = angular(fill_direction, references)
            report[mode][condition] = {
                "joint_recovery": float(joint[present].mean()),
                "median_fill_error_deg": float(np.median(error[present])),
                "mean_fill_presence_logit": float(confidence[present].mean()),
                "no_fill_false_alarm": float((confidence[no_fill] > cutoff).mean()),
                "lateral_fill_median_error_deg": float(np.median(angular(fill_direction[lateral], references[lateral]))),
                "lateral_fill_mirrored_target_median_error_deg": float(np.median(
                    angular(fill_direction[lateral], references[lateral] * mirror))),
            }
            if local.any():
                report[mode][condition]["local_control_trials"] = {
                    "joint_recovery": float(joint[local].mean()),
                    "median_fill_error_deg": float(np.median(error[local])),
                    "fill_within_tolerance": float((error[local] <= sweep.MATCH_DEG).mean()),
                    "by_person": {p: float(joint[local & (people == p)].mean()) for p in np.unique(people[local])},
                    "by_ratio": {str(r): float(joint[local & (ratios == r)].mean()) for r in np.unique(ratios[local])},
                }
    write_json(output, {"split": split, "fill_trials": int(present.sum()),
                        "lateral_fill_trials": int(lateral.sum()),
                        "local_control": {"cap_degrees": CAP_DEG, "eligible_trials": int(local.sum()),
                                          "per_person": {p: int((local & (people == p)).sum())
                                                         for p in np.unique(people[local])},
                                          "per_ratio": {str(r): int((local & (ratios == r)).sum())
                                                        for r in np.unique(ratios[local])}}, "methods": report})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--fold", type=int, default=1)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--batch", type=int)
    args = parser.parse_args()
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("high")
    run(args.root, args.output, args.fold, args.split, args.batch)
