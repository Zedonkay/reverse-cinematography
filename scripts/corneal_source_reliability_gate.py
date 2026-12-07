"""Learn when to use the ray-augmented estimate from development portraits only."""

import argparse
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from reverse_cinematography.io import read_json, write_json
from reverse_cinematography.sphere import angular
from scripts import corneal_source_sweep as sweep
from scripts.corneal_source_scale_compare import at_false_alarm_rate


METHODS = ("portrait", "portrait-rays", "rays")


def predictors(predictions, ray_values, directions):
    features = []
    contrast = np.maximum(ray_values[:, :, [3, 9]].astype(np.float32), 0)
    support = ray_values[:, :, [4, 10]]
    scene_peak = contrast.max(axis=1)
    features.extend((scene_peak, support.max(axis=1)))
    for values in predictions.values():
        key, fill = values[:, :3], values[:, 3:6]
        features.extend((values[:, 6], values[:, 7], angular(key, fill)))
        # The neighborhood is centered at the model prediction in both splits.
        for source in (key, fill):
            local = angular(source[:, None], directions[None]) <= 15
            amplitude = (contrast * local[..., None]).max(axis=1)
            available = (support * local[..., None]).max(axis=1)
            features.extend((amplitude, available, amplitude / (scene_peak + .02)))
    for view in (slice(0, 3), slice(3, 6)):
        fused = predictions["portrait-rays"][:, view]
        features.extend(angular(fused, predictions[branch][:, view]) for branch in ("portrait", "rays"))
    matrix = np.column_stack(features)
    if not np.isfinite(matrix).all():
        raise ValueError("Reliability features must be finite")
    return matrix


def logit(train, labels, evaluate):
    if len(np.unique(labels)) < 2:
        probability = (np.count_nonzero(labels) + 1) / (len(labels) + 2)
        return np.full(len(evaluate), np.log(probability / (1 - probability)))
    model = make_pipeline(StandardScaler(), LogisticRegression(C=.1, max_iter=400))
    return model.fit(train, labels).decision_function(evaluate)


def exact_match(predictions, rows):
    return np.array([r["matched"] == 2 for r in sweep.score_trials(predictions, -np.inf, rows)])


def prediction(estimate, confidence):
    result = estimate.copy()
    result[:, 6] = confidence
    return result


def measure(values, validation, test, validation_rows, test_rows):
    cutoff = sweep.rule_on_validation(validation, validation_rows)
    nulls = np.array([r["ratio"] == 0 for r in test_rows])
    positives = np.array([bool(r["ratio"]) for r in test_rows])
    accepted = values[:, 6] > cutoff
    return {"fixed_cutoff": cutoff,
            "fixed_cutoff_false_alarms": float(accepted[nulls].mean()),
            "fixed_cutoff_joint": float((accepted & exact_match(values, test_rows))[positives].mean()),
            "matched_test_false_alarms": at_false_alarm_rate(values, test_rows)}


def fold_report(root, fold):
    run = root / "runs" / f"fold-{fold}" / "seed-0"
    read_json(run / "test-report.json")
    folder = root / "trials" / f"fold-{fold}"
    rows = read_json(folder / "rows.json")
    parts = sweep.folds_parts(rows)
    directions = np.asarray(read_json(folder / "provenance.json")["inputs"]["directions"])
    rays = np.load(folder / "rays.npy", mmap_mode="r")
    scopes, outputs, features = {}, {}, {}
    for section, name in (("val", "validation"), ("test", "test")):
        scopes[section] = [rows[i] for i in parts[section]]
        outputs[section] = {method: np.load(run / f"{name}-{method}.npy") for method in METHODS}
        features[section] = predictors(outputs[section], rays[parts[section]], directions)
    val, test = scopes["val"], scopes["test"]
    ray_match = exact_match(outputs["val"]["portrait-rays"], val)
    face_match = exact_match(outputs["val"]["portrait"], val)
    discord = ray_match != face_match
    compact = np.array([r["ratio"] is not None for r in val])
    presence = np.array([bool(r["ratio"]) for r in val])
    environments = [r["environment"] for r in val]
    train_features, test_features = features["val"], features["test"]
    crossfit_presence = np.empty(len(val), dtype=float)
    for training, validation in GroupKFold(n_splits=5).split(train_features, groups=environments):
        keep = training[compact[training]]
        crossfit_presence[validation] = logit(train_features[keep], presence[keep], train_features[validation])
    test_presence = logit(train_features[compact], presence[compact], test_features)
    use_rays = logit(train_features[discord], ray_match[discord], test_features) > 0
    combined = np.where(use_rays[:, None], outputs["test"]["portrait-rays"], outputs["test"]["portrait"])
    experiments = {}
    for method in ("portrait", "portrait-rays"):
        experiments[method] = measure(outputs["test"][method], outputs["val"][method], test, val, test)
        experiments[f"{method}, shared presence"] = measure(
            prediction(outputs["test"][method], test_presence), prediction(outputs["val"][method], crossfit_presence),
            test, val, test)
    experiments["adaptive gate"] = measure(prediction(combined, test_presence),
                                            prediction(outputs["val"]["portrait"], crossfit_presence), test, val, test)
    return {"test_trials": len(test), "development_branch_disagreements": int(discord.sum()),
            "test_fraction_routed_to_ray_fusion": float(use_rays.mean()), "results": experiments}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--folds", nargs="+", type=int, choices=range(1, 6), default=[1])
    args = parser.parse_args()
    folds = {str(fold): fold_report(args.root, fold) for fold in args.folds}
    write_json(args.output, {"scope": "Development-trained routing with panorama-blocked cross-fitting for detection.",
                             "folds": folds})


if __name__ == "__main__":
    main()
