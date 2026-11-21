"""Paired held-out scores, coverage, and the measured-room transfer experiment."""

from collections import defaultdict
from pathlib import Path

import numpy as np

from .io import manifest, read_json, signature, write_json
from .metrics import DEFAULT_METRICS, scores
from .model import cohort, eligible, infer, load_heads, lock, measured_cohort, observe
from .sphere import AREA, RGB, normalize

METRICS = ("direction_deg", "width_deg", "weighted_recall", "recall", "precision", "matched_angle_deg", "map_loss")


def map_loss(output, target):
    return float(np.sum(np.abs(np.log1p(normalize(output)) - np.log1p(normalize(target))).mean(axis=-1)
                        * AREA) / AREA.sum())


def mean_metrics(rows):
    result = {}
    for key in METRICS:
        values = [row[key] for row in rows if row.get(key) is not None]
        if values:
            result[key] = {"mean": float(np.mean(values)), "n": len(values)}
    multis = [row for row in rows if "detections" in row]
    if multis:
        total = sum(row["detections"] for row in multis)
        result.update(pooled_precision=sum(row["matches"] for row in multis) / total if total else None,
                      zero_detections=sum(row["detections"] == 0 for row in multis))
    return result


def summarize(rows, fields):
    groups = defaultdict(list)
    for row in rows:
        groups[" / ".join(str(row[field]) for field in fields)].append(row)
    return {key: mean_metrics(items) for key, items in groups.items()}


def paired_rows(rows):
    index = defaultdict(dict)
    for row in rows:
        if row["condition"] in {"face-only", "face-cornea"}:
            index[(row["id"], row["seed"])][row["condition"]] = row
    pairs = []
    for conditions in index.values():
        base, treatment = conditions["face-only"], conditions["face-cornea"]
        pair = {key: base[key] for key in ("id", "identity", "family", "seed")}
        pair["reference_visible"] = base.get("reference_visible")
        pair["secondary_ratio"] = base.get("secondary_ratio")
        pair["minimum_separation_deg"] = base.get("minimum_separation_deg")
        pair.update({key: treatment[key] - base[key] for key in METRICS
                     if treatment.get(key) is not None and base.get(key) is not None})
        pairs.append(pair)
    return pairs


def coverage(rows):
    excluded = [row for row in rows if not eligible(row)]
    people = {row["identity"] for row in rows}
    passing = {row["identity"] for row in rows if eligible(row)}
    fits = {(row["identity"], row.get("take", row["id"]), eye,
             signature({field: item.get(field) for field in ("center_mm", "gaze", "arc", "rms_px")}))
            for row in rows for eye, item in row["fits"].items() if "center_mm" in item}
    return {"portraits": len(rows), "excluded_portraits": [row["id"] for row in excluded],
            "people": len(people), "excluded_people": sorted(people - passing),
            "unique_successful_geometry": len(fits),
            "baseline_exclusions": [row["id"] for row in rows if row.get("baseline_failure")],
            "eye_attempts": sum(len(row["fits"]) for row in rows),
            "passing_eye_attempts": sum("center_mm" in item for row in rows for item in row["fits"].values())}


def scoring_config(path):
    config = {**DEFAULT_METRICS, **read_json(path)}
    if not (0 <= config["smoothing_deg"] <= 20 and 0 < config["peak_prominence"] <= 1
            and 0 < config["match_deg"] <= 90 and 0 <= config["min_source_fraction"] < 1
            and config["min_width_directions"] >= 2):
        raise ValueError("Invalid locked metric thresholds")
    return config


def add_score(output, obs, row, condition, seed, config):
    baseline = condition == "geometry-only"
    result = scores(output, obs["target"], row["sources"], config, obs["valid"].astype(bool), baseline)
    if not baseline:
        result["map_loss"] = map_loss(output, obs["target"])
    return {**result, "condition": condition, "seed": seed, "id": row["id"],
            "identity": row["identity"], "family": row["family"]}


def evaluate(root, study, run, metrics_path, split, device):
    run = Path(run)
    config = scoring_config(metrics_path)
    training, heads, hashes = load_heads(run, device)
    if training["study"] != signature(read_json(study)):
        raise ValueError("Evaluation study differs from the training study")
    measured = training.get("mode") == "measured"
    load_cohort = measured_cohort if measured else cohort
    rows = load_cohort(root, study, (split,))
    if any(row[key] != training[key] for row in rows for key in ("fit_protocol", "baseline_protocol")):
        raise ValueError("Evaluation protocols differ from training")
    if split == "test":
        lock(run / "test-protocol.json", {"metrics": config, "heads": hashes,
             "data": {row["id"]: read_json(row["path"] / "provenance.json")["signature"] for row in rows}})
    results = []
    for row in rows:
        if not eligible(row):
            continue
        obs = observe(row)
        outputs = [("frozen-split", "fixed", obs["face"]), ("geometry-only", "fixed", obs["cornea"])]
        outputs.extend((condition, seed, infer(head, obs, condition, device))
                       for (condition, seed), head in heads.items())
        results.extend(add_score(output, obs, row, condition, seed, config) for condition, seed, output in outputs)
    if not results:
        raise ValueError(f"No usable {split} portraits")
    pairs = paired_rows(results)
    report = {
        "split": split, "metrics": config, "coverage": coverage(rows), "samples": results, "paired": pairs,
        "summary": summarize(results, ("condition", "seed")),
        "paired_by_seed": summarize(pairs, ("seed",)),
        "paired_grouped_95_percent": grouped_intervals(pairs),
        "paired_by_identity": summarize(pairs, ("identity", "seed")),
        "paired_by_family": summarize(pairs, ("family", "seed")),
        "paired_by_visibility": summarize(pairs, ("reference_visible", "seed")),
    }
    if measured and split == "test":
        development = load_cohort(root, study, ("train", "val"))
        report["identity_overlap"] = sorted(
            {row["identity"] for row in development} & {row["identity"] for row in rows}
        )
    write_json(run / f"{split}-report.json", report)
    return report


def fixed_fusion(face, cornea, valid, weight):
    face, cornea = normalize(face), cornea @ RGB
    area = AREA * valid
    energy = np.sum(cornea * area)
    if energy <= 0:
        return face
    scale = np.sum((face @ RGB) * area) / energy
    mixed = (1 - weight) * face + weight * (cornea * scale)[..., None]
    return normalize(np.where(valid[..., None], mixed, face))


def transfer(root, output, metrics_path, run=None, device="cpu"):
    output = Path(output)
    metrics = scoring_config(metrics_path)
    rows = [row for row in manifest(Path(root) / "prepared") if row["dataset"] == "split-measured"]
    rooms = {split: {row["room"] for row in rows if row["split"] == split} for split in ("val", "test")}
    people = {split: {row["identity"] for row in rows if row["split"] == split} for split in ("val", "test")}
    if rooms["val"] & rooms["test"] or not rooms["test"]:
        raise ValueError("Measured development and test must hold out whole rooms")
    if len({(row["fit_protocol"], row["baseline_protocol"]) for row in rows}) != 1:
        raise ValueError("Mixed protocols in measured set")
    dev = [row for row in rows if row["split"] == "val" and eligible(row)]
    test = [row for row in rows if row["split"] == "test"]
    selected, heads, validation, hashes = None, {}, {}, {}
    if run:
        training, heads, hashes = load_heads(run, device)
        if training.get("mode") == "measured":
            raise ValueError("Score measured-room adaptation with evaluate and its locked room roster")
        if any(row[key] != training[key] for row in rows for key in ("fit_protocol", "baseline_protocol")):
            raise ValueError("Measured transfer protocols differ from training")
    else:
        if not dev:
            raise ValueError("Fixed fusion needs usable development rooms")
        for weight in (.25, .5, .75):
            losses = defaultdict(list)
            for row in dev:
                obs = observe(row)
                fused = fixed_fusion(obs["face"], obs["cornea"], obs["valid"].astype(bool), weight)
                losses[row["room"]].append(map_loss(fused, obs["target"]))
            validation[str(weight)] = float(np.mean([np.mean(loss) for loss in losses.values()]))
        selected = float(min(validation, key=validation.get))
    lock(output / "transfer-protocol.json", {"heads": hashes, "alpha": selected, "metrics": metrics,
         "data": {row["id"]: read_json(row["path"] / "provenance.json")["signature"] for row in rows}})
    results = []
    for row in test:
        if not eligible(row):
            continue
        obs = observe(row)
        cases = [("frozen-split", "fixed", obs["face"])]
        if not run:
            cases.append(("fixed-fusion", "fixed", fixed_fusion(obs["face"], obs["cornea"],
                                                               obs["valid"].astype(bool), selected)))
        else:
            cases.extend((condition, seed, infer(head, obs, condition, device)) for (condition, seed), head in heads.items())
        results.extend(add_score(image, obs, row, condition, seed, metrics) for condition, seed, image in cases)
    if not results:
        raise ValueError("No usable measured test portraits")
    report = {"alpha": selected, "validation_map_loss": validation, "coverage": coverage(test),
              "identity_overlap": sorted(people["val"] & people["test"]), "samples": results,
              "by_room": summarize(results, ("family", "condition", "seed"))}
    write_json(output / "transfer-report.json", report)
    return report


def grouped_intervals(pairs, draws=2000):
    """Resample people and lighting families independently, within each seed."""
    output = {}
    for seed in sorted({row["seed"] for row in pairs}):
        seed_rows = [row for row in pairs if row["seed"] == seed]
        intervals = {}
        for key in METRICS:
            used = [row for row in seed_rows if key in row]
            if not used:
                continue
            _, identity = np.unique([row["identity"] for row in used], return_inverse=True)
            _, family = np.unique([row["family"] for row in used], return_inverse=True)
            n_people, n_families = int(identity.max()) + 1, int(family.max()) + 1
            if min(n_people, n_families) < 4:
                continue
            rng = np.random.default_rng(42)
            person_counts = rng.multinomial(n_people, np.ones(n_people) / n_people, size=draws)
            family_counts = rng.multinomial(n_families, np.ones(n_families) / n_families, size=draws)
            values = np.asarray([row[key] for row in used])
            means = []
            for people, families in zip(person_counts, family_counts):
                weights = people[identity] * families[family]
                if weights.sum():
                    means.append(np.average(values, weights=weights))
            intervals[key] = np.quantile(means, [.025, .975]).tolist()
        if intervals:
            output[str(seed)] = intervals
    return output


def plot(report_path, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    report = read_json(report_path)
    pairs = report["paired"]
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
    changes = ("direction_deg", "width_deg")
    titles = ("Key direction", "Key angular extent")
    for ax, field, title in zip(axes, changes, titles):
        groups = report["paired_by_seed"]
        for index, (seed, group) in enumerate(sorted(groups.items())):
            if field not in group:
                continue
            value = group[field]["mean"]
            ax.scatter(index, value, color="#176d79")
            conf = report.get("paired_grouped_95_percent", {}).get(seed, {}).get(field)
            if conf:
                ax.vlines(index, *conf, color="#176d79")
        ax.set(xticks=list(range(len(groups))), xticklabels=sorted(groups), title=title,
               xlabel="Training seed", ylabel="Change in error (degrees)")
        ax.axhline(0, color="#555555", linewidth=.7)
    ax = axes[2]
    close_threshold = 2 * report["metrics"]["match_deg"]
    for name, color, points in (
        ("Closer sources", "#a75032", [p for p in pairs if "weighted_recall" in p and p["minimum_separation_deg"] < close_threshold]),
        ("Separated sources", "#176d79", [p for p in pairs if "weighted_recall" in p and p["minimum_separation_deg"] >= close_threshold]),
    ):
        if points:
            ax.scatter([p["secondary_ratio"] for p in points], [p["weighted_recall"] for p in points],
                       s=20, alpha=.55, color=color, label=name)
    if ax.collections:
        ax.legend(frameon=False)
    ax.axhline(0, color="#555555", linewidth=.7)
    ax.set(title="Multi-source recovery", xlabel="Secondary-to-key energy", ylabel="Change in weighted recall")
    path = output / "paired-metrics.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path
