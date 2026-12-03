"""Compare held-out added-light directions with paired environment resampling."""

import argparse
from pathlib import Path

import numpy as np

from reverse_cinematography.io import read_json, write_json
from reverse_cinematography.sphere import RGB, angular
from scripts.corneal_hires_lightmatch_data import PANORAMAS, ROOT
from scripts.lightmatch_paired_audit import lamp_estimate


def run(root):
    rows = read_json(root / "dataset" / "rows.json")
    known = read_json(PANORAMAS / "panoramas.json")
    capture = {r["id"]: (r["catalog"], r["capture_key"]) for r in known}
    ids = np.flatnonzero([r["phase"] == "test" for r in rows])
    labels = (np.load(root / "dataset" / "weights.npy")[ids] @ RGB) @ np.load(root / "dataset" / "sh_basis.npy")
    actual, _ = lamp_estimate(labels)
    groups = {}
    for index, row_id in enumerate(ids):
        groups.setdefault(capture[rows[row_id]["environment"]], []).append(index)
    errors, metrics = {}, {}
    for p in sorted((root / "runs").glob("*/*/test-report.json")):
        name = f"{p.parent.parent.name}/{p.parent.name}"
        predicted, _ = lamp_estimate(np.load(p.with_name("test-sh.npy")))
        errors[name] = angular(predicted, actual)
        metrics[name] = read_json(p)
    compared = {}
    refs = [v for v in groups.values()]
    rng = np.random.default_rng(993811)
    bootstrap = [np.concatenate([refs[j] for j in draw])
                 for draw in rng.integers(len(refs), size=(2000, len(refs)))]
    for first, second in (("frozen/combined", "frozen/portrait"), ("frozen/eyes", "frozen/portrait"),
                          ("deit/combined", "deit/portrait")):
        if first not in errors or second not in errors:
            continue
        a, b = errors[first], errors[second]
        gain = np.array([np.median(b[idx]) - np.median(a[idx]) for idx in bootstrap])
        compared[f"{first} vs {second}"] = {"median_error_reduction_deg": float(np.median(b)-np.median(a)),
                                             "capture_group_ci95_deg": np.quantile(gain, [.025, .975]).tolist(),
                                             "fraction_of_paired_trials_improved": float(np.mean(a < b))}
    write_json(root / "held-out-comparison.json", {"subject": "027", "test_pairs": len(ids),
                                                   "test_environment_capture_groups": len(refs), "models": metrics,
                                                   "paired_comparisons": compared})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, default=ROOT, nargs="?")
    args = parser.parse_args()
    run(args.root)


if __name__ == "__main__":
    main()
