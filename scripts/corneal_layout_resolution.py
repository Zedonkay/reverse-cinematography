"""Score trained layout classifiers under matched eye resampling and occlusion."""

import argparse
from pathlib import Path

import numpy as np
import torch

from reverse_cinematography.io import read_json, write_json
from reverse_cinematography.sphere import xyz
from scripts.corneal_source_report import crossed_interval
from scripts.lighting_ambiguity_expanded import INITIALIZATIONS, MODES, NativeRanker, predict
from scripts.lighting_ambiguity_physics import accuracy, template_kernel


@torch.inference_mode()
def evaluate(root, fold, kernel):
    folder = root / "expanded" / "data" / f"fold-{fold}"
    runs = root / "expanded" / "runs" / f"fold-{fold}"
    report = read_json(runs / "held-out.json")
    rows = read_json(folder / "rows.json")
    indices = np.flatnonzero([r["split"] == "test" for r in rows])
    selected = [{**rows[i], "environment": str(rows[i]["scene"])} for i in indices]
    if len(selected) != len(report["test"]):
        raise ValueError("Held-out row count changed")
    data = {"face": torch.from_numpy(np.load(folder / "face.npy", mmap_mode="r")[indices]).cuda(),
            "candidates": torch.from_numpy(np.load(folder / "layouts.npy")[indices] @ kernel).cuda()}
    at = torch.arange(len(indices), device="cuda")
    values = {}
    for mode in MODES:
        representation = mode.split("+")[-1]
        settings = ("native", "quarter", "occluded") if mode != "face" else ("native",)
        if mode != "face":
            for setting in settings:
                path = folder / f"{representation}-{setting}.npy"
                data[setting] = torch.from_numpy(np.load(path, mmap_mode="r")[indices]).cuda()
        for initialization in INITIALIZATIONS:
            state = torch.load(runs / f"{initialization}-{mode}.pt", map_location="cpu", weights_only=True)
            model = NativeRanker(mode, len(kernel), initialization).cuda().to(memory_format=torch.channels_last)
            model.load_state_dict(state["weights"])
            name = f"{initialization} {mode}"
            values[name] = {condition: accuracy(predict(model, data, mode, at, condition)) for condition in settings}
    return selected, values


def run(root, output, folds):
    spec = read_json(root / "protocol.json")
    directions = xyz(*np.deg2rad(np.asarray(spec["lamp_degrees"]).T))
    kernel = template_kernel(directions, directions, 8)
    all_rows, all_results = [], []
    for fold in folds:
        rows, values = evaluate(root, fold, kernel)
        all_rows.extend(rows)
        all_results.append(values)
    metrics = {}
    for method, comparisons in all_results[0].items():
        native = np.concatenate([result[method]["native"] for result in all_results])
        metrics[method] = {}
        for condition in comparisons:
            values = np.concatenate([result[method][condition] for result in all_results])
            metrics[method][condition] = {"accuracy": float(values.mean()),
                                         "change_vs_native": crossed_interval(values - native, all_rows)}
    write_json(output, {"folds": folds, "test_pairs": len(all_rows), "results": metrics,
                        "scope": "Inference perturbation on held-out photos. Face pixels and model weights are fixed."})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--folds", nargs="+", type=int, choices=range(1, 6), default=[1])
    args = parser.parse_args()
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("high")
    run(args.root, args.output, args.folds)


if __name__ == "__main__":
    main()
