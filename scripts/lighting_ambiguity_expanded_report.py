"""Score expanded models in native outdoor HDRIs and plot the optimization audit."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from reverse_cinematography.io import read_json, write_json
from scripts.lighting_ambiguity_expanded import INITIALIZATIONS, MODES, NativeRanker, SEED, predict
from scripts.lighting_ambiguity_outdoor import summarize
from scripts.lighting_ambiguity_physics import accuracy


def external_scores(root, output):
    data_root = root/"outdoor-native"/"evaluation"
    base = read_json(data_root/"scores.json")
    rows, scores = base["rows"], dict(base["accuracy"])
    for fold in range(1, 6):
        folder = data_root/f"fold-{fold}"
        fold_rows = read_json(folder/"rows.json")
        if fold_rows != [row for row in rows if row["fold"]==fold]:
            raise ValueError(f"External row order mismatch in fold {fold}")
        with np.load(folder/"native-inputs.npz") as archive:
            values = {key:torch.from_numpy(archive[key]).cuda() for key in archive.files}
        indices = torch.arange(len(fold_rows), device="cuda")
        configs = [(init, mode) for init in INITIALIZATIONS for mode in MODES]
        configs += [("scratch","raw"), ("scratch","ray")]
        for init, mode in configs:
            name = f"{init} {mode}"
            path = root/"expanded"/"runs"/f"fold-{fold}"/f"{init}-{mode}.pt"
            state = torch.load(path, map_location="cpu", weights_only=True)
            model = NativeRanker(mode, values["candidates"].shape[-1], init).cuda().to(memory_format=torch.channels_last)
            model.load_state_dict(state["weights"])
            chosen = accuracy(predict(model, values, mode, indices))
            scores.setdefault(name, []).extend(chosen.tolist())
    write_json(output/"native-outdoor-scores.json", {"rows":rows, "accuracy":scores})
    summarize(rows, scores, output/"native-outdoor-report.json")


def optimizer_audit(output, report, lamps):
    audit = {}
    for init in INITIALIZATIONS:
        for mode in MODES:
            torch.manual_seed(SEED)
            initial = NativeRanker(mode, lamps, init)
            encoder_params = {name:value.detach() for name, value in initial.named_parameters()
                              if name.startswith("face.")}
            for fold, progress in enumerate(report["training"], 1):
                name = f"{init} {mode}"
                path = output/f"fold-{fold}"/f"{init}-{mode}.pt"
                state = torch.load(path, map_location="cpu", weights_only=True)
                differences = {key:(state["weights"][key]-value).abs().mean().item()
                               for key, value in encoder_params.items()}
                if any(not np.isfinite(value) or value <= 0 for value in differences.values()):
                    raise ValueError(f"Missing or invalid encoder parameter changes in {path}")
                lines = progress[name]["history"]
                audit.setdefault(name, []).append({
                    "fold":fold, "updates":progress[name]["updates"], "seconds":progress[name]["seconds"],
                    "selected_epoch":progress[name]["best_epoch"],
                    "encoder_parameter_tensors_changed":len(differences),
                    "first_convolution_mean_absolute_change":differences["face.conv1.weight"],
                    "first_training_bce":lines[0]["train_bce"], "last_training_bce":lines[-1]["train_bce"],
                    "best_validation_bce":min(row["val_bce"] for row in lines),
                    "last_validation_bce":lines[-1]["val_bce"],
                })
    write_json(output/"weight-update-audit.json", audit)


def training_curves(report, output):
    titles = {"face": "Masked face", "face+raw": "Face + raw iris", "face+ray": "Face + traced rays"}
    colors = {"face": "#514c64", "face+raw": "#b05830", "face+ray": "#126969"}
    figure, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    figure.subplots_adjust(left=.12, right=.97, bottom=.10, top=.80, wspace=.22, hspace=.22)
    figure.suptitle("End-to-end training on native face pixels", y=.975, fontsize=21, fontweight="bold")
    figure.text(.5, .923, "Median and range across five held-out folds", ha="center", fontsize=13)
    legend = {}
    for column, initialization in enumerate(INITIALIZATIONS):
        axes[0, column].set_title({"scratch":"Random initialization", "imagenet":"ImageNet initialization"}[initialization],
                                  fontsize=15, fontweight="semibold")
        for row, (metric, label) in enumerate((("train_bce", "Training loss"), ("val_bce", "Validation loss"))):
            axis = axes[row, column]
            if column == 0:
                axis.set_ylabel(label, fontsize=14)
            if row == 1:
                axis.set_xlabel("Epoch", fontsize=14)
                axis.axhline(np.log(2), color="#a5a4ab", ls=":", label="Chance loss")
            for mode in MODES:
                histories = [fold[f"{initialization} {mode}"]["history"] for fold in report["training"]]
                epoch = [item["epoch"] for item in histories[0]]
                ranks = np.array([[item[metric] for item in history] for history in histories])
                median = np.median(ranks, axis=0)
                line, = axis.plot(epoch, median, lw=2.2, color=colors[mode])
                axis.fill_between(epoch, ranks.min(axis=0), ranks.max(axis=0), color=colors[mode], alpha=.1)
                legend.setdefault(titles[mode], line)
            axis.spines[["top", "right"]].set_visible(False)
            axis.grid(axis="y", alpha=.2)
            axis.tick_params(labelsize=12)
            last = len(epoch)
            axis.set_xticks(np.unique(np.rint(np.linspace(1, last, 6)).astype(int)))
            if row == 0:
                axis.set_ylim(bottom=0)
    figure.legend(legend.values(), legend.keys(), loc="upper center", bbox_to_anchor=(.5, .89), ncol=3,
                  frameon=False, fontsize=12)
    figure.savefig(output, dpi=160, facecolor="white")
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.allow_tf32 = True
    root = args.study.resolve()
    output = root/"expanded"/"runs"
    measured = read_json(output/"report.json")
    optimizer_audit(output, measured, len(read_json(root/"protocol.json")["lamp_names"]))
    training_curves(measured, output/"training-curves.png")
    external_scores(root, output)


if __name__ == "__main__":
    main()
