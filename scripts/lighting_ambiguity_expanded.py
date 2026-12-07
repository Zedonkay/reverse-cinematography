"""Train native-resolution image and eye encoders on an expanded ambiguity cohort."""

import argparse
from collections import Counter
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import ResNet18_Weights, resnet18

from reverse_cinematography.io import file_hash, read_json, workspace_lock, write_json
from reverse_cinematography.model import checkpoint, lock
from reverse_cinematography.sphere import xyz
from scripts.cornea_tasks_data import rng
from scripts.cornea_tasks_study import paired_bootstrap
from scripts.lighting_ambiguity_physics import accuracy, template_kernel
from scripts.lighting_ambiguity_study import CandidateRanker, amp
from scripts.lighting_ambiguity_trials import LEVELS


MODES = ("face", "face+raw", "face+ray")
INITIALIZATIONS = ("scratch", "imagenet")
BATCH = 24
SEED = 0


class NativeRanker(CandidateRanker):
    def __init__(self, mode, lamps, initialization):
        super().__init__(mode, lamps, 1)
        if self.face is not None:
            del self.photometry
            weights = ResNet18_Weights.IMAGENET1K_V1 if initialization == "imagenet" else None
            self.face = resnet18(weights=weights)
            self.face.avgpool = nn.AdaptiveAvgPool2d((2, 2))
            self.face.fc = nn.Linear(4*512, 64)
            self.register_buffer("mean", torch.tensor([.485, .456, .406]).reshape(1, 3, 1, 1))
            self.register_buffer("std", torch.tensor([.229, .224, .225]).reshape(1, 3, 1, 1))

    def forward(self, candidates, face=None, eyes=None):
        features = []
        if self.face is not None:
            pixels = face.flatten(0, 1).permute(0, 3, 1, 2).float() / 255.
            features.append(self.face((pixels-self.mean) / self.std))
        if self.eye is not None:
            features.append(self.eye(eyes.flatten(0, 1)))
        image = self.evidence(torch.cat(features, dim=1)).reshape(-1, 2, 1, 64)
        lamps = self.hypothesis(candidates)[:, None]
        interaction = image * lamps
        evidence = torch.cat((image.expand_as(interaction), lamps.expand_as(interaction), interaction), dim=-1)
        scores = self.rank(evidence).squeeze(-1)
        return (scores[:, :, 0] - scores[:, :, 1]).float()


def logits(model, data, mode, ids, eye_override=None):
    eye = eye_override or mode.split("+")[-1]
    return model(data["candidates"][ids],
                 data["face"][ids] if model.face is not None else None,
                 data[eye][ids] if model.eye is not None else None)


@torch.inference_mode()
def predict(model, data, mode, ids, eye_override=None):
    model.eval()
    result = []
    for batch in ids.split(BATCH):
        with amp():
            result.append(logits(model, data, mode, batch, eye_override))
    return torch.cat(result).cpu().numpy()


def fit(model, data, mode, init, parts, epochs, label):
    parameters = [{"params": [p for name, p in model.named_parameters() if not name.startswith("face.")],
                   "lr": .001}]
    if model.face is not None:
        parameters.append({"params": model.face.parameters(), "lr": .0003 if init == "scratch" else .0001})
    opt = torch.optim.AdamW(parameters, weight_decay=.02, fused=True)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=.00001)
    answer = torch.tensor([1., 0.], device="cuda")
    best_loss, best, history, updates = float("inf"), None, [], 0
    torch.cuda.reset_peak_memory_stats()
    started = monotonic()
    for epoch in range(epochs):
        model.train()
        shuffle = rng("native-ranker", SEED, epoch).permutation(len(parts["train"]))
        order = parts["train"][torch.from_numpy(shuffle).cuda()]
        running = torch.zeros((), device="cuda")
        epoch_start = monotonic()
        for ids in order.split(BATCH):
            opt.zero_grad(set_to_none=True)
            with amp():
                pred = logits(model, data, mode, ids)
            loss = F.binary_cross_entropy_with_logits(pred, answer.expand_as(pred))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.)
            opt.step()
            updates += 1
            running += loss.detach()*len(ids)
        schedule.step()
        pred = predict(model, data, mode, parts["val"])
        val_loss = float(np.logaddexp(0, -pred*[1., -1.]).mean())
        train_loss = running.item()/len(order)
        if not np.isfinite(val_loss) or not np.isfinite(train_loss):
            raise ValueError(f"Nonfinite loss in {label} epoch {epoch+1}")
        if val_loss < best_loss:
            best_loss = val_loss
            best = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
        history.append({"epoch":epoch+1, "train_bce":train_loss, "val_bce":val_loss,
                        "val_accuracy":float(accuracy(pred).mean()), "updates":updates,
                        "seconds":monotonic()-epoch_start})
        print(f"{label} epoch {epoch+1:02d}/{epochs}: train {train_loss:.4f}, validation {val_loss:.4f}, "
              f"{updates} updates, {history[-1]['seconds']:.1f}s", flush=True)
    return {"weights":best, "audit":{
        "history":history, "updates":updates, "seconds":monotonic()-started,
        "best_epoch":min(history, key=lambda row:row["val_bce"])["epoch"],
        "trainable_parameters":sum(p.numel() for p in model.parameters() if p.requires_grad),
        "peak_allocated_bytes":torch.cuda.max_memory_allocated(),
    }}


@torch.inference_mode()
def similarity(face, indices):
    ratios = []
    for ids in indices.split(BATCH):
        s = face[ids].flatten(2).float()/255.
        linear = torch.where(s <= .04045, s/12.92, ((s+.055)/1.055).pow(2.4))
        difference = (linear[:, 0]-linear[:, 1]).norm(dim=1)
        average = ((linear[:, 0]+linear[:, 1])/2).norm(dim=1)
        ratios.extend((difference/average.clamp_min(1e-8)).tolist())
    return ratios


def run_fold(folder, output, fold, kernel, epochs):
    rows = read_json(folder/"rows.json")
    indices = {part: np.flatnonzero([row["split"] == part for row in rows]) for part in ("train", "val", "test")}
    for field in ("person", "family", "scene"):
        groups = [{rows[i][field] for i in ids} for ids in indices.values()]
        if len(set.union(*groups)) != sum(map(len, groups)):
            raise ValueError(f"Fold {fold} has overlapping {field}")
    parts = {part:torch.from_numpy(ids).cuda() for part, ids in indices.items()}
    queries = np.load(folder/"layouts.npy")
    np.testing.assert_allclose(queries.sum(axis=-1), 1, atol=1e-6)
    data = {key:torch.from_numpy(np.load(folder/f"{name}.npy")).cuda()
            for key, name in (("face","face"), ("raw","raw-native"), ("ray","ray-native"),
                              ("shuffle","shuffle-native"))}
    data["candidates"] = torch.from_numpy(queries @ kernel).cuda()
    if not torch.all(torch.isfinite(data["candidates"])):
        raise ValueError("Nonfinite candidate layout")
    scores = {"physical rays":accuracy(np.load(folder/"optical.npy")[indices["test"]]).tolist()}
    audit = {}
    configs = [(init, mode) for init in INITIALIZATIONS for mode in MODES]
    configs += [("scratch", "raw"), ("scratch", "ray")]
    for init, mode in configs:
        name = f"{init} {mode}"
        path = output/f"{init}-{mode}.pt"
        torch.manual_seed(SEED)
        model = NativeRanker(mode, queries.shape[-1], init).cuda().to(memory_format=torch.channels_last)
        if not path.is_file():
            checkpoint(path, fit(model, data, mode, init, parts, epochs, f"Fold {fold} {name}"))
        state = torch.load(path, map_location="cpu", weights_only=True)
        model.load_state_dict(state["weights"])
        audit[name] = state["audit"]
        pred = predict(model, data, mode, parts["test"])
        if not np.isfinite(pred).all():
            raise ValueError(f"Nonfinite held-out scores for {name} on fold {fold}")
        scores[name] = accuracy(pred).tolist()
        if mode == "face+ray":
            permutation = predict(model, data, mode, parts["test"], "shuffle")
            scores[f"{name} shuffled at test"] = accuracy(permutation).tolist()
        print(f"Fold {fold} {name}: selected epoch {audit[name]['best_epoch']}, complete", flush=True)
        del model
    rms = {part:similarity(data["face"], parts[part]) for part in ("val", "test")}
    write_json(output/"held-out.json", {
        "test": [{**rows[i], "fold":fold, "face_rms":value} for i, value in zip(indices["test"], rms["test"])],
        "validation_matched_rms":[value for i, value in zip(indices["val"], rms["val"])
                                  if rows[i]["level"] == "face-matched"],
        "sizes":{part:len(ids) for part, ids in indices.items()},
        "scores":scores, "training":audit,
    })


def summarize(output):
    folds = [read_json(output/f"fold-{fold}"/"held-out.json") for fold in range(1, 6)]
    rows = [row for fold in folds for row in fold["test"]]
    scores = {method:np.concatenate([fold["scores"][method] for fold in folds]) for method in folds[0]["scores"]}
    face = np.asarray([row["face_rms"] for row in rows])
    levels = np.asarray([row["level"] for row in rows])
    threshold = np.quantile([rms for fold in folds for rms in fold["validation_matched_rms"]], 1/3)
    masks = {"all":np.ones(len(rows), dtype=bool), **{level:levels == level for level in LEVELS},
             "most similar":(levels == "face-matched") & (face <= threshold)}
    comparisons = [(f"{init} {mode}", f"{init} face") for init in INITIALIZATIONS
                   for mode in ("face+raw", "face+ray")]
    comparisons += [(f"{init} face+ray", f"{init} face+raw") for init in INITIALIZATIONS]
    comparisons += [(f"{init} face+ray", f"{init} face+ray shuffled at test") for init in INITIALIZATIONS]
    comparisons += [("physical rays", "imagenet face"), ("physical rays", "scratch face"),
                    ("scratch ray", "scratch raw")]
    metrics = {}
    for setting, include in masks.items():
        groups = [{"person":row["person"], "environment":str(row["family"])} for row, use in zip(rows, include) if use]
        metrics[setting] = {
            "pairs":len(groups), "people":len({row["person"] for row in groups}),
            "family_sizes":dict(Counter(row["environment"] for row in groups)),
            "median_face_rms":float(np.median(face[include])),
            "accuracy":{method:float(values[include].mean()) for method, values in scores.items()},
            "paired":{f"{a} vs {b}":paired_bootstrap((scores[a]-scores[b])[include], groups, SEED)
                      for a, b in comparisons},
        }
    write_json(output/"report.json", {
        "panoramas":len({row["scene"] for row in rows}), "validation_face_rms_threshold":float(threshold),
        "fold_sizes":[fold["sizes"] for fold in folds], "results":metrics,
        "training":[fold["training"] for fold in folds],
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("--epochs", type=int, default=12)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.allow_tf32 = True
    study = args.study.resolve()
    data = study/"expanded"/"data"
    output = study/"expanded"/"runs"
    protocol = read_json(study/"protocol.json")
    directions = xyz(*np.deg2rad(np.asarray(protocol["lamp_degrees"]).T))
    kernel = template_kernel(directions, directions, 8)
    with workspace_lock(output):
        lock(output/"protocol.json", {"code":file_hash(__file__), "data":file_hash(data/"protocol.json"),
                                      "epochs":args.epochs, "batch":BATCH, "seed":SEED,
                                      "candidate_head":file_hash(Path(__file__).with_name("lighting_ambiguity_study.py"))})
        for fold in range(1, 6):
            folder = output/f"fold-{fold}"
            if not (folder/"held-out.json").is_file():
                run_fold(data/f"fold-{fold}", folder, fold, kernel, args.epochs)
        summarize(output)


if __name__ == "__main__":
    main()
