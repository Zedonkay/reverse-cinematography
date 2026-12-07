"""Run the complete LightMatch two-phase budget on the native Laval–POLAR adaptation."""

import argparse
from pathlib import Path
from time import monotonic

import numpy as np
from safetensors.torch import load_file
import timm
import torch
from torch import nn
from torch.nn import functional as F

from reverse_cinematography.io import file_hash, product, read_json, workspace_lock, write_json
from reverse_cinematography.model import checkpoint, lock
from reverse_cinematography.sphere import angular
from scripts.cornea_tasks_data import rng
from scripts.cornea_tasks_study import paired_bootstrap
from scripts.lighting_modalities import autocast, patches
from scripts.lightmatch_paired_audit import MODEL, REVISION, SIZE, LightingHead, compare, lamp_estimate, snapshot_download
from scripts.paper_scale_lightmatch_data import GRID, PATCH
from scripts.train_native_laval import NativePatchProjection


PHASES = (("base", 20, 3e-4), ("adaptation", 4, 1e-4))
INPUTS = {"portrait":("portrait",), "cornea":("cornea",), "combined":("portrait","cornea")}
BATCH = 16
MICRO = 4


def encoder(weights):
    network = timm.create_model("vit_base_patch16_dinov3", pretrained=False, num_classes=0, img_size=SIZE)
    if weights is not None:
        network.load_state_dict(load_file(weights), strict=True)
    network.patch_embed = NativePatchProjection(network.patch_embed, network.dynamic_img_size)
    # Activation checkpointing keeps both views of a paired, two-modality fit on a single 24 GB GPU.
    if weights is None:
        network.set_grad_checkpointing()
    return network.cuda()


def encode(network, raw, modality):
    raw = raw.flatten(0, 1).float()/255.
    if modality == "cornea":
        padded = F.pad(raw, (0,0,raw.shape[-2]//2,raw.shape[-2]//2))
        pixels = F.interpolate(padded, (SIZE,SIZE), mode="bilinear", align_corners=False)
        return patches(network, pixels)
    shape = (1, 1, 3, PATCH**2)
    mean = raw.new_tensor([.485,.456,.406]).reshape(1,1,3,1)
    std = raw.new_tensor([.229,.224,.225]).reshape(1,1,3,1)
    normalized = (raw.reshape(len(raw), GRID**2, *shape[-2:])-mean)/std
    tokens = network.forward_features(normalized.flatten(2))
    return tokens[:, network.num_prefix_tokens:]


def input_path(data, person, name, fold):
    return data/person/("portrait.npy" if name == "portrait" else f"cornea-fold-{fold}.npy")


@torch.inference_mode()
def cache_features(data, feature_root, people, modality, fold, weights):
    feature = "portrait" if modality == "portrait" else f"cornea-fold-{fold}"
    destinations = {}
    network = None
    weights_hash = file_hash(weights)
    for person in people:
        source = input_path(data, person, modality, fold)
        destination = feature_root/feature/person
        inputs = read_json(source.parent/"provenance.json")
        spec = {"source":inputs["signature"], "code":file_hash(__file__), "feature":feature,
                "weights":weights_hash}
        with product(destination, spec) as work:
            if work is not None:
                if network is None:
                    network = encoder(weights).eval()
                raw = np.load(source, mmap_mode="r")
                table = np.lib.format.open_memmap(work/"features.npy", "w+", dtype=np.float16,
                                                   shape=(len(raw),2,GRID**2,768))
                with autocast("cuda"):
                    for start in range(0, len(raw), 16):
                        values = torch.from_numpy(raw[start:start+16].copy()).cuda()
                        tokens = encode(network, values, modality).cpu().to(torch.float16).numpy()
                        table[start:start+16] = tokens.reshape(len(values), 2, GRID**2, 768)
                table.flush()
                print(f"Cached frozen {feature} for {person} ({len(raw)} pairs)", flush=True)
        destinations[person] = destination/"features.npy"
    return destinations


def metadata(data_path, fold, people):
    training = set(fold["train_people"])
    held_out = set(fold["test_people"])
    if training & held_out or set(people) != training | held_out:
        raise ValueError("Identity roster intersects or misses known people")
    records, labels, identifiers = [], [], []
    parts = {name:[] for name in ("train","adapt","val","test")}
    for index, person in enumerate(people):
        captured = read_json(data_path/person/"rows.json")
        measured = np.load(data_path/person/"sh.npy")
        if measured.shape != (len(captured),2,9):
            raise ValueError(f"Target shape changed for {person}")
        for local, row in enumerate(captured):
            if person in training and row["stage"] == "adaptation":
                split = "adapt"
            elif person in training and row["split"] in ("train","val"):
                split = row["split"]
            elif person in held_out and row["split"] == "test":
                split = "test"
            else:
                continue
            parts[split].append(len(records))
            records.append(row)
            identifiers.append((index, local))
            labels.append(measured[local])
    scenes = [{records[i]["panorama"] for i in parts[k]} for k in ("train","val","test")]
    if len(set.union(*scenes)) != sum(map(len, scenes)):
        raise ValueError("Validation or test environment reused for training")
    if len(parts["adapt"]) != 1500 or len(parts["train"]) < 4000:
        raise ValueError("Incomplete full-data cohort, cannot run paper-scale training")
    replay = rng("paper-scale-replay").choice(parts["train"], 2000, replace=False)
    parts["adapt"] = np.r_[parts["adapt"], replay]
    return records, np.asarray(labels), np.asarray(identifiers), {name:np.asarray(ids) for name, ids in parts.items()}


class PairBatches:
    def __init__(self, data, people, modalities, fold, frozen, features, identifiers):
        self.indices = identifiers
        self.tables = {}
        for modality in modalities:
            paths = features[modality] if frozen else {person:input_path(data,person,modality,fold) for person in people}
            self.tables[modality] = [np.load(paths[person], mmap_mode="r") for person in people]

    def take(self, ids):
        people, local = self.indices[ids].T
        output = {}
        for name, tables in self.tables.items():
            result = np.empty((len(ids), *tables[0].shape[1:]), dtype=tables[0].dtype)
            for person in np.unique(people):
                rows = np.flatnonzero(people == person)
                result[rows] = tables[person][local[rows]]
            output[name] = torch.from_numpy(result).cuda()
        return output


class Estimator(nn.Module):
    def __init__(self, frozen):
        super().__init__()
        self.image = None if frozen else encoder(None)
        self.head = LightingHead().cuda()

    def forward(self, arrays):
        tokens = [value.flatten(0, 1) if self.image is None else encode(self.image, value, name)
                  for name, value in arrays.items()]
        return self.head(torch.cat(tokens, dim=1)).reshape(-1,2,9)


@torch.inference_mode()
def predict(model, dataset, indices):
    model.eval()
    estimates = []
    with autocast("cuda"):
        for group in np.array_split(indices, (len(indices)+MICRO-1)//MICRO):
            estimates.append(model(dataset.take(group)).cpu().numpy())
    return np.concatenate(estimates)


def run_case(directory, labels, rows, parts, dataset, frozen, name):
    torch.manual_seed(0)
    model = Estimator(frozen)
    target = torch.from_numpy(labels).cuda()
    adaptation = torch.tensor([row["stage"] == "adaptation" for row in rows], device="cuda")
    state_path = directory/"latest.pt"
    if state_path.is_file():
        state = torch.load(state_path, map_location="cpu", weights_only=True)
        model.load_state_dict(state["weights"])
        history, updates = state["history"], state["updates"]
    else:
        state, history, updates = {}, [], 0
    for phase, duration, lr in PHASES:
        completed = sum(entry["phase"] == phase for entry in history)
        if completed >= duration:
            continue
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=.01, fused=True)
        if completed:
            optimizer.load_state_dict(state["optimizer"])
        elif phase == "adaptation":
            best_base = torch.load(directory/"best-base.pt", map_location="cpu", weights_only=True)
            model.load_state_dict(best_base["weights"])
        ids = parts["train" if phase == "base" else "adapt"]
        best = min((entry["validation_loss"] for entry in history if entry["phase"] == phase), default=float("inf"))
        for epoch in range(completed+1, duration+1):
            model.train()
            start_time = monotonic()
            shuffled = rng("paper-scale-training", phase, epoch).permutation(ids)
            accumulated = torch.zeros((), device="cuda")
            for start in range(0, len(shuffled), BATCH):
                batch = shuffled[start:start+BATCH]
                optimizer.zero_grad(set_to_none=True)
                for offset in range(0, len(batch), MICRO):
                    group = batch[offset:offset+MICRO]
                    with autocast("cuda"):
                        prediction = model(dataset.take(group))
                        square = (prediction-target[group]).square()
                        low_order = square[..., :4].mean(dim=(1,2))
                        full_order = square.mean(dim=(1,2))
                        loss = torch.where(adaptation[group], low_order, full_order).sum()/len(batch)
                    loss.backward()
                    accumulated += loss.detach()*len(batch)
                nn.utils.clip_grad_norm_(model.parameters(), 2.)
                optimizer.step()
                updates += 1
            scored = predict(model, dataset, parts["val"])
            difference = scored-labels[parts["val"]]
            objective = float(np.mean(difference**2))
            train_objective = float(accumulated.item()/len(ids))
            if not np.isfinite(objective) or not np.isfinite(train_objective):
                raise ValueError(f"Nonfinite training result in {name}")
            history.append({"phase":phase, "epoch":epoch, "train_pairs":len(ids), "updates":updates,
                            "train_loss":train_objective, "validation_loss":objective, "seconds":monotonic()-start_time})
            if objective < best:
                best = objective
                checkpoint(directory/f"best-{phase}.pt", {"weights":model.state_dict(), "epoch":epoch})
            checkpoint(state_path, {"weights":model.state_dict(), "optimizer":optimizer.state_dict(),
                                    "history":history, "updates":updates})
            write_json(directory/"progress.json", history)
            print(f"{name} {phase} {epoch}/{duration} {len(ids)} pairs {updates} updates "
                  f"train {train_objective:.6f} val {objective:.6f} {history[-1]['seconds']:.1f}s", flush=True)
    results = {}
    test = parts["test"]
    for phase, _, _ in PHASES:
        best = torch.load(directory/f"best-{phase}.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(best["weights"])
        estimate = predict(model, dataset, test)
        results[phase] = {"best_epoch":best["epoch"], **compare(estimate, [rows[i] for i in test])}
        np.save(directory/f"test-estimates-{phase}.npy", estimate)
    write_json(directory/"results.json", {"held_out_pairs":len(test), "metrics":results,
                                        "trainable_parameters":sum(p.numel() for p in model.parameters()),
                                        "updates":updates, "history":history})


def summarize(output, data, protocol, people, regimes, modalities):
    methods = {}
    tests = []
    for fold, roster in enumerate(protocol["folds"]):
        rows, _labels, _identifiers, parts = metadata(data, roster, people)
        selected = [rows[i] for i in parts["test"]]
        truth = np.asarray([r["continuous"] for r in selected])
        tests.extend(selected)
        for regime in regimes:
            for mode in modalities:
                key = f"{regime} {mode}"
                folder = output/f"fold-{fold}"/regime/mode
                result = read_json(folder/"results.json")
                latest = np.load(folder/"test-estimates-adaptation.npy")
                forecast, _ = lamp_estimate(latest[..., :4])
                arm = methods.setdefault(key, {"folds":[], "error":[]})
                arm["folds"].append({k:result[k] for k in ("metrics","updates","trainable_parameters")})
                arm["error"].extend(angular(forecast, truth).tolist())
    selector = {"all":np.ones(len(tests), dtype=bool)}
    selector.update({catalog:np.array([row["catalog"]==catalog for row in tests]) for catalog in ("indoor","outdoor")})
    evaluation = {}
    for name, selection in selector.items():
        cohort = [{"person":row["person"], "environment":row["panorama"]}
                  for row, selected in zip(tests, selection, strict=True) if selected]
        errors = {method:np.asarray(result["error"])[selection] for method, result in methods.items()}
        accuracy = {method:{"median_degrees":float(np.median(values)), "mean_degrees":float(values.mean()),
                            "within_15_degrees":float(np.mean(values <= 15))} for method, values in errors.items()}
        paired = {}
        for regime in regimes:
            baseline = f"{regime} portrait"
            if baseline in errors:
                for modality in ("cornea","combined"):
                    comparison = f"{regime} {modality}"
                    if comparison in errors:
                        paired[f"{comparison} vs {baseline}"] = paired_bootstrap(errors[comparison]-errors[baseline],
                                                                                cohort, 95)
        evaluation[name] = {"pairs":len(cohort), "unique_panoramas":len({row["environment"] for row in cohort}),
                            "metrics":accuracy, "difference_in_mean_degrees":paired}
    write_json(output/"report.json", {
        "held_out_people":len({row["person"] for row in tests}), "held_out_pairs":len(tests), "results":evaluation,
        "per_fold":{key:result["folds"] for key, result in methods.items()},
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("--regimes", nargs="+", choices=("frozen","scratch"), default=("frozen","scratch"))
    parser.add_argument("--modalities", nargs="+", choices=INPUTS.keys(), default=tuple(INPUTS))
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    study = args.study.resolve()
    data = study/"pairs"
    output = study/"runs"
    protocol = read_json(data/"protocol.json")
    people = sorted(protocol["folds"][0]["train_people"]+protocol["folds"][0]["test_people"])
    location = snapshot_download(MODEL, revision=REVISION, allow_patterns=["model.safetensors"], local_files_only=True)
    weights = Path(location)/"model.safetensors"
    with workspace_lock(output):
        lock(output/"protocol.json", {"code":file_hash(__file__), "data":file_hash(data/"protocol.json"),
                                      "pretrained_backbone":file_hash(weights), "phases":[list(p) for p in PHASES],
                                      "batch":BATCH, "microbatch":MICRO, "seed":0})
        for regime in args.regimes:
            frozen = regime == "frozen"
            for fold, roster in enumerate(protocol["folds"]):
                rows, labels, indices, parts = metadata(data, roster, people)
                print(f"{regime} fold {fold}: "+str({key:len(ids) for key, ids in parts.items()}), flush=True)
                features = {}
                for mode in args.modalities:
                    target = output/f"fold-{fold}"/regime/mode
                    if (target/"results.json").is_file():
                        continue
                    for modality in INPUTS[mode]:
                        if frozen and modality not in features:
                            features[modality] = cache_features(data, study/"frozen-tokens", people, modality, fold, weights)
                    dataset = PairBatches(data, people, INPUTS[mode], fold, frozen, features, indices)
                    run_case(target, labels, rows, parts, dataset, frozen, f"{regime}/fold-{fold}/{mode}")
        summarize(output, data, protocol, people, args.regimes, args.modalities)


if __name__ == "__main__":
    main()
