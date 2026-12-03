"""Fit independent portrait, iris, and optical models on localized-source trials."""

import argparse
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import ResNet18_Weights, resnet18

from reverse_cinematography.io import file_hash, read_json, workspace_lock, write_json
from reverse_cinematography.model import checkpoint, lock
from scripts import cornea_tasks_data as optics
from scripts.corneal_source_data import EXTRA, REPLAY, SIZE
from scripts.corneal_source_report import accuracy, lamp_directions, summarize
from scripts.lighting_ambiguity_physics import template_kernel
from scripts.paper_scale_lightmatch_train import PHASES, BATCH


MODES = ("explicit-cornea", "implicit-iris", "portrait", "hybrid", "implicit-hybrid")


def portrait_encoder(pretrained):
    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
    for parent in model.modules():
        for name, child in parent.named_children():
            if isinstance(child, nn.BatchNorm2d):
                replacement = nn.GroupNorm(16, child.num_features)
                with torch.no_grad():
                    replacement.weight.copy_(child.weight)
                    replacement.bias.copy_(child.bias)
                setattr(parent, name, replacement)
    model.avgpool = nn.AdaptiveAvgPool2d((2,2))
    model.fc = nn.Sequential(nn.Linear(2048,128),nn.LayerNorm(128),nn.GELU())
    return model


class ApertureEncoder(nn.Sequential):
    def __init__(self):
        super().__init__(
            nn.Conv2d(6,32,5,padding=2), nn.GroupNorm(8,32), nn.GELU(),
            nn.Conv2d(32,48,3,stride=2,padding=1), nn.GroupNorm(8,48), nn.GELU(),
            nn.Conv2d(48,64,3,stride=2,padding=1), nn.GroupNorm(8,64), nn.GELU(),
            nn.AdaptiveAvgPool2d((4,4)), nn.Flatten(), nn.Linear(1024,128), nn.LayerNorm(128), nn.GELU())


class ConditionalEvidence(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.rank = nn.Sequential(nn.Linear(width+128,192),nn.LayerNorm(192),
                                  nn.GELU(),nn.Linear(192,64),nn.GELU(),nn.Linear(64,1))

    def forward(self, image, hypotheses):
        image = image[:, :, None].expand(-1,-1,2,-1)
        hypotheses = hypotheses[:, None].expand(-1,2,-1,-1)
        score = self.rank(torch.cat((image,hypotheses),dim=-1)).squeeze(-1)
        return (score[:,:,0]-score[:,:,1]).float()


class SourceDetector(nn.Module):
    def __init__(self, mode, lamps, pretrained):
        super().__init__()
        self.has_photo = mode in ("portrait","hybrid","implicit-hybrid")
        self.has_eye = mode!="portrait"
        self.explicit = mode in ("explicit-cornea","hybrid")
        self.hypothesis = nn.Sequential(nn.Linear(lamps,128),nn.LayerNorm(128),nn.GELU())
        if self.has_photo:
            self.photo = portrait_encoder(pretrained)
            self.face_score = ConditionalEvidence(128)
            self.register_buffer("mean",torch.tensor([.485,.456,.406]).reshape(1,3,1,1))
            self.register_buffer("std",torch.tensor([.229,.224,.225]).reshape(1,3,1,1))
        if self.has_eye:
            self.eye = ApertureEncoder()
            self.eye_score = ConditionalEvidence(128)
        if self.has_photo and self.has_eye:
            self.fuse = ConditionalEvidence(256)
        self.mode = mode

    def forward(self, inputs):
        options = self.hypothesis(inputs["query"])
        outputs = {}
        if self.has_photo:
            photo = inputs["photo"].flatten(0,1).contiguous(memory_format=torch.channels_last)
            features = self.photo((photo-self.mean)/self.std).reshape(-1,2,128)
            outputs["portrait"] = self.face_score(features,options)
        if self.has_eye:
            eyes = self.eye(inputs["eye"].flatten(0,1)).reshape(-1,2,128)
            shifted = self.eye_score(eyes,options)
            if self.explicit:
                # Constrain learned corrections to ambiguous optical measurements.
                outputs["cornea"] = 8*inputs["optic"] + 2*torch.tanh(shifted)
            else:
                outputs["cornea"] = shifted
        if self.has_photo and self.has_eye:
            joined = self.fuse(torch.cat((features,eyes),dim=-1),options)
            outputs["main"] = outputs["cornea"] + 2*torch.tanh(joined) if self.explicit else joined
        else:
            outputs["main"] = outputs["portrait" if self.has_photo else "cornea"]
        return outputs


def load_fold(path, people, kernel):
    rows = read_json(path/"rows.json")
    part = {name:np.flatnonzero([row["split"]==name for row in rows])
            for name in ("train","adapt","val","test")}
    for field in ("person","family","environment"):
        counts = [{rows[i][field] for i in part[name]} for name in ("train","val","test")]
        if len(set.union(*counts)) != sum(map(len,counts)):
            raise ValueError(f"Validation or test {field} overlaps training in {path}")
    if tuple(map(len,part.values()))!=(9155,EXTRA,1550,1485):
        raise ValueError(f"Paper-scale cohort sizing changed for {path}")
    part["adapt"] = np.r_[part["adapt"],optics.rng("localized-replay").choice(part["train"],REPLAY,replace=False)]
    position = {name:i for i,name in enumerate(people)}
    indices = np.array([position[r["person"]] for r in rows])
    queries = np.load(path/"queries.npy")
    np.testing.assert_allclose(queries.sum(axis=-1),1,atol=1e-6)
    tensors = {
        "query":torch.from_numpy(queries @ kernel).cuda(),
        "radiance":torch.from_numpy(np.load(path/"radiance.npy")).cuda().half(),
        "optic":torch.from_numpy(np.load(path/"optical.npy")[:,:,0].copy()).cuda(),
    }
    for name in ("raw","ray"):
        tensors[name] = torch.from_numpy(np.load(path/f"{name}.npy")).cuda()
    return rows,part,indices,tensors


@torch.no_grad()
def render(indices, people, arrays, portraits):
    values = torch.empty((len(indices),2,3,SIZE,SIZE),dtype=torch.float32,device="cuda")
    with torch.autocast("cuda",enabled=False):
        for person in np.unique(people[indices]):
            local = np.flatnonzero(people[indices]==person)
            light = arrays["radiance"][indices[local]].flatten(0,1).permute(2,0,1)
            rgb = (light @ portraits[person]).permute(1,0,2).reshape(len(local),2,3,SIZE,SIZE).float().clamp_(0,1)
            values[local] = torch.where(rgb<=.0031308,12.92*rgb,1.055*rgb.pow(1/2.4)-.055)
    return values


def batch(model, ids, people, values, portraits):
    data = {"query":values["query"][ids]}
    if model.has_photo:
        data["photo"] = render(ids,people,values,portraits)
    if model.has_eye:
        name = "ray" if model.explicit else "raw"
        data["eye"] = values[name][ids]
        if model.explicit:
            data["optic"] = values["optic"][ids]
    return data


@torch.inference_mode()
def predict(model, ids, people, values, portraits):
    model.eval()
    output = []
    for block in np.array_split(ids,(len(ids)+BATCH-1)//BATCH):
        with torch.autocast("cuda",dtype=torch.bfloat16):
            output.append(model(batch(model,block,people,values,portraits))["main"].cpu().numpy())
    return np.concatenate(output)


def batches(ids, people, phase, epoch):
    rng = optics.rng("localized-source-optimizer",phase,epoch)
    ordered = np.concatenate([rng.permutation(ids[people[ids]==who]) for who in rng.permutation(np.unique(people[ids]))])
    groups = [ordered[i:i+BATCH] for i in range(0,len(ordered),BATCH)]
    return [groups[i] for i in rng.permutation(len(groups))]


def train(model, parts, people, values, portraits, output, heading):
    latest = output/"latest.pt"
    if latest.is_file():
        saved = torch.load(latest,map_location="cpu",weights_only=True)
        model.load_state_dict(saved["weights"])
        history,updates = saved["history"],saved["updates"]
    else:
        saved,history,updates = {},[],0
    answer = torch.tensor([1.,0.],device="cuda")
    for phase,epochs,lr in PHASES:
        completed = sum(item["phase"]==phase for item in history)
        if completed == epochs:
            continue
        optimizer = torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=.01,fused=True)
        if completed:
            optimizer.load_state_dict(saved["optimizer"])
        elif phase=="adaptation":
            base = torch.load(output/"best-base.pt",map_location="cpu",weights_only=True)
            model.load_state_dict(base["weights"])
        best = min((item["val_loss"] for item in history if item["phase"]==phase),default=float("inf"))
        ids = parts["train" if phase=="base" else "adapt"]
        for epoch in range(completed+1,epochs+1):
            begin = monotonic()
            model.train()
            accum = torch.zeros((),device="cuda")
            for block in batches(ids,people,phase,epoch):
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda",dtype=torch.bfloat16):
                    scored = model(batch(model,block,people,values,portraits))
                    y = answer.expand_as(scored["main"])
                    loss = F.binary_cross_entropy_with_logits(scored["main"],y)
                    if model.has_photo and model.has_eye:
                        # Separate supervision makes each evidence branch useful on its own.
                        loss = loss+.25*F.binary_cross_entropy_with_logits(scored["portrait"],y)
                        loss = loss+.15*F.binary_cross_entropy_with_logits(scored["cornea"],y)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(),2.)
                optimizer.step()
                accum += loss.detach()*len(block)
                updates += 1
            estimate = predict(model,parts["val"],people,values,portraits)
            val = float(np.logaddexp(0,-estimate*[1,-1]).mean())
            objective = float(accum.item()/len(ids))
            if not np.isfinite(objective) or not np.isfinite(val):
                raise ValueError(f"Nonfinite training result for {heading}")
            item = {"phase":phase,"epoch":epoch,"updates":updates,"seconds":monotonic()-begin,"val_loss":val,
                    "train_loss":objective,"val_accuracy":float(accuracy(estimate).mean())}
            history.append(item)
            if val < best:
                best = val
                checkpoint(output/f"best-{phase}.pt",{"weights":model.state_dict(),"epoch":epoch})
            checkpoint(latest,{"weights":model.state_dict(),"optimizer":optimizer.state_dict(),"history":history,
                               "updates":updates})
            write_json(output/"progress.json",history)
            print(f"{heading} {phase} {epoch}/{epochs} {updates} updates val {val:.4f} "
                  f"({item['seconds']:.1f}s)",flush=True)
    if updates != 12336:
        raise ValueError(f"Budget changed for {heading}: {updates}")
    results = {}
    for phase,_,_ in PHASES:
        chosen = torch.load(output/f"best-{phase}.pt",map_location="cpu",weights_only=True)
        model.load_state_dict(chosen["weights"])
        pred = predict(model,parts["test"],people,values,portraits)
        np.save(output/f"held-out-{phase}.npy",pred)
        results[phase] = {"selected_epoch":chosen["epoch"],"accuracy":float(accuracy(pred).mean())}
    write_json(output/"result.json",{"history":history,"test":results,"steps":updates,
                                     "parameters":sum(p.numel() for p in model.parameters())})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--initializations",nargs="+",choices=("scratch","imagenet"),default=("scratch","imagenet"))
    parser.add_argument("--modes",nargs="+",choices=MODES,default=MODES)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    root = args.root.resolve()
    protocol = read_json(root/"protocol.json")
    people = sorted({person for fold in protocol["folds"] for subset in fold.values() for person in subset["people"]})
    directions = lamp_directions(protocol)
    kernel = template_kernel(directions,directions,8)
    with workspace_lock(root/"runs"):
        lock(root/"runs"/"protocol.json",{"code":file_hash(__file__),"cohort":file_hash(root/"protocol.json"),
                                         "batch":BATCH,"schedule":[list(p) for p in PHASES],"seed":0})
        uses_portrait = any(mode in ("portrait","hybrid","implicit-hybrid") for mode in args.modes)
        crop_basis = ([torch.from_numpy(np.load(root/"portraits"/f"{person}.npy")).cuda() for person in people]
                      if uses_portrait else [])
        for kind in args.initializations:
            eligible = MODES if kind=="scratch" else ("portrait","hybrid")
            modes = [mode for mode in eligible if mode in args.modes]
            for fold in range(1,len(protocol["folds"])+1):
                folder = f"fold-{fold}"
                _,parts,subjects,tensors = load_fold(root/"trials"/folder,people,kernel)
                for mode in modes:
                    output = root/"runs"/folder/kind/mode
                    if (output/"result.json").is_file():
                        continue
                    torch.manual_seed(0)
                    model = SourceDetector(mode,len(directions),kind=="imagenet").cuda()
                    train(model,parts,subjects,tensors,crop_basis,output,f"{folder}/{kind}/{mode}")
                    del model
                del tensors
                summarize(root)


if __name__ == "__main__":
    main()
