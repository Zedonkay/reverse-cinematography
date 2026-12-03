"""Train separate fixation-target predictors using whole portraits or native-derived eye evidence."""

import argparse
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from reverse_cinematography.io import file_hash, read_json, workspace_lock, write_json
from reverse_cinematography.model import checkpoint, lock
from reverse_cinematography.sphere import angular
from scripts.columbia_gaze import GRID, TARGETS
from scripts.cornea_tasks_data import rng
from scripts.corneal_source_train import ApertureEncoder, portrait_encoder


MODES = ("anatomy","iris","portrait","combined")
BATCH = 16
EPOCHS = 52


class TargetModel(nn.Module):
    def __init__(self,name):
        super().__init__()
        self.name=name
        self.face=portrait_encoder(False) if name in ("portrait","combined") else None
        self.iris=ApertureEncoder() if name in ("iris","combined") else None
        self.geometry=(nn.Sequential(nn.Linear(8,64),nn.LayerNorm(64),nn.GELU(),nn.Linear(64,128),nn.GELU())
                       if name in ("anatomy","combined") else None)
        width=128*sum(module is not None for module in (self.face,self.iris,self.geometry))
        self.out=nn.Sequential(nn.Linear(width,128),nn.GELU(),nn.Dropout(.15),nn.Linear(128,len(GRID)))
        self.register_buffer("mean",torch.tensor([.485,.456,.406])[None,:,None,None])
        self.register_buffer("std",torch.tensor([.229,.224,.225])[None,:,None,None])

    def forward(self,data,rows):
        streams=[]
        if self.face is not None:
            image=data["portrait"][rows].permute(0,3,1,2).float()/255
            streams.append(self.face((image-self.mean)/self.std))
        if self.iris is not None:
            image=data["eyes"][rows].permute(0,1,4,2,3).flatten(1,2).float()/255
            streams.append(self.iris(image))
        if self.geometry is not None:
            streams.append(self.geometry(data["geometry"][rows]))
        return self.out(torch.cat(streams,dim=1)).float()


def mixed_precision():
    return torch.autocast("cuda",dtype=torch.bfloat16)


def objective(logit,ids,truth,target):
    cls=truth[ids]
    ray=F.normalize(logit.softmax(-1)@target,dim=1)
    return F.cross_entropy(logit,cls,label_smoothing=.04)+2*(1-(ray*target[cls]).sum(dim=1)).mean()


@torch.inference_mode()
def predict(model,data,ids):
    model.eval()
    with mixed_precision():
        return torch.cat([model(data,group).cpu() for group in ids.split(BATCH)])


def train(work,mode,data,parts,labels,directions):
    work.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(0)
    model=TargetModel(mode).cuda()
    optimizer=torch.optim.AdamW(model.parameters(),lr=.0003,weight_decay=.02,fused=True)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,EPOCHS,eta_min=.00002)
    state=work/"checkpoint.pt"
    history=[]
    if state.is_file():
        previous=torch.load(state,map_location="cpu",weights_only=True)
        model.load_state_dict(previous["weights"])
        optimizer.load_state_dict(previous["optimizer"])
        schedule.load_state_dict(previous["schedule"])
        history=previous["history"]
    best=min((row["validation"] for row in history),default=float("inf"))
    for epoch in range(len(history)+1,EPOCHS+1):
        start=monotonic()
        model.train()
        order=parts["train"][rng("columbia-budget",epoch).permutation(len(parts["train"]))]
        for ids in order.split(BATCH):
            optimizer.zero_grad(set_to_none=True)
            with mixed_precision():
                prediction=model(data,ids)
            loss=objective(prediction,ids,labels,directions)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),2.)
            optimizer.step()
        schedule.step()
        val=predict(model,data,parts["val"]).cuda()
        value=float(objective(val,parts["val"],labels,directions).item())
        if not np.isfinite(value):
            raise ValueError(f"{mode} produced a nonfinite validation objective")
        history.append({"epoch":epoch,"validation":value,"updates":epoch*((len(order)+BATCH-1)//BATCH),
                        "seconds":monotonic()-start})
        if value<best:
            best=value
            checkpoint(work/"best.pt",{"weights":model.state_dict(),"epoch":epoch})
        checkpoint(state,{"weights":model.state_dict(),"optimizer":optimizer.state_dict(),
                          "schedule":schedule.state_dict(),"history":history})
        if epoch in (1,2,EPOCHS) or epoch%5==0:
            print(mode,history[-1],flush=True)
    winner=torch.load(work/"best.pt",map_location="cpu",weights_only=True)
    model.load_state_dict(winner["weights"])
    probs=predict(model,data,parts["test"]).softmax(-1).numpy()
    target=labels[parts["test"]].cpu().numpy()
    error=angular(probs@TARGETS,TARGETS[target])
    report={"epochs":len(history),"updates":history[-1]["updates"],"best_epoch":winner["epoch"],
            "exact_target":float((probs.argmax(axis=1)==target).mean()),"median_deg":float(np.median(error)),
            "test_photos":len(target),"history":history}
    np.save(work/"test-target-probabilities.npy",probs)
    write_json(work/"result.json",report)


def run(root,modes):
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    prepared=root/"prepared"
    rows=read_json(prepared/"rows.json")
    roster={split:np.flatnonzero([r["split"]==split and r["valid"] for r in rows]) for split in ("train","val","test")}
    subjects=[{rows[i]["person"] for i in roster[part]} for part in roster]
    if sum(map(len,subjects))!=len(set.union(*subjects)):
        raise ValueError("Gaze subjects cross splits")
    parts={split:torch.from_numpy(ids).cuda() for split,ids in roster.items()}
    geometry=np.load(prepared/"geometry.npy")
    training=geometry[roster["train"]]
    geometry=(geometry-training.mean(0))/training.std(0).clip(min=1e-5)
    data={"geometry":torch.from_numpy(geometry).cuda()}
    if any(mode in ("portrait","combined") for mode in modes):
        data["portrait"]=torch.from_numpy(np.load(prepared/"portrait.npy")).cuda()
    if any(mode in ("iris","combined") for mode in modes):
        data["eyes"]=torch.from_numpy(np.load(prepared/"eyes.npy")).cuda()
    labels=torch.tensor([GRID.index((r["yaw"],r["pitch"])) for r in rows],device="cuda")
    directions=torch.from_numpy(TARGETS.astype(np.float32)).cuda()
    with workspace_lock(root/"runs"):
        lock(root/"runs"/"protocol.json",{"code":file_hash(__file__),"prepared":file_hash(prepared/"provenance.json"),
                                         "epochs":EPOCHS,"batch":BATCH,"purpose":"21-class target and angular loss"})
        for mode in modes:
            work=root/"runs"/mode
            if not (work/"result.json").is_file():
                train(work,mode,data,parts,labels,directions)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--modes",nargs="+",choices=MODES,default=MODES)
    args=parser.parse_args()
    run(args.root.resolve(),args.modes)
