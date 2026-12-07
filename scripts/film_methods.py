"""Run compatible lighting and gaze-target predictors on the complete film roster."""

import argparse
from collections import Counter
from html import escape
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw
import torch
from torch.nn import functional as F

from reverse_cinematography.glints import correct_direction, eye_direction, measure_glint
from reverse_cinematography.io import file_hash, linear_to_srgb, png, read_json, srgb_to_linear, write_json
from reverse_cinematography.metrics import DEFAULT_METRICS, luminance, peak_region
from reverse_cinematography.model import CONDITIONS, infer, load_heads
from reverse_cinematography.sphere import angles, angular
from scripts import paper_scale_lightmatch_train as lighting


OLD = Path("/data/ishayu/datasets/reverse-cinematography-controlled-20261123/film")
TRAINED = Path("/data/ishayu/datasets/reverse-cinematography-paper-scale/runs")
MEASURED = Path("work/real-data-pilot/split-only-experiment/runs")
FRAMES = Path("work/film-stills")


def peak(image, support=None):
    result,_ = peak_region(luminance(image,DEFAULT_METRICS["smoothing_deg"],support),support)
    return result.tolist() if result is not None else None


def degree(vector):
    return np.rad2deg(angles(np.asarray(vector))).round(1).tolist() if vector is not None else None


def display(path, value):
    path.parent.mkdir(parents=True,exist_ok=True)
    png(path,linear_to_srgb(value/(1+value)))


def ellipse_glint(identifier, shot, observation):
    side=observation["selected_eye"]
    if side is None:
        return {"status":"no qualified limbus"}
    with np.load(OLD/"fits"/f"{identifier}.npz") as d:
        aperture,limbus=d["mask"],d["limbus_xy_crop"]
    record=read_json(OLD/"fits"/f"{identifier}-source.json")
    with Image.open(OLD/"labels"/"native"/f"{identifier}--{side}.png") as image:
        native=srgb_to_linear(np.asarray(image.convert("RGB"),dtype=np.float32)/255)
    return measure_glint(native,aperture,shot["eyes"][side]["box"],limbus,np.asarray(record["K"]),
                         np.asarray(observation["eyes"][side]["main"]["normal_camera_xyz"]),9)


def roi(identifier):
    with Image.open(OLD/"labels"/"native"/f"{identifier}-face-roi.png") as m:
        return m.convert("L").getbbox()


def native_pack(image):
    packed=torch.from_numpy(np.asarray(image).copy()).cuda().permute(2,0,1)[None].float()/255
    h,w=packed.shape[-2:]
    size=min(2048,((max(h,w)+15)//16)*16)
    if max(h,w)>size:
        raise ValueError("Face ROI exceeds supported native token pack")
    y,x=(size-h)//2,(size-w)//2
    packed=F.pad(packed,(x,size-w-x,y,size-h-y))
    packed=F.adaptive_avg_pool2d(F.pixel_unshuffle(packed,16),(21,21))
    return (255*packed).round().byte().flatten(2).transpose(1,2)


@torch.inference_mode()
def harmonic_centroids(shots):
    weights=Path(lighting.snapshot_download(lighting.MODEL,revision=lighting.REVISION,
                                            allow_patterns=["model.safetensors"],local_files_only=True))/"model.safetensors"
    backbone=lighting.encoder(weights).eval()
    heads=[]
    for fold in range(2):
        state=torch.load(TRAINED/f"fold-{fold}"/"frozen"/"portrait"/"best-adaptation.pt",
                         map_location="cpu",weights_only=True)
        estimator=lighting.Estimator(True).cuda().eval()
        estimator.load_state_dict(state["weights"])
        heads.append(estimator.head)
    result={}
    for key,shot in shots.items():
        with Image.open(shot["path"]) as image:
            cropped=image.convert("RGB").crop(roi(key))
        with torch.autocast("cuda",dtype=torch.bfloat16):
            encoded=lighting.encode(backbone,native_pack(cropped)[None],"portrait")
            result[key]=torch.stack([head(encoded).cpu()[0] for head in heads]).mean(0).tolist()
    return result


@torch.inference_mode()
def illumination(root, shots):
    old=read_json(OLD/"maps"/"metrics.json")
    folds=[load_heads(folder,"cpu")[1] for folder in sorted(MEASURED.glob("fold-*"))]
    harmonics=harmonic_centroids(shots)
    for name,shot in shots.items():
        prior=old[name]
        record={"film":shot["title"],"role":shot["role"],"prior_reading":shot["prior"],
                "source":shot["path"],"estimates":{},"images":{}}
        record["glint"]=glint=ellipse_glint(name,shot,prior)
        def insert(label, vector, image=None):
            if vector is not None:
                record["estimates"][label]=degree(vector)
            if image is not None:
                record["images"][label]=str(image)
        for key,name_view,img in (("face","SPLiT","face-only.png"),("geometry_peak","Dense corneal projection","cornea.png"),
                                  ("fused","Fixed dense fusion","face-cornea.png")):
            stored=prior.get(key)
            if stored is not None:
                insert(name_view,stored["direction"],OLD/"maps"/name/img)
        vector=np.asarray(harmonics[name][1:4])
        if np.linalg.norm(vector)>1e-7:
            insert("LightMatch first-order centroid",vector)
        measured,status=eye_direction([glint],10,False)
        insert("Sparse corneal glint",measured)
        if prior["face"] is not None:
            fused,code=correct_direction(np.asarray(prior["face"]["direction"]),[glint],10,False,.25)
            record["sparse_fusion_gate"]=code
            insert("Gated sparse fusion",fused)
        archive=OLD/"maps"/name/"maps.npz"
        if archive.is_file():
            with np.load(archive) as f:
                arrays={key:f[key] for key in f.files}
            shape=(32,64,3)
            available={"face-only":"face" in arrays,"face-cornea":all(k in arrays for k in ("face","cornea")),
                       "cornea-only":"cornea" in arrays}
            obs={"face":arrays.get("face",np.zeros(shape,np.float32)),
                 "cornea":arrays.get("cornea",np.zeros(shape,np.float32)),
                 "valid":arrays.get("valid",np.zeros(shape[:2],bool))}
            for condition in CONDITIONS:
                if available[condition]:
                    value=np.mean([infer(net,obs,cond,"cpu") for heads in folds
                                   for (cond,_),net in heads.items() if cond==condition],axis=0)
                    path=root/"maps"/name/f"learned-{condition}.png"
                    display(path,value)
                    insert(f"Learned HDR {condition}",peak(value),path)
        write_json(root/"light"/f"{name}.json",record)
    print("Completed illumination replay and additional model inference on",len(shots),"film stills",flush=True)


@torch.inference_mode()
def gaze(root, shots):
    vendor=root/"vendor"/"gazelle"
    sys.path.insert(0,str(vendor))
    from gazelle.model import get_gazelle_model
    os.environ.setdefault("TORCH_HOME",str(root/"vendor"/"torch-cache"))
    net,transform=get_gazelle_model("gazelle_dinov2_vitb14_inout")
    weights=root/"vendor"/"gazelle_dinov2_vitb14_inout.pt"
    net.load_gazelle_state_dict(torch.load(weights,map_location="cpu",weights_only=True))
    net=net.cuda().eval()
    prior=read_json(OLD/"labels"/"l2cs-gaze.json")
    revision=subprocess.check_output(["git","-C",str(vendor),"rev-parse","HEAD"],text=True).strip()
    for key,shot in shots.items():
        with Image.open(shot["path"]) as image:
            rgb=image.convert("RGB")
        w,h=rgb.size
        a,b,c,d=roi(key)
        box=(a/w,b/h,c/w,d/h)
        prediction=net({"images":transform(rgb)[None].cuda(),"bboxes":[[box]]})
        heat=prediction["heatmap"][0][0].float().cpu().numpy()
        chance=float(prediction["inout"][0][0])
        row,col=np.unravel_index(np.argmax(heat),heat.shape)
        target=(float((col+.5)/heat.shape[1]),float((row+.5)/heat.shape[0]))
        result={"in_frame_probability":chance,"normalized_heatmap_peak":target,"region":None,
                "l2cs_camera_xyz":prior[key]["mean_camera_xyz"],"l2cs_consensus_spread_deg":prior[key]["spread_deg"],
                "code_revision":revision,"checkpoint_sha256":file_hash(weights)}
        paint=np.asarray(rgb).astype(np.float32)/255
        tensor=torch.from_numpy(heat[None,None]); mask=F.interpolate(tensor,size=(h,w),mode="bilinear",
                                                                    align_corners=False)[0,0].numpy()
        mask=(mask/max(float(mask.max()),1e-9)).clip(0,1)*.46*chance
        over=Image.fromarray(np.rint(255*(paint*(1-mask[...,None])+[1.,.55,.16]*mask[...,None])).astype(np.uint8))
        marker=ImageDraw.Draw(over)
        marker.rectangle((a,b,c,d),outline="#9fe7f0",width=max(2,w//500))
        if chance>=.5:
            x,y=round(w*target[0]),round(h*target[1])
            marker.ellipse((x-9,y-9,x+9,y+9),outline="white",width=3)
            result["region"]="inside frame"
        else:
            result["region"]="outside frame"
        path=root/"gaze"/f"{key}.jpg"
        path.parent.mkdir(parents=True,exist_ok=True)
        over.save(path,quality=89)
        np.save(root/"gaze"/f"{key}-heatmap.npy",heat)
        write_json(root/"gaze"/f"{key}.json",result)
    print("Completed full-frame gaze following on",len(shots),"film stills",flush=True)


def gallery(root, shots):
    cards=[]
    counts=Counter()
    for key,shot in shots.items():
        original=shot["path"]
        get=lambda p:escape(os.path.relpath(p,root))
        details=root/"light"/f"{key}.json"
        estimate=read_json(details) if details.is_file() else {"estimates":{},"images":{}}
        counts.update(estimate["estimates"].keys())
        image=root/"gaze"/f"{key}.jpg"
        label=root/"gaze"/f"{key}.json"
        side=""
        if label.is_file():
            prediction=read_json(label)
            counts["full-frame gaze forecasts"]+=1
            side=f'<figure><img loading="lazy" src="{get(image)}"><figcaption>Gaze-LLE · {prediction["in_frame_probability"]:.0%} in-frame score</figcaption></figure>'
        maps="".join(f'<figure><img loading="lazy" src="{get(p)}"><figcaption>{escape(name)}</figcaption></figure>'
                     for name,p in estimate["images"].items())
        values="".join(f'<tr><th>{escape(method)}</th><td>{az:+.1f}°</td><td>{el:+.1f}°</td></tr>'
                       for method,(az,el) in estimate["estimates"].items())
        cards.append(f'<article><h2>{escape(shot["title"])} · {shot["role"]}</h2><div class="frames">'
                     f'<figure><img loading="lazy" src="{get(original)}"><figcaption>Original still</figcaption></figure>{side}</div>'
                     f'<p>{escape(shot["prior"])}</p><div class="detail"><table><thead><tr><th>Lighting method</th>'
                     f'<th>Azimuth</th><th>Elevation</th></tr></thead><tbody>{values}</tbody></table>'
                     f'<div class="maps">{maps}</div></div></article>')
    css="""*{box-sizing:border-box}body{margin:0 auto;width:min(1120px,92vw);font:16px/1.5 system-ui;color:#eee;background:#171819}
    h1{font-size:clamp(2rem,5vw,4rem);margin:1.1em 0 .2em}h2{font-weight:600}article{border-top:1px solid #4b4c50;padding:1.25rem 0}
    .frames,.detail{display:grid;grid-template-columns:1fr 1fr;gap:1.2rem}figure{margin:0}img{width:100%;display:block;background:#0f1011}
    figcaption{color:#c9c9c9;font-size:.85rem;margin:.3rem 0 .6rem}table{border-collapse:collapse;align-self:start}th,td{text-align:left;padding:.4em .6em;border-bottom:1px solid #464649}tbody th{font-weight:450}.maps{display:grid;grid-template-columns:repeat(2,1fr);gap:.65rem}
    @media(max-width:720px){.frames,.detail{grid-template-columns:1fr}}"""
    lead="Lighting angles use image-right and up as positive. Sparse glints require a qualified iris. Gaze heatmaps show model estimates and in-frame scores. The film archive supplies no measured light or gaze targets."
    (root/"index.html").write_text(f'<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><style>{css}</style><title>Film still analysis</title><h1>Film still analysis</h1><p>{lead}</p>'+''.join(cards))
    write_json(root/"coverage.json",{"frames":len(shots),"methods":dict(counts)})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("method",choices=("lighting","gaze","gallery"))
    args=parser.parse_args()
    torch.set_num_threads(4)
    shots=read_json(OLD/"labels"/"shots.json")
    for film,rec in read_json(FRAMES/"manifest.json").items():
        for role,img in rec["stills"].items():
            key=f"{film}--{role}"
            if file_hash(shots[key]["path"])!=img["sha256"]:
                raise ValueError(f"Film original changed: {key}")
    if args.method=="lighting":
        illumination(args.root.resolve(),shots)
    if args.method=="gaze":
        gaze(args.root.resolve(),shots)
    gallery(args.root.resolve(),shots)


if __name__=="__main__":
    main()
