"""Evaluate full-frame gaze targets on the annotated GazeFollow test images."""

import argparse
import csv
from collections import defaultdict
import io
import os
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageDraw
import torch

from reverse_cinematography.io import file_hash, write_json


def manifest(archive):
    annotations=next((name for name in archive.namelist() if name.endswith("/test_annotations_release.txt")
                      and "__MACOSX" not in name),None)
    if annotations is None and "test_annotations_release.txt" in archive.namelist():
        annotations="test_annotations_release.txt"
    if annotations is None:
        raise ValueError("Release has no official test annotations")
    prefix=Path(annotations).parent
    records=defaultdict(dict)
    reader=csv.reader(io.TextIOWrapper(archive.open(annotations),encoding="utf-8-sig",newline=""))
    for row in reader:
        path=str(prefix/row[0])
        eye=float(row[6])
        x,y=float(row[8]),float(row[9])
        if not (0<=x<=1 and 0<=y<=1):
            continue
        box=tuple(map(float,row[10:14]))
        item=records[path].setdefault(eye,{"box":box,"target":[]})
        if not np.allclose(item["box"],box):
            raise ValueError(f"Head changes between annotations for {path}")
        item["target"].append((x,y))
    return records,annotations


def normalize(box,size):
    width,height=size
    x0,x1=sorted([box[0],box[2]])
    y0,y1=sorted([box[1],box[3]])
    return tuple(float(v) for v in np.clip([x0/width,y0/height,x1/width,y1/height],0,1))


def coordinates(values):
    heat=values.float().cpu().numpy()
    row,col=np.unravel_index(heat.argmax(),heat.shape)
    return [(col+.5)/heat.shape[1],(row+.5)/heat.shape[0]]


@torch.inference_mode()
def run(path,film,weights,out):
    module=film/"vendor"/"gazelle"
    sys.path.insert(0,str(module))
    os.environ.setdefault("TORCH_HOME",str(film/"vendor"/"torch-cache"))
    from gazelle.model import get_gazelle_model
    model,transform=get_gazelle_model("gazelle_dinov2_vitb14_inout")
    model.load_gazelle_state_dict(torch.load(weights,map_location="cpu",weights_only=True))
    model=model.cuda().eval()
    results=[]
    with ZipFile(path) as archive:
        by_frame,annotation=manifest(archive)
        for offset,(frame,people) in enumerate(by_frame.items()):
            with Image.open(io.BytesIO(archive.read(frame))) as image:
                rgb=image.convert("RGB")
            boxes=[normalize(item["box"],rgb.size) for item in people.values()]
            with torch.autocast("cuda",dtype=torch.bfloat16):
                entire=model({"images":transform(rgb)[None].cuda(),"bboxes":[boxes]})
            for index,((eye,datum),box) in enumerate(zip(people.items(),boxes,strict=True)):
                x0,y0,x1,y1=box
                w,h=rgb.size
                head_only=Image.new("RGB",rgb.size,(124,116,104))
                pos=(round(w*x0),round(h*y0),round(w*x1),round(h*y1))
                if pos[0]<pos[2] and pos[1]<pos[3]:
                    head_only.paste(rgb.crop(pos),pos[:2])
                with torch.autocast("cuda",dtype=torch.bfloat16):
                    local=model({"images":transform(head_only)[None].cuda(),"bboxes":[[box]]})
                target=np.asarray(datum["target"])
                means=target.mean(0)
                scores={}
                for mode,point in (("whole frame",coordinates(entire["heatmap"][0][index])),
                                   ("head isolated at inference",coordinates(local["heatmap"][0][0])),
                                   ("image center",[.5,.5])):
                    distances=np.linalg.norm(target-point,axis=1)
                    scores[mode]={"mean_target_distance":float(np.linalg.norm(means-point)),
                                  "nearest_annotation_distance":float(distances.min())}
                results.append({"image":frame,"eye_x":eye,"annotation_count":len(datum["target"]),"scores":scores,
                                "in_frame_score":float(entire["inout"][0][index])})
            if (offset+1)%200==0:
                print(f"Scored {offset+1}/{len(by_frame)} annotated frames",flush=True)
    averages={}
    for name,metrics in results[0]["scores"].items():
        averages[name]={metric:float(np.mean([r["scores"][name][metric] for r in results])) for metric in metrics}
    write_json(out,{"frames":len(by_frame),"people":len(results),"source_annotations":annotation,
                    "weights":file_hash(weights),"results":averages,"predictions":results})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive",type=Path)
    parser.add_argument("film",type=Path)
    parser.add_argument("report",type=Path)
    args=parser.parse_args()
    torch.set_num_threads(4)
    run(args.archive,args.film,args.film/"vendor"/"gazelle_dinov2_vitb14_inout.pt",args.report)
