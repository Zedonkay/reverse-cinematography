"""Read the full Columbia archive and test fine gaze-target selection on held-out people."""

import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
import io
from pathlib import Path
import re
from threading import local
from zipfile import ZipFile

import cv2
import mediapipe as mp
import numpy as np

from reverse_cinematography.io import file_hash, product, read_json, workspace_lock, write_json
from reverse_cinematography.sphere import angular, xyz
from scripts.cornea_tasks_data import rng


PATTERN = re.compile(r"(?P<person>\d{4})_2m_(?P<pose>-?\d+)P_(?P<pitch>-?\d+)V_(?P<yaw>-?\d+)H\.jpg")
GRID = [(yaw,pitch) for pitch in (-10,0,10) for yaw in (-15,-10,-5,0,5,10,15)]
TARGETS = xyz(*np.deg2rad(np.asarray(GRID).T))
LOCAL = local()


def read_corners(path):
    with ZipFile(path) as archive:
        member = next(name for name in archive.namelist() if name=="eye_corner_locations/eye_corner_locations.csv")
        payload = io.TextIOWrapper(archive.open(member),encoding="utf-8-sig",newline="")
        return {row["IMAGE"]:np.asarray([float(v) for key,v in row.items() if key!="IMAGE"]).reshape(4,2)
                for row in csv.DictReader(payload)}


def mesh():
    if not hasattr(LOCAL,"detector"):
        LOCAL.detector=mp.solutions.face_mesh.FaceMesh(static_image_mode=True,refine_landmarks=True,max_num_faces=1,
                                                       min_detection_confidence=.5)
    return LOCAL.detector


def locate(rgb, box):
    x,y,right,bottom=box
    observed = mesh().process(cv2.resize(rgb[y:bottom,x:right],(512,512),interpolation=cv2.INTER_AREA))
    if not observed.multi_face_landmarks:
        return None
    return np.array([(x+v.x*(right-x),y+v.y*(bottom-y)) for v in observed.multi_face_landmarks[0].landmark])


def rectangle(points, margin, w, h):
    left,top=np.maximum(0,np.floor(points.min(0)-margin)).astype(int)
    right,bottom=np.minimum([w,h],np.ceil(points.max(0)+margin)).astype(int)
    return int(left),int(top),int(right),int(bottom)


def crop(rgb, box, width, height):
    l,t,r,b=box
    return cv2.resize(rgb[t:b,l:r],(width,height),interpolation=cv2.INTER_AREA)


def extract(root, entry, key, measurements):
    if not hasattr(LOCAL,"archive"):
        LOCAL.archive=ZipFile(root/"columbia_gaze_data_set.zip")
    data = LOCAL.archive.read(entry)
    bgr = cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
    if bgr is None or bgr.shape!=(3456,5184,3):
        raise ValueError(f"Unexpected original raster {entry}")
    rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
    h,w=rgb.shape[:2]
    if measurements is None:
        rough = locate(rgb,(0,0,w,h))
        if rough is None:
            return key,None
        measurements=rough[[133,33,362,263]]
    mid=measurements.reshape(2,2,2).mean(1)
    separation=float(np.linalg.norm(mid[1]-mid[0]))
    bounds=rectangle(measurements,np.array([.56,1.03])*separation,w,h)
    direction=locate(rgb,bounds)
    if direction is None:
        direction=locate(rgb,(0,0,w,h))
    if direction is None:
        return key,None
    models=[]
    iris=[]
    for j,center_id in enumerate((468,473)):
        pair=measurements[2*j:2*j+2]
        pair=pair[np.argsort(pair[:,0])]
        span=pair[1]-pair[0]
        width=float(np.linalg.norm(span))
        across=span/width
        down=np.array([-across[1],across[0]])
        offset=direction[center_id]-pair.mean(0)
        ring=direction[center_id+1:center_id+5]-direction[center_id]
        models.extend((offset@across/width,offset@down/width,
                       np.mean(np.linalg.norm(ring,axis=1))/width,width/separation))
        box=rectangle(pair,np.array([.17,.42])*width,w,h)
        iris.append(crop(rgb,box,128,72))
    nose=(direction[1]-mid.mean(0))/separation
    head=np.r_[nose,(mid[1]-mid[0])/separation]
    face=crop(rgb,bounds,224,224)
    return key,(np.asarray(models,dtype=np.float32),head.astype(np.float32),face,np.stack(iris),measurements is not None)


def stage(root, workers):
    full=root/"columbia_gaze_data_set.zip"
    corners=root/"eye_corner_locations.zip"
    spec={"dataset":file_hash(full),"corners":file_hash(corners),"code":file_hash(__file__),
          "source_resolution":[5184,3456],"landmark_input":[512,512],"model_face":[224,224],"model_eye":[128,72]}
    with workspace_lock(root), product(root/"prepared",spec) as out:
        if out is None:
            return
        coordinates=read_corners(corners)
        with ZipFile(full) as archive:
            entries = [(m,match.groupdict()) for m in sorted(archive.namelist())
                       if m.startswith("Columbia Gaze Data Set/") and
                       (match:=PATTERN.fullmatch(Path(m).name)) is not None]
        people=sorted({data["person"] for _,data in entries})
        if len(entries)!=5880 or len(people)!=56:
            raise ValueError("The Columbia archive is incomplete")
        shuffled=rng("columbia-heldout-ids").permutation(people)
        split={person:part for part,ids in zip(("train","val","test"),(shuffled[:36],shuffled[36:46],shuffled[46:]))
               for person in ids}
        n=len(entries)
        face=np.lib.format.open_memmap(out/"portrait.npy","w+",dtype=np.uint8,shape=(n,224,224,3))
        eye=np.lib.format.open_memmap(out/"eyes.npy","w+",dtype=np.uint8,shape=(n,2,72,128,3))
        geom=np.full((n,8),np.nan,dtype=np.float32)
        head=np.full((n,4),np.nan,dtype=np.float32)
        rows=[]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for start in range(0,n,workers*4):
                group=entries[start:start+workers*4]
                jobs=[pool.submit(extract,root,name,meta,coordinates.get(Path(name).stem)) for name,meta in group]
                for j,(job,(name,_)) in enumerate(zip(jobs,group,strict=True),start):
                    meta,result=job.result()
                    row={**meta,"member":name,"split":split[meta["person"]],"valid":result is not None,
                         "official_eye_corners":Path(name).stem in coordinates}
                    for key in ("pose","yaw","pitch"):
                        row[key]=int(row[key])
                    rows.append(row)
                    if result is not None:
                        geom[j],head[j],face[j],eye[j],_=result
                if start%(workers*4*10)==0:
                    print(f"{len(rows)}/{n} native photos read; {sum(r['valid'] for r in rows)} shared detections",flush=True)
        face.flush(); eye.flush()
        write_json(out/"rows.json",rows)
        np.save(out/"geometry.npy",geom)
        np.save(out/"head.npy",head)


def probe(root):
    p=root/"prepared"
    rows=read_json(p/"rows.json")
    angles=np.asarray([[r["yaw"],r["pitch"]] for r in rows])
    truth=xyz(*np.deg2rad(angles.T))
    target_class=np.asarray([GRID.index(tuple(row)) for row in angles])
    partitions={split:np.flatnonzero([r["valid"] and r["split"]==split for r in rows])
                 for split in ("train","val","test")}
    train,val,test=[partitions[k] for k in ("train","val","test")]
    geometries=np.load(p/"geometry.npy");heads=np.load(p/"head.npy")
    designs={"head geometry":heads,"iris geometry":geometries,"head and iris geometry":np.c_[heads,geometries]}
    result={}
    estimate={"straight-ahead prior":np.tile([0.,0.,1.],(len(test),1))}
    for key,design in designs.items():
        standardized=(design-design[train].mean(0))/design[train].std(0).clip(min=1e-5)
        i,j=np.triu_indices(standardized.shape[1])
        values=np.c_[np.ones(len(design)),standardized,standardized[:,i]*standardized[:,j]]
        x=values[train]
        choices=[]
        for reg in (.01,.1,1.,10.,100.):
            weight=np.linalg.solve(x.T@x+reg*np.eye(x.shape[1]),x.T@truth[train])
            choices.append((float(np.mean(angular(values[val]@weight,truth[val]))),reg,weight))
        _,selected,weight=min(choices,key=lambda r:r[0])
        estimate[key]=values[test]@weight
        result[key]={"ridge_strength":float(selected)}
    for name,vector in estimate.items():
        closest=(vector@TARGETS.T).argmax(axis=1)
        error=angular(vector,truth[test])
        mask=np.asarray([rows[i]["pose"]==0 for i in test])
        result.setdefault(name,{}).update(median_deg=float(np.median(error)),
            exact_target=float(np.mean(closest==target_class[test])),
            frontal_exact_target=float(np.mean(closest[mask]==target_class[test][mask])))
    write_json(root/"gaze-geometry-report.json",{"results":result,"counts":{k:len(v) for k,v in partitions.items()},
               "held_out_people":len({rows[ix]["person"] for ix in test}),"targets":GRID,"original_frames":len(rows)})
    print(result,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--workers",type=int,default=6)
    args=parser.parse_args()
    cv2.setNumThreads(1)
    stage(args.root.resolve(),args.workers)
    probe(args.root.resolve())


if __name__=="__main__":
    main()
