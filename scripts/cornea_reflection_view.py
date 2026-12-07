"""Fit a visible reflected RGB field and validate against held-out EyeNeRF eye photographs."""

import argparse
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter

from reverse_cinematography.io import linear_to_srgb, png, read_json, srgb_to_linear, write_json
from reverse_cinematography.optics import native_samples
from reverse_cinematography.sphere import angles
from scripts.eyenerf_native_resolution import metadata_pose
from scripts.cornea_pose_calibration import pose_seeds


FIELD = (96,192)
IRIS = (28,28)


def coordinates(y,x,shape):
    row=np.clip((y*shape[0]).astype(int),0,shape[0]-1)
    col=np.clip((x*shape[1]).astype(int),0,shape[1]-1)
    return row*shape[1]+col


def samples(item,path):
    name=f"{item['capture']}-{Path(item['mask_path']).stem}"
    cached=path/"rays"/f"{name}-release.npz"
    if cached.is_file():
        with np.load(cached) as value:
            return value["light_direction_camera"],value["image_pixels_xy"],value["rgb_uint16"]
    bgr=cv2.imread(str(path/item["file_path"]),cv2.IMREAD_UNCHANGED)
    mask=cv2.imread(str(path/item["mask_path"]),cv2.IMREAD_GRAYSCALE)
    if bgr is None or mask is None or bgr.dtype!=np.uint16 or bgr.shape[:2]!=mask.shape:
        raise ValueError("Missing native 16-bit RGB photo or aperture")
    native=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
    k,geometry=metadata_pose(item)
    center,directions=pose_seeds(geometry)
    records=native_samples(native,mask>0,(0,0),np.linalg.inv(k),center,directions[0])
    return records["light_direction_camera"],records["image_pixels_xy"],records["rgb"]


def coded(item,path):
    direction,pixels,rgb=samples(item,path)
    if not len(rgb):
        raise ValueError("Empty forward ray samples")
    az,el=angles(direction)
    ray=coordinates(.5-el/np.pi,.5+az/np.pi,FIELD)
    side=1 if str(item.get("order","")).lower()=="left_eye" or Path(item["mask_path"]).stem.endswith("_1") else 0
    scale=np.ptp(pixels,axis=0).clip(min=1)
    x,y=((pixels-pixels.min(axis=0))/scale).T
    iris=coordinates(y,x,IRIS)+side*np.prod(IRIS)
    light=np.log1p(16*srgb_to_linear(rgb.astype(np.float32)/65535))
    return ray,iris,light.astype(np.float32)


def smooth_table(index,values,shape,sigma):
    count=np.bincount(index,minlength=np.prod(shape)).reshape(shape).astype(np.float32)
    diffuse=gaussian_filter(count,sigma,mode="constant")
    output=[]
    for k in range(3):
        total=np.bincount(index,weights=values[:,k],minlength=np.prod(shape)).reshape(shape)
        output.append(gaussian_filter(total,sigma,mode="constant")/np.maximum(diffuse,.02))
    return np.stack(output,axis=-1).reshape(-1,3).astype(np.float32),count.ravel()


def iris_table(index,values):
    width=int(np.prod(IRIS))
    masks=(index<width,index>=width)
    return np.concatenate([smooth_table(index[mask]-width*side,values[mask],IRIS,1.1)[0]
                           for side,mask in enumerate(masks)])


def solve(train,test,dest,name):
    ray,iris,y=(np.concatenate(part) for part in zip(*train,strict=True))
    ray_test,iris_test,y_test=(np.concatenate(part) for part in zip(*test,strict=True))
    mean=y.mean(axis=0)
    iris_only=iris_table(iris,y-mean)
    field,counts=smooth_table(ray,y,FIELD,1.25)
    direct=field.copy()
    pattern=np.zeros((2*np.prod(IRIS),3),np.float32)
    for _ in range(14):
        pattern=iris_table(iris,y-field[ray])
        pattern -= pattern[iris].mean(axis=0)
        field,counts=smooth_table(ray,y-pattern[iris],FIELD,1.25)
    use=counts[ray_test]>=3
    def mae(value):
        return float(np.abs(value-y_test[use]).mean()) if use.any() else None
    visible=(counts>=3).reshape(FIELD)
    scene=linear_to_srgb((np.expm1(field.reshape(*FIELD,3).clip(0,None)))/16)
    png(dest/f"{name}-observed-field.png",scene*visible[...,None])
    png(dest/f"{name}-support.png",np.repeat(visible[...,None],3,axis=-1))
    return {"training_eyes":len(train),"test_eyes":len(test),"test_rays":len(y_test),
            "overlapping_test_rays":int(use.sum()),"observed_grid_fraction":float(visible.mean()),
            "log_rgb_mae":{"mean_color":mae(mean),"iris_texture_only":mae(mean+iris_only[iris_test[use]]),
                           "direct_angular_map":mae(direct[ray_test[use]]),
                           "angular_map_plus_iris_texture":mae(field[ray_test[use]]+pattern[iris_test[use]])}}


def run(data,out):
    inputs=read_json(data/"selection.json")["eyes"]
    groups={}
    failures={}
    cv2.setNumThreads(2)
    for item in inputs:
        try:
            result=coded(item,data)
        except ValueError as err:
            failures[item["mask_path"]]=str(err)
            continue
        groups.setdefault(item["capture"],{}).setdefault(item["file_path"],[]).append(result)
    out.mkdir(parents=True,exist_ok=True)
    measured={}
    for name,group in sorted(groups.items()):
        if len(group)<2:
            continue
        keys=sorted(group)
        tests=set(keys[::5]) if len(keys)>2 else {keys[-1]}
        train=[sample for file in keys if file not in tests for sample in group[file]]
        test=[sample for file in keys if file in tests for sample in group[file]]
        measured[name]={"held_out_native_files":sorted(tests),**solve(train,test,out,name)}
    write_json(out/"report.json",{"captures":measured,"rejected_eyes":failures,
               "scope":"Distant reflected RGB prediction in observed directions. Camera initialization is approximate."})
    print("Held-out RGB reconstruction scored on",len(measured),"capture sequences",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    run(args.data.resolve(),args.output.resolve())
