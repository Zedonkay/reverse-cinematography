"""Identify a measured scene from its HDR panorama reference, with no fitted classifier."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from reverse_cinematography.evaluate import fixed_fusion
from reverse_cinematography.io import manifest, write_json
from reverse_cinematography.sphere import AREA, DIRECTIONS, RGB
from scripts.paper_scale_lightmatch_data import sh_basis


def encode(maps, use, high):
    rgb=np.stack(maps)[:,use]
    area=AREA[use].astype(np.float64)
    scale=np.average(rgb@RGB,axis=1,weights=area).clip(min=1e-7)
    mapped=np.log1p(rgb/scale[:,None,None])
    design=sh_basis(DIRECTIONS[use]) if high else np.ones((len(area),1))
    basis=np.linalg.qr(design*np.sqrt(area[:,None]),mode="reduced")[0]
    weighted=mapped*np.sqrt(area[:,None])
    residual=weighted-basis@(basis.T@weighted)
    features=residual.reshape(len(mapped),-1)
    return features/np.linalg.norm(features,axis=1,keepdims=True).clip(min=1e-9)


def rank(reference, inputs, use, winner, high):
    geometry=encode([*inputs,*reference],use,high)
    scores=geometry[:len(inputs)] @ geometry[len(inputs):].T
    val=scores[:,winner,None]
    return 1+(scores>val+1e-10).sum(axis=1)+.5*((np.abs(scores-val)<=1e-10).sum(axis=1)-1)


def paired_rooms(rows, label, mode):
    _, room=np.unique([r["room"] for r in rows],return_inverse=True)
    rooms=int(room.max()+1)
    hit=np.asarray([(r[label][mode]==1)-(r[label]["portrait"]==1) for r in rows])
    sums=np.bincount(room,weights=hit,minlength=rooms)
    counts=np.bincount(room,minlength=rooms)
    draws=np.random.default_rng(67881).integers(rooms,size=(6000,rooms))
    rates=sums[draws].sum(axis=1)/counts[draws].sum(axis=1)
    return {"delta":float(hit.mean()),"ci95":np.quantile(rates,[.025,.975]).tolist(),"rooms":rooms}


def run(catalog, output):
    gathered=manifest(catalog)
    records={}
    gallery=defaultdict(list)
    for record in gathered:
        maps=record["path"]/"maps.npz"
        if not maps.is_file() or record.get("reference_sha256") is None:
            continue
        with np.load(maps) as file:
            data={k:file[k] for k in file.files}
        gallery[record["reference_sha256"]].append(data["target"])
        records[record["id"]]=(record,data)
    hashes=sorted(gallery)
    reference=[np.mean(gallery[key],axis=0) for key in hashes]
    within=max(float(np.max(np.abs(image-reference[i]))) for i,k in enumerate(hashes) for image in gallery[k])
    output_table=[]
    for record,data in records.values():
        if record["eye"] is None or record.get("baseline_failure") is not None:
            continue
        visible=data["valid"].astype(bool)
        if visible.sum()<30:
            continue
        winner=hashes.index(record["reference_sha256"])
        inputs=[data["face"],data["cornea"],fixed_fusion(data["face"],data["cornea"],visible,.25)]
        current={"id":record["id"],"reference":winner,"room":record["room"],"visible_cells":int(visible.sum())}
        for key,use_high in (("visible RGB",False),("visible RGB above second-order SH",True)):
            ids=rank(reference,inputs,visible,winner,use_high)
            current[key]={name:float(value) for name,value in zip(("portrait","cornea","portrait + cornea"),ids)}
        current["full front-facing RGB"]={"portrait":float(rank(reference,inputs[:1],np.ones_like(visible),
                                                                        winner,False)[0])}
        output_table.append(current)
    settings={}
    for label in ("visible RGB","visible RGB above second-order SH","full front-facing RGB"):
        methods={}
        for name in output_table[0][label]:
            scores=np.asarray([row[label][name] for row in output_table])
            methods[name]={"top1":float(np.mean(scores==1)),"top3":float(np.mean(scores<=3)),
                           "median_rank":float(np.median(scores))}
        settings[label]=methods
    comparisons={label:{method:paired_rooms(output_table,label,method) for method in ("cornea","portrait + cornea")}
                 for label in ("visible RGB","visible RGB above second-order SH")}
    write_json(output,{"metric":"retrieval from a fixed reference gallery of measured panoramas",
                       "candidates":len(hashes),"archive_photos":len(gathered),"matched_photos":len(output_table),
                       "max_same_reference_discrepancy":within,"results":settings,"room_bootstrap":comparisons,
                       "photos":output_table})
    print(len(output_table),"photos against",len(hashes),"known scenes",settings,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("catalog",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    run(args.catalog,args.output)
