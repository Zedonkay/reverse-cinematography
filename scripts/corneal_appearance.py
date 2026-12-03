"""Benchmark dark and monochrome portraits using matched source-layout trials."""

import argparse
from importlib import import_module
from pathlib import Path

import numpy as np
import torch

from reverse_cinematography.io import file_hash, linear_to_srgb, product, read_json, srgb_to_linear, workspace_lock, write_json
from reverse_cinematography.model import lock
from reverse_cinematography.sphere import RGB
from scripts import cornea_tasks_data as eyes
from scripts import corneal_source_train as source
from scripts.corneal_source_report import accuracy, crossed_interval, lamp_directions
from scripts.lighting_ambiguity_physics import model_for, normalized, raw_templates, template_kernel
from scripts.lighting_ambiguity_trials import eye_maps
from scripts.polar_calibration_audit import robust_rotation, target, trace


SOURCE = Path("/data/ishayu/datasets/reverse-cinematography-localized-source-full")
SETTINGS = ("dark","grayscale")
EVS = (2,4,6)


def to_decoded_luminance(rgb, monochrome):
    # The simulated camera makes precisely one 8-bit observation for both modalities.
    values = rgb @ RGB if monochrome else rgb
    encoded = (255*linear_to_srgb(values)).round().astype(np.uint8)
    decoded = srgb_to_linear(encoded.astype(np.float32)/255)
    return decoded if monochrome else decoded @ RGB


def score_eye(rgb, mono, eye, candidates, expected, raw_table, perm):
    values = to_decoded_luminance(rgb,mono)
    (raw,rays), spatial = eye_maps(values,eye)
    balanced = normalized(spatial.reshape(-1,2,spatial.shape[-1]))
    query = normalized(candidates @ expected)
    direction = query[:,0]-query[:,1]
    ray = np.einsum("nwp,np->nw",balanced,direction)
    support = eye.raw_map[1]
    ref = normalized(candidates @ raw_table[:,support])
    ra = normalized(raw[:,1,support].reshape(len(candidates),2,-1))
    raw_score = np.einsum("nwp,np->nw",ra,ref[:,0]-ref[:,1])
    shuffled = np.einsum("nwp,np->nw",balanced[:,:,perm],direction)
    return raw,rays,np.stack((ray,raw_score,shuffled),axis=-1)


def stage_fold(origin, root, fold, roster, directions, glints, valid, reflected, truth, geometry, lamps):
    d = origin/"trials"/f"fold-{fold}"
    rows = read_json(d/"rows.json")
    light = np.load(d/"radiance.npy")
    candidates = np.load(d/"queries.npy")
    tests = np.flatnonzero([row["split"]=="test" for row in rows])
    test_position = np.full(len(rows),-1,dtype=int)
    test_position[tests] = np.arange(len(tests))
    attenuation = np.asarray([2.**-int(eyes.rng("dark-exposure",fold,i).choice(EVS))
                              if row["split"] in ("train","adapt") else 2.**-4 for i,row in enumerate(rows)],
                             dtype=np.float32)
    removed = roster["val"]["families"]+roster["test"]["families"]
    names = {lamps[i] for i in removed}
    keep = valid & np.array([r["person"] in roster["train"]["people"] and r["lamp"] not in names for r in glints])
    rotation = robust_rotation(reflected[keep],truth[keep])
    templates = raw_templates(roster["train"]["people"],geometry,rotation,directions,
                              ~np.isin(np.arange(len(lamps)),removed))
    sweep = ("color","dark -2 EV","dark -4 EV","dark -6 EV","grayscale")
    controls = {name:np.zeros((len(tests),2,3),dtype=np.float32) for name in sweep}
    for key in ("noise -2 EV","noise -4 EV","noise -6 EV"):
        controls[key] = np.zeros((len(tests),2,3),dtype=np.float32)
    output = {name:root/name/"trials"/f"fold-{fold}" for name in SETTINGS}
    from contextlib import ExitStack
    with ExitStack() as scope:
        opened = {name:scope.enter_context(product(folder,{"origin":file_hash(d/"provenance.json"),
                  "code":file_hash(__file__),"fold":fold,"setting":name})) for name,folder in output.items()}
        if all(folder is None for folder in opened.values()):
            return
        if any(folder is None for folder in opened.values()):
            raise ValueError("Both appearance products must form a matched set")
        maps = {}
        optical = {name:np.zeros((len(rows),2,3),dtype=np.float32) for name in SETTINGS}
        for name,folder in opened.items():
            maps[name] = {kind:np.lib.format.open_memmap(folder/f"{kind}.npy","w+",dtype=np.float16,
                          shape=(len(rows),2,6,eyes.GRID,eyes.GRID)) for kind in ("raw","ray")}
        for who in sorted(geometry):
            selection = np.flatnonzero([row["person"]==who for row in rows])
            for side in range(2):
                eye = model_for(who,side,geometry,rotation)
                expected = template_kernel(directions,eye.directions,8)
                rng = eyes.rng("appearance-noise",fold,who,side)
                perm = eyes.rng("appearance-shuffle",fold,who,side).permutation(len(eye.directions))
                for start in range(0,len(selection),192):
                    ids = selection[start:start+192]
                    rgb = np.einsum("clp,nlc->npc",eye.data,light[ids].reshape(-1,len(lamps),3),optimize=True)
                    rgb = rgb.reshape(len(ids),2,-1,3)
                    for name in SETTINGS:
                        rendered = rgb*attenuation[ids,None,None,None] if name=="dark" else rgb
                        raw,rays,est = score_eye(rendered.reshape(-1,rgb.shape[2],3),name=="grayscale",eye,
                                               candidates[ids],expected,templates[side],perm)
                        optical[name][ids] += est
                        for kind,features in (("raw",raw),("ray",rays)):
                            maps[name][kind][ids,:,3*side:3*side+3] = features.reshape(len(ids),2,3,eyes.GRID,eyes.GRID)
                    keep_test = test_position[ids]>=0
                    if not keep_test.any():
                        continue
                    targeted = ids[keep_test]
                    position = test_position[targeted]
                    linear = rgb[keep_test].reshape(-1,rgb.shape[2],3)
                    controls["dark -4 EV"][position] += optical["dark"][targeted] if side==0 else est_dark(
                        linear,4,eye,candidates[targeted],expected,templates[side],perm)
                    controls["grayscale"][position] += est[keep_test]
                    _,_,score = score_eye(linear,False,eye,candidates[targeted],expected,templates[side],perm)
                    controls["color"][position] += score
                    for ev in EVS:
                        if ev!=4:
                            controls[f"dark -{ev} EV"][position] += est_dark(linear,ev,eye,candidates[targeted],
                                                                           expected,templates[side],perm)
                        dim = (linear*2.**(-ev)).clip(0,1)
                        # A separate sensor stress test. Counts are illustrative, with 2 e- read noise.
                        sampled = (rng.poisson(4096*dim)+rng.normal(0,2,dim.shape))/4096
                        _,_,score = score_eye(sampled.astype(np.float32),False,eye,candidates[targeted],
                                             expected,templates[side],perm)
                        controls[f"noise -{ev} EV"][position] += score
        np.testing.assert_allclose(controls["dark -4 EV"],optical["dark"][tests],atol=2e-6)
        np.testing.assert_allclose(controls["grayscale"],optical["grayscale"][tests],atol=2e-6)
        for name,folder in opened.items():
            for arr in maps[name].values():
                arr.flush()
            write_json(folder/"rows.json",rows)
            for filename in ("queries.npy","coverage.npy"):
                (folder/filename).symlink_to(d/filename)
            if name=="dark":
                np.save(folder/"radiance.npy",light*attenuation[:,None,None,None])
            else:
                (folder/"radiance.npy").symlink_to(d/"radiance.npy")
            np.save(folder/"optical.npy",optical[name])
            if name=="dark":
                np.savez(folder/"optical-sweep.npz",**controls)
        print(f"Fold {fold}: staged both settings and scored the matched optical sweep",flush=True)


def est_dark(image,ev,eye,candidates,expected,raw,perm):
    return score_eye(image*2.**(-ev),False,eye,candidates,expected,raw,perm)[2]


def prepare(root):
    protocol = read_json(SOURCE/"protocol.json")
    rig = read_json(import_module("scripts.corneal_source_report").RIG_PROTOCOL)
    geometry = read_json(eyes.GEOMETRY)
    glints = read_json(eyes.GLINTS)
    reflected,valid = trace(glints,geometry,"limbus")
    truth = target(glints)
    directions = lamp_directions(protocol)
    with workspace_lock(root):
        for fold,roster in enumerate(protocol["folds"],1):
            stage_fold(SOURCE,root,fold,roster,directions,glints,valid,reflected,truth,geometry,rig["lamp_names"])
        for name in SETTINGS:
            out = root/name
            if not (out/"portraits").exists():
                (out/"portraits").symlink_to(SOURCE/"portraits",target_is_directory=True)
            write_json(out/"protocol.json",{**protocol,"appearance":name,"appearance_code":file_hash(__file__),
                                           "test_exposure_ev":-4 if name=="dark" else 0,
                                           "source_protocol":file_hash(SOURCE/"protocol.json")})
        report(root)


def report(root):
    rows = []
    control = {}
    for fold in range(1,6):
        folder = root/"dark"/"trials"/f"fold-{fold}"
        rows.extend(row for row in read_json(folder/"rows.json") if row["split"]=="test")
        with np.load(folder/"optical-sweep.npz") as data:
            for level in data.files:
                control.setdefault(level,[]).append(data[level])
    scores = {level:[accuracy(x) for x in np.moveaxis(np.concatenate(raw),-1,0)] for level,raw in control.items()}
    base = scores["color"][0]
    result = {level:{"pairs":len(rows),"optical":float(vector[0].mean()),"raw_template":float(vector[1].mean()),
                     "shuffled":float(vector[2].mean()),"optical_difference_vs_color":crossed_interval(vector[0]-base,rows)}
              for level,vector in scores.items()}
    write_json(root/"optical-report.json",result)


class AppearanceDetector(source.SourceDetector):
    def __init__(self,mode,lamps,warm,setting):
        super().__init__(mode,lamps,warm)
        self.setting = setting
        self.register_buffer("rgb",torch.tensor(RGB).reshape(1,1,3,1,1))

    def forward(self,inputs):
        if self.has_photo:
            photo = inputs["photo"]
            if self.setting=="grayscale":
                linear = torch.where(photo<=.04045,photo/12.92,((photo+.055)/1.055).pow(2.4))
                y = (linear*self.rgb).sum(dim=2,keepdim=True)
                photo = torch.where(y<=.0031308,12.92*y,1.055*y.pow(1/2.4)-.055).expand_as(photo)
            inputs = {**inputs,"photo":(255*photo).round()/255}
        return super().forward(inputs)


def fit(root, settings, modes, warm):
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    plan = read_json(SOURCE/"protocol.json")
    names = sorted({person for fold in plan["folds"] for subsets in fold.values() for person in subsets["people"]})
    directions = lamp_directions(plan)
    kernel = template_kernel(directions,directions,8)
    crop = ([torch.from_numpy(np.load(SOURCE/"portraits"/f"{person}.npy")).cuda() for person in names]
            if any(name in ("portrait","hybrid","implicit-hybrid") for name in modes) else [])
    kind = "imagenet" if warm else "scratch"
    for setting in settings:
        parent = root/setting
        with workspace_lock(parent/"runs"):
            lock(parent/"runs"/"protocol.json",{"code":file_hash(__file__),"source_trainer":file_hash(source.__file__),
                                              "cohort":file_hash(parent/"protocol.json"),
                                              "schedule":[list(v) for v in source.PHASES],"batch":source.BATCH})
            for fold in range(1,6):
                folder = f"fold-{fold}"
                _,parts,people,data = source.load_fold(parent/"trials"/folder,names,kernel)
                for mode in modes:
                    work = parent/"runs"/folder/kind/mode
                    if (work/"result.json").is_file():
                        continue
                    torch.manual_seed(0)
                    trained = AppearanceDetector(mode,len(directions),warm,setting).cuda()
                    source.train(trained,parts,people,data,crop,work,f"{setting}/{folder}/{kind}/{mode}")
                    del trained
                del data
                source.summarize(parent)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("action",choices=("stage","train"))
    parser.add_argument("--settings",nargs="+",choices=SETTINGS,default=SETTINGS)
    parser.add_argument("--modes",nargs="+",choices=source.MODES,default=source.MODES)
    parser.add_argument("--pretrained",action="store_true")
    args = parser.parse_args()
    if args.action=="stage":
        prepare(args.root.resolve())
    else:
        fit(args.root.resolve(),args.settings,args.modes,args.pretrained)


if __name__ == "__main__":
    main()
