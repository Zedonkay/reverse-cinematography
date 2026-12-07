"""Stage localized-source trials under diffuse-matched lighting at native resolution."""

import argparse
from pathlib import Path

import numpy as np

from reverse_cinematography.io import file_hash, product, read_json, srgb_to_linear, workspace_lock, write_json
from reverse_cinematography.sphere import RGB, xyz
from scripts import cornea_tasks_data as optics
from scripts.lighting_ambiguity_physics import model_for, normalized, raw_templates, template_kernel
from scripts.lighting_ambiguity_trials import eye_maps
from scripts.paper_scale_lightmatch_data import partition
from scripts.polar_calibration_audit import robust_rotation, target, trace, upright


SIZE = 448
PAIRS_PER_PANORAMA = 5
EXTRA = 1500
REPLAY = 2000


def portrait_catalog(ambiguity, output, lamps, people):
    takes = read_json(optics.ASSETS)["polar"]["subjects"]
    basis_path = ambiguity/"face-basis"
    lut = srgb_to_linear(np.arange(256, dtype=np.float32)/255).astype(np.float16)
    spec = {"code":file_hash(__file__), "assets":file_hash(optics.ASSETS), "size":SIZE,
            "mask":file_hash(basis_path/"provenance.json"), "lamps":lamps, "people":people}
    with product(output, spec) as dest:
        if dest is None:
            return
        for person in people:
            mask = np.load(basis_path/f"{person}-mask.npy")
            y, x = np.nonzero(mask)
            x0 = int(np.clip(int(x.min()+x.max())//2-SIZE//2, 0, mask.shape[1]-SIZE))
            y0 = int(np.clip(int(y.min()+y.max())//2-SIZE//2, 0, mask.shape[0]-SIZE))
            cut = (x0,y0,x0+SIZE,y0+SIZE)
            if mask[y0:y0+SIZE,x0:x0+SIZE].sum() != mask.sum():
                raise ValueError(f"Native portrait crop misses qualified face pixels for {person}")
            source = Path(takes[person]["path"])
            saved = np.lib.format.open_memmap(dest/f"{person}.npy", "w+", dtype=np.float16,
                                              shape=(3,len(lamps),SIZE**2))
            for index, lamp in enumerate(lamps):
                original = upright(source/lamp)
                if original.size != mask.shape[::-1]:
                    raise ValueError(f"Native source shape changed for {person}/{lamp}")
                rgb = lut[np.asarray(original.crop(cut))]
                saved[:,index] = rgb.reshape(-1,3).T
            saved.flush()
            print(f"{person}: {len(lamps)} unmasked {SIZE} × {SIZE} native response crops", flush=True)


def candidates_for(prior):
    queries = np.load(prior/"layouts.npy")
    rows = read_json(prior/"rows.json")
    by_kind = {}
    for row, layout in zip(rows, queries, strict=True):
        if row["level"] in ("face-matched","sh-matched"):
            by_kind.setdefault((row["family"],row["level"]),layout)
    return {family:(by_kind[family,"face-matched"], by_kind[family,"sh-matched"])
            for family in sorted({family for family,_kind in by_kind})}


def define_trials(fold, roster, scenes, sky, splits, candidates):
    rows, queries, radiance = [], [], []
    sets = {part:np.flatnonzero(np.asarray(splits)==part) for part in ("train","val","test")}
    for part, ids in (*sets.items(), ("adapt",optics.rng("source-adapt",fold).choice(sets["train"], EXTRA, replace=False))):
        members = roster["train" if part=="adapt" else part]
        people, families = members["people"], members["families"]
        draws = 1 if part=="adapt" else PAIRS_PER_PANORAMA
        values = [(int(i), draw) for i in ids for draw in range(draws)]
        order = optics.rng("source-staging-order",fold,part).permutation(len(values))
        for ordinal, index in enumerate(order):
            scene, draw = values[index]
            rng = optics.rng("localized-source-v1",fold,part,scenes[scene]["id"],draw)
            # The full catalog enters every fold, with people and light families kept split-disjoint.
            person = people[ordinal%len(people)]
            family = families[(ordinal//len(people)+ordinal%len(people))%len(families)]
            matched, harmonic = candidates[family]
            mixing = float(rng.uniform(0,.10))
            pair = matched*(1-mixing)+harmonic*mixing
            strength = float(np.exp(rng.uniform(np.log(.85),np.log(2.15))))
            exposure = .82/(float(sky[scene].sum(axis=0).max())+strength)
            lit = (sky[scene]+strength*pair[...,None])*exposure
            rows.append({"person":person,"family":family,"environment":scenes[scene]["id"],
                         "catalog":scenes[scene]["catalog"],"split":part,"strength":strength,"scene_index":scene})
            queries.append(pair)
            radiance.append(lit)
        people_families = {(row["person"],row["family"]) for row in rows if row["split"]==part}
        if people_families != {(person,family) for person in people for family in families}:
            raise ValueError(f"Incomplete person-by-light coverage in fold {fold} {part}")
    return rows,np.asarray(queries,dtype=np.float32),np.asarray(radiance,dtype=np.float32)


def populate(rows, queries, radiance, geometry, rotation, directions, roster, templates, target_root):
    n = len(rows)
    iris = {name:np.lib.format.open_memmap(target_root/f"{name}.npy","w+",dtype=np.float16,
                                          shape=(n,2,6,optics.GRID,optics.GRID)) for name in ("raw","ray")}
    margins = np.zeros((n,2,3),dtype=np.float32)
    cover = np.zeros(n,dtype=np.float32)
    for person in sorted(geometry):
        selected = np.flatnonzero([row["person"]==person for row in rows])
        coverage = []
        for side in range(2):
            eye = model_for(person,side,geometry,rotation)
            expected = template_kernel(directions,eye.directions,8)
            coverage.append(expected.max(axis=1)>=np.exp(-.5))
            grid = eye.raw_map[1]
            for start in range(0,len(selected),192):
                ids = selected[start:start+192]
                light = radiance[ids].reshape(-1,len(directions),3)
                observed = np.einsum("clp,nlc->npc",eye.data,light,optimize=True).clip(0,1) @ RGB
                (raw,rays), contrast = eye_maps(observed,eye)
                for name,data in (("raw",raw),("ray",rays)):
                    iris[name][ids,:,3*side:3*side+3] = data.reshape(len(ids),2,3,optics.GRID,optics.GRID)
                measured = normalized(contrast.reshape(len(ids),2,-1))
                projected = normalized(queries[ids] @ expected)
                delta = projected[:,0]-projected[:,1]
                margins[ids,:,0] += np.einsum("nwp,np->nw",measured,delta)
                # Match bounded raw-image templates calibrated only on development people.
                rq = normalized(queries[ids] @ templates[side][:,grid])
                rr = normalized(raw[:,1,grid].reshape(len(ids),2,-1))
                margins[ids,:,1] += np.einsum("nwp,np->nw",rr,rq[:,0]-rq[:,1])
                perm = optics.rng("source-shuffle",person,side,start).permutation(measured.shape[-1])
                margins[ids,:,2] += np.einsum("nwp,np->nw",measured[:,:,perm],delta)
        active = np.logical_or.reduce(coverage)
        changed = np.abs(queries[selected,0]-queries[selected,1])
        cover[selected] = changed[:,active].sum(axis=1)/changed.sum(axis=1)
    for array in iris.values():
        array.flush()
    np.save(target_root/"optical.npy",margins)
    np.save(target_root/"coverage.npy",cover)


def stage(root, ambiguity, paper):
    protocol_file = ambiguity/"protocol.json"
    protocol = read_json(protocol_file)
    directories = paper/"panoramas"
    scene_file = directories/"panoramas.json"
    scenes = read_json(scene_file)
    sky = np.load(directories/"weights.npy")
    splits = partition(scenes)
    geometry = read_json(optics.GEOMETRY)
    lamps = protocol["lamp_names"]
    directions = xyz(*np.deg2rad(np.asarray(protocol["lamp_degrees"]).T))
    glints = read_json(optics.GLINTS)
    reflected, valid = trace(glints,geometry,"limbus")
    truth = target(glints)
    spec = {"code":file_hash(__file__),"layouts":file_hash(protocol_file),"native_laval":file_hash(scene_file),
            "native_laval_weights":file_hash(directories/"weights.npy"),"geometry":file_hash(optics.GEOMETRY),
            "glints":file_hash(optics.GLINTS),"folds":protocol["folds"],"lamps":len(lamps),"anchor_bandwidth_deg":8,
            "native_basic":SIZE,"adaptation_pairs":EXTRA,"replay":REPLAY,"rows_per_panorama":PAIRS_PER_PANORAMA}
    with workspace_lock(root):
        write_json(root/"protocol.json",spec)
        for fold,roster in enumerate(protocol["folds"],1):
            prior = ambiguity/f"fold-{fold}"
            fold_spec = {**spec,"fold":fold,"candidate_weights":file_hash(prior/"layouts.npy")}
            with product(root/"trials"/f"fold-{fold}",fold_spec) as output:
                if output is None:
                    continue
                rows, queries, radiance = define_trials(fold,roster,scenes,sky,splits,candidates_for(prior))
                withheld = roster["val"]["families"]+roster["test"]["families"]
                removed_names = {lamps[i] for i in withheld}
                keep = valid & np.array([row["person"] in roster["train"]["people"] and row["lamp"] not in removed_names
                                         for row in glints])
                rotation = robust_rotation(reflected[keep],truth[keep])
                dev_lamps = ~np.isin(np.arange(len(lamps)),withheld)
                templates = raw_templates(roster["train"]["people"],geometry,rotation,directions,dev_lamps)
                populate(rows,queries,radiance,geometry,rotation,directions,roster,templates,output)
                write_json(output/"rows.json",rows)
                np.save(output/"queries.npy",queries)
                np.save(output/"radiance.npy",radiance)
                test = np.array([row["split"]=="test" for row in rows])
                m = np.load(output/"optical.npy")[test]*np.array([1,-1])[None,:,None]
                acc = ((m>0)+.5*(m==0)).mean(axis=(0,1))
                print(f"Fold {fold}: {len(rows)} pairs, {test.sum()} held out; optical/raw/shuffled {acc}",flush=True)
        portrait_catalog(ambiguity,root/"portraits",lamps,sorted(geometry))


def main():
    base = Path("/data/ishayu/datasets")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    stage(args.output.resolve(),base/"reverse-cinematography-lighting-ambiguity",
          base/"reverse-cinematography-paper-scale")


if __name__ == "__main__":
    main()
