"""Expand the training renders and keep the original validation and test rows."""

import argparse
from pathlib import Path

import numpy as np

from reverse_cinematography.io import file_hash, product, read_json, workspace_lock, write_json
from reverse_cinematography.sphere import RGB, xyz
from scripts import cornea_tasks_data as eyes
from scripts import corneal_source_sweep as sweep
from scripts.lighting_ambiguity_physics import model_for, template_kernel
from scripts.lighting_ambiguity_trials import eye_maps
from scripts.paper_scale_lightmatch_data import partition
from scripts.polar_calibration_audit import robust_rotation, target, trace


def expand(fold, parts, scenes, sky, directions, layouts, blocks, people, distances, draws):
    rows, radiance = [], []
    for draw in range(draws):
        if draw == 0:
            indices = np.arange(len(scenes))
        else:
            indices = np.flatnonzero(np.array(parts) == "train")
        chosen = [dict(scenes[i], id=f"{scenes[i]['id']}|{draw}") if draw else scenes[i] for i in indices]
        identifiers = {row["id"]: scenes[i]["id"] for row, i in zip(chosen, indices, strict=True)}
        fields, values = sweep.trial_plan(fold, [parts[i] for i in indices], chosen, sky[indices], directions,
                                          layouts, blocks, people, distances)
        for field in fields:
            field["environment"] = identifiers[field["environment"]]
            field["render_draw"] = draw
        rows.extend(fields)
        radiance.append(values)
    return rows, np.concatenate(radiance)


def projections(folder, rows, illumination, geometry, directions, rotation):
    count = len(rows)
    raw = np.lib.format.open_memmap(folder / "raw.npy", "w+", dtype=np.float16,
                                   shape=(count, 6, eyes.GRID, eyes.GRID))
    rays = np.lib.format.open_memmap(folder / "rays.npy", "w+", dtype=np.float16,
                                    shape=(count, len(directions), 12))
    for person, details in sorted(geometry.items()):
        indices = np.flatnonzero([r["person"] == person for r in rows])
        eye_supports = []
        for i, _description in enumerate(details["eyes"]):
            eye = model_for(person, i, geometry, rotation)
            near = template_kernel(directions, eye.directions, 5)
            medium = template_kernel(directions, eye.directions, 11)
            near_mass = np.maximum(near.sum(axis=1), 1)
            medium_mass = np.maximum(medium.sum(axis=1), 1)
            nearby = near.max(axis=1)
            eye_supports.append(nearby)
            for start in range(0, len(indices), 192):
                ids = indices[start:start + 192]
                exposed = np.einsum("clp,nlc->npc", eye.data, illumination[ids], optimize=True).clip(0, 1)
                values = exposed @ RGB
                (pixels, _old_grid), contrast = eye_maps(values, eye)
                raw[ids, i * 3:i * 3 + 3] = pixels.reshape(-1, 3, eyes.GRID, eyes.GRID)
                # The feature channels retain fixed photometric scales. No per-image
                # peak normalization is used, so dim or missing glints stay dim.
                projected = np.stack((
                    values @ (medium / medium_mass[:, None]).T * 3,
                    contrast @ (near / near_mass[:, None]).T * 40,
                    contrast @ (medium / medium_mass[:, None]).T * 40,
                    np.sqrt(contrast**2 @ (near / near_mass[:, None]).T) * 35,
                    np.broadcast_to(nearby, (len(ids), len(directions))),
                    np.broadcast_to(np.log1p(near_mass) / 6, (len(ids), len(directions))),
                ), axis=-1)
                rays[ids, :, i * 6:i * 6 + 6] = projected
        supported = np.maximum.reduce(eye_supports) >= np.exp(-.5 * (8 / 5)**2)
        key = np.asarray([rows[k]["key"] for k in indices])
        fill = np.asarray([rows[k]["fill"] for k in indices])
        for k, key_seen, fill_seen in zip(indices, supported[(key @ directions.T).argmax(1)],
                                         supported[(fill @ directions.T).argmax(1)], strict=True):
            rows[k].update(key_supported=bool(key_seen), fill_supported=bool(fill_seen))
        print(f"{person}: {len(indices):,} native-eye renders", flush=True)
    raw.flush()
    rays.flush()


def stage(root, folds, draws):
    rig = read_json(sweep.RIG)
    degrees = np.asarray(rig["lamp_degrees"])
    directions = xyz(*np.deg2rad(degrees.T))
    distances, areas = sweep.angular_grid(directions)
    layouts = sweep.layouts(distances, areas, directions, degrees)
    geometry, glints = read_json(eyes.GEOMETRY), read_json(eyes.GLINTS)
    blocks, people = sweep.balanced_blocks(layouts, degrees, geometry)
    rays, valid = trace(glints, geometry, "limbus")
    truth = target(glints)
    file = sweep.PANORAMAS / "panoramas.json"
    scenes = read_json(file)
    parts = partition(scenes)
    smooth = np.exp(-.5 * (distances / 40.) ** 2) * areas[:, None]
    smooth /= smooth.sum(axis=0)
    weights = np.load(sweep.PANORAMAS / "weights.npy")
    sky = np.einsum("ij,njc->nic", smooth.astype(np.float32), weights, optimize=True)
    sky /= ((sky.sum(axis=1) @ RGB)[:, None, None])
    spec = {"code": file_hash(__file__), "source_sweep": file_hash(sweep.__file__),
            "panoramas": file_hash(file), "weights": file_hash(sweep.PANORAMAS / "weights.npy"),
            "geometry": file_hash(eyes.GEOMETRY), "glints": file_hash(eyes.GLINTS),
            "rig": file_hash(sweep.RIG), "draws": draws, "directions": directions.tolist()}
    for fold in folds:
        path = root / "trials" / f"fold-{fold + 1}"
        with product(path, {**spec, "fold": fold + 1}) as staged:
            if staged is None:
                continue
            rows, illumination = expand(fold, parts, scenes, sky, directions, layouts, blocks, people,
                                        distances, draws)
            indices = sweep.folds_parts(rows)
            if tuple(len(ids) for ids in indices.values()) != (10986 * draws, 1860, 1782):
                raise ValueError(f"Unexpected split sizes at fold {fold + 1}")
            train = {rows[i]["person"] for i in indices["train"]}
            withheld = set(blocks[fold] + blocks[(fold + 1) % 5])
            excluded = {rig["lamp_names"][i] for i in withheld}
            use = valid & np.array([g["person"] in train and g["lamp"] not in excluded for g in glints])
            rotation = robust_rotation(rays[use], truth[use])
            projections(staged, rows, illumination, geometry, directions, rotation)
            np.save(staged / "illumination.npy", illumination.astype(np.float16))
            write_json(staged / "rows.json", rows)
            print(f"Fold {fold + 1} ready: {len(rows):,} images", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--folds", type=int, nargs="+", choices=range(1, 6), default=[1])
    parser.add_argument("--draws", type=int, default=6)
    args = parser.parse_args()
    if args.draws < 2:
        parser.error("--draws must be at least 2")
    with workspace_lock(args.root):
        stage(args.root, [f - 1 for f in args.folds], args.draws)


if __name__ == "__main__":
    main()
