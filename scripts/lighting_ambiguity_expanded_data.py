"""Render a larger matched-lighting cohort as native, eye-masked face crops."""

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from reverse_cinematography.io import file_hash, product, read_json, workspace_lock, write_json
from reverse_cinematography.sphere import xyz
from scripts import cornea_tasks_data as eyes
from scripts.lighting_ambiguity_trials import EYE_STUDY, LEVELS, VIEWS, populate_eyes
from scripts.polar_calibration_audit import robust_rotation, target, trace


SIZE = 448
DRAWS = {"train": 16, "val": 8, "test": 12}


def make_trials(prior, roster, fold, maps):
    old_rows = read_json(prior/"rows.json")
    previous = np.load(prior/"layouts.npy")
    layout = {}
    for row, pair in zip(old_rows, previous, strict=True):
        key = row["family"], row["level"]
        if key in layout:
            np.testing.assert_array_equal(layout[key], pair)
        else:
            layout[key] = pair
    rows, weights, queries = [], [], []
    for split, members in roster.items():
        environments = [entry for entry in maps if entry["partition"] == split]
        for person in sorted(members["people"]):
            for anchor in sorted(members["families"]):
                rng = eyes.rng("expanded-ambiguity", fold, person, anchor)
                chosen = rng.choice(len(environments), DRAWS[split], replace=False)
                for env_index in chosen:
                    environment = environments[env_index]
                    yaw = int(rng.integers(len(environment["weights"])))
                    ambient = environment["weights"][yaw]
                    strength = float(rng.uniform(.85, 2.15))
                    shared_exposure = .82 / (ambient.sum(axis=0).max() + strength)
                    for level in LEVELS:
                        pair = layout[anchor, level]
                        radiant = (ambient + strength*pair[..., None]) * shared_exposure
                        rows.append({"person":person, "split":split, "family":anchor, "level":level,
                                     "scene":environment["id"], "yaw_index":yaw, "strength":strength})
                        weights.append(radiant)
                        queries.append(pair)
    return rows, np.asarray(weights, dtype=np.float32), np.asarray(queries)


def native_box(mask):
    y, x = np.nonzero(mask)
    center = (int(x.min()+x.max())//2, int(y.min()+y.max())//2)
    x0 = int(np.clip(center[0]-SIZE//2, 0, mask.shape[1]-SIZE))
    y0 = int(np.clip(center[1]-SIZE//2, 0, mask.shape[0]-SIZE))
    crop = mask[y0:y0+SIZE, x0:x0+SIZE]
    if crop.shape != (SIZE, SIZE) or crop.sum() != mask.sum():
        raise ValueError("The native crop clipped qualified face pixels")
    return crop


@torch.inference_mode()
def render_faces(basis, person, selection, rgb, destination):
    mask = torch.from_numpy(native_box(np.load(basis/f"{person}-mask.npy"))).cuda()
    captured = torch.from_numpy(np.load(basis/f"{person}-rgb.npy")).cuda().float()
    transfer = captured.permute(2, 0, 1).contiguous()
    for start in range(0, len(selection), 24):
        ids = selection[start:start+24]
        mix = torch.from_numpy(rgb[ids].reshape(-1, rgb.shape[2], 3)).cuda().permute(2, 0, 1)
        values = (mix @ transfer).permute(1, 2, 0).clamp(0, 1)
        display = torch.where(values <= .0031308, 12.92*values, 1.055*values.pow(1/2.4)-.055)
        crop = torch.zeros((len(values), SIZE, SIZE, 3), device="cuda", dtype=torch.uint8)
        crop[:, mask] = (255*display).round().to(torch.uint8)
        destination[ids] = crop.reshape(len(ids), 2, SIZE, SIZE, 3).cpu().numpy()


def stage(root, output):
    protocol_file = root/"protocol.json"
    protocol = read_json(protocol_file)
    geometry = read_json(eyes.GEOMETRY)
    directions = xyz(*np.deg2rad(np.asarray(protocol["lamp_degrees"]).T))
    maps = read_json(eyes.ENVIRONMENTS)
    eyes.ambient_weights(maps, directions)
    basis = root/"face-basis"
    glints = read_json(eyes.GLINTS)
    reflected, valid = trace(glints, geometry, "limbus")
    truth = target(glints)
    spec = {
        "code": file_hash(__file__), "protocol": file_hash(protocol_file), "raster_hw":[SIZE, SIZE],
        "draws_per_family": DRAWS, "eye_code": file_hash(eyes.__file__),
        "original_face_basis": file_hash(basis/"provenance.json"),
        "original_eyes": file_hash(EYE_STUDY/"native-basis/provenance.json"),
    }
    with workspace_lock(output):
        write_json(output/"protocol.json", spec)
        for fold, roster in enumerate(protocol["folds"], 1):
            prior = root/f"fold-{fold}"
            previous = {**spec, "fold":fold, "layouts":file_hash(prior/"layouts.npy")}
            with product(output/f"fold-{fold}", previous) as temp:
                if temp is None:
                    continue
                rows, rgb, queries = make_trials(prior, roster, fold, maps)
                withheld = {protocol["lamp_names"][i] for split in ("val", "test")
                            for i in roster[split]["families"]}
                keep = valid & np.array([r["person"] in roster["train"]["people"] and r["lamp"] not in withheld
                                         for r in glints])
                rotation = robust_rotation(reflected[keep], truth[keep])
                count = len(rows)
                face = np.lib.format.open_memmap(temp/"face.npy", "w+", dtype=np.uint8,
                                                shape=(count, 2, SIZE, SIZE, 3))
                names = [f"{mode}-{view}" for mode in ("raw", "ray") for view in VIEWS] + ["shuffle-native"]
                eye = {name: np.lib.format.open_memmap(temp/f"{name}.npy", "w+", dtype=np.float16,
                                                      shape=(count, 2, 6, eyes.GRID, eyes.GRID)) for name in names}
                optical = np.zeros((count, 2), dtype=np.float32)
                for part, subset in roster.items():
                    for person in sorted(subset["people"]):
                        ids = np.flatnonzero([r["person"]==person for r in rows])
                        populate_eyes(rows, ids, queries, rgb, geometry, rotation, directions, eye, optical)
                        render_faces(basis, person, ids, rgb, face)
                        print(f"Fold {fold} {part} {person}: {len(ids)} pairs", flush=True)
                for array in (face, *eye.values()):
                    array.flush()
                write_json(temp/"rows.json", rows)
                np.save(temp/"layouts.npy", queries)
                np.save(temp/"optical.npy", optical)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(2)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    stage(args.study.resolve(), args.output.resolve())


if __name__ == "__main__":
    main()
