"""Build native LightMatch-style lamp pairs from every staged Laval panorama."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from reverse_cinematography.io import file_hash, product, read_json, srgb_to_linear, workspace_lock, write_json
from reverse_cinematography.sphere import RGB, unit, xyz
from scripts import cornea_tasks_data as optics
from scripts.lightmatch_paired_audit import K0, K1, SIZE
from scripts.lighting_ambiguity_trials import EYE_STUDY, eye_maps
from scripts.polar_calibration_audit import robust_rotation, target, trace, upright


PATCH = 16
GRID = SIZE // PATCH
BRIDGE_COUNT_PER_PERSON = 300


def partition(rows):
    groups = {}
    for catalog in ("indoor", "outdoor"):
        ids = sorted({row["capture_key"] for row in rows if row["catalog"] == catalog})
        order = optics.rng("paper-scale-seen-panorama", catalog).permutation(ids)
        reserved = len(ids)//8
        for keys, split in ((order[:reserved], "val"), (order[reserved:2*reserved], "test"),
                            (order[2*reserved:], "train")):
            for key in keys:
                groups[catalog, key] = split
    parts = [groups[row["catalog"], row["capture_key"]] for row in rows]
    checks = {}
    for row, split in zip(rows, parts, strict=True):
        previous = checks.setdefault(row["source_sha256"], split)
        if previous != split:
            raise ValueError("Duplicate HDR bytes across development and test")
    return parts


def sh_basis(directions):
    x, y, z = directions.T
    h = np.sqrt(15/(4*np.pi))
    return np.stack((np.full_like(x, K0), K1*x, K1*y, K1*z,
                     h*x*y, h*y*z, np.sqrt(5/(16*np.pi))*(3*z*z-1),
                     h*x*z, h*(x*x-y*y)/2), axis=1).astype(np.float32)


def lamp_pairs(person, panorama_rows, parts, weights, directions):
    train = np.flatnonzero(np.asarray(parts) == "train")
    bridge = optics.rng("stage2-panorama", person).choice(train, BRIDGE_COUNT_PER_PERSON, replace=False)
    rows = []
    radiance = []
    for index, scene in enumerate(np.r_[np.arange(len(parts)), bridge]):
        extra = index >= len(parts)
        sky = panorama_rows[scene]
        rng = optics.rng("full-native-pair", person, sky["id"], extra)
        direction = xyz(*np.deg2rad([rng.uniform(-90, 90), rng.uniform(-30, 75)]))
        strength = float(np.exp(rng.uniform(np.log(.5), np.log(4.))))
        nearest = np.argsort(directions @ direction)[-3:]
        key = np.zeros(len(directions), dtype=np.float32)
        key[nearest] = strength/3.
        mirror = parts[scene] == "train" and bool(rng.integers(2))
        realized = unit(directions.T @ key)
        if mirror:
            realized[0] *= -1
            direction[0] *= -1
        rows.append({"person":person, "panorama":sky["id"], "catalog":sky["catalog"], "split":parts[scene],
                     "strength":strength, "mirror":mirror, "stage":"adaptation" if extra else "primary",
                     "continuous":direction.tolist(), "realized":realized.tolist()})
        radiance.append(np.stack((weights[scene], weights[scene]+key[:, None])))
    return rows, np.asarray(radiance, dtype=np.float32)


def load_photo_basis(take, names):
    height, width = 1024, 750
    output = torch.empty((3, len(names), height*width), device="cuda", dtype=torch.float16)
    lut = torch.from_numpy(srgb_to_linear(np.arange(256, dtype=np.float32)/255)).cuda().half()
    for start in range(0, len(names), 16):
        rows = [np.asarray(upright(take/name)) for name in names[start:start+16]]
        pixels = torch.from_numpy(np.stack(rows)).cuda()
        if pixels.shape[1:] != (height, width, 3):
            raise ValueError(f"Expected original upright 1024 × 750 photos in {take}")
        values = lut[pixels.long()].permute(3, 0, 1, 2).reshape(3, len(rows), -1)
        output[:, start:start+len(rows)] = values
    return output


def pack_portraits(frames):
    # Preserve every native pixel in the pooled patch projection, with fixed square padding.
    height, width = frames.shape[-2:]
    pad = (height-width)//2
    padded = F.pad(frames, (pad, pad, 0, 0))
    patches = F.pixel_unshuffle(padded, PATCH)
    compressed = F.adaptive_avg_pool2d(patches, (GRID, GRID))
    return (255*compressed).round().byte().flatten(2).transpose(1, 2)


@torch.inference_mode()
def stage_portraits(rows, radiance, exposures, portrait, basis):
    for start in range(0, len(rows), 12):
        end = min(start+12, len(rows))
        # Integer maps stay at the original raster until the model's patch grouping.
        drive = torch.from_numpy(radiance[start:end].reshape(-1, radiance.shape[2], 3)).cuda().permute(2, 0, 1)
        native = (drive.half() @ basis).permute(1, 0, 2).reshape(-1, 2, 3, 1024, 750).float()
        sampled = native[:, 1, :, ::8, ::8].flatten(1)
        exposure = .78/torch.quantile(sampled, .995, dim=1).clamp_min(.05)
        exposures[start:end] = exposure.cpu().numpy()
        native = (native*exposure[:, None, None, None, None]).clamp_(0, 1)
        display = torch.where(native <= .0031308, 12.92*native, 1.055*native.pow(1/2.4)-.055)
        mirror = [i for i, row in enumerate(rows[start:end]) if row["mirror"]]
        if mirror:
            display[mirror] = display[mirror].flip(-1)
        pixels = pack_portraits(display.flatten(0, 1)).cpu().numpy()
        portrait[start:end] = pixels.reshape(end-start, 2, GRID**2, 3*PATCH**2)


def stage_ray_tiles(person, rows, rgb, geometry, rotation, output):
    side_tiles = []
    for side, definition in enumerate(geometry[person]["eyes"]):
        basis = np.load(EYE_STUDY/"native-basis"/f"{person}-{side}.npy")
        eye = optics.eye_model(geometry[person], definition, rotation, basis)
        response = np.einsum("clp,nlc->npc", eye.data, rgb.reshape(-1, rgb.shape[2], 3), optimize=True)
        luminance = response.clip(0, 1) @ RGB
        (_, mapped), _contrast = eye_maps(luminance, eye)
        side_tiles.append(mapped.reshape(len(rows), 2, 3, optics.GRID, optics.GRID))
    combined = np.concatenate(side_tiles, axis=-1)
    mirror = [i for i, row in enumerate(rows) if row["mirror"]]
    combined[mirror] = combined[mirror, ..., ::-1]
    output[:] = (255*combined.clip(0, 1)).round().astype(np.uint8)


def folds(people, reflected, valid, truth, glints):
    groups = np.array_split(optics.rng("paper-scale-subjects").permutation(sorted(people)), 2)
    specs = []
    rotations = []
    for group in range(2):
        train, test = groups[group].tolist(), groups[1-group].tolist()
        calibration = valid & np.array([row["person"] in train for row in glints])
        rot = robust_rotation(reflected[calibration], truth[calibration])
        specs.append({"train_people":train, "test_people":test, "rotation_vector":rot.as_rotvec().tolist()})
        rotations.append(rot)
    return specs, rotations


def stage(root, source):
    manifest_path = source/"panoramas.json"
    panoramas = read_json(manifest_path)
    parts = partition(panoramas)
    rig = read_json(source/"provenance.json")["inputs"]
    directions = xyz(*np.deg2rad(np.asarray(rig["lamp_degrees"]).T))
    weights = np.load(source/"weights.npy")
    geometry = read_json(optics.GEOMETRY)
    glints = read_json(optics.GLINTS)
    reflected, valid = trace(glints, geometry, "limbus")
    basis = sh_basis(directions)
    mirrored = directions.copy()
    mirrored[:, 0] *= -1
    mirrored_basis = sh_basis(mirrored)
    captures = read_json(optics.ASSETS)["polar"]["subjects"]
    splits, rotations = folds(geometry, reflected, valid, target(glints), glints)
    spec = {
        "code":file_hash(__file__), "laval":file_hash(manifest_path), "integration":file_hash(source/"provenance.json"),
        "laval_weights":file_hash(source/"weights.npy"), "polar":file_hash(optics.ASSETS),
        "geometry":file_hash(optics.GEOMETRY), "glints":file_hash(optics.GLINTS),
        "native_eyes":file_hash(EYE_STUDY/"native-basis"/"provenance.json"),
        "folds":splits, "native_input_hw":[1024,750], "model_patch_grid":[GRID,GRID],
        "paper_adaptation_per_person":BRIDGE_COUNT_PER_PERSON, "lamps":len(directions),
    }
    with workspace_lock(root):
        write_json(root/"protocol.json", spec)
        for person in sorted(geometry):
            with product(root/person, {**spec,"subject":person}) as out:
                if out is None:
                    continue
                rows, radiance = lamp_pairs(person, panoramas, parts, weights, directions)
                n = len(rows)
                portrait = np.lib.format.open_memmap(out/"portrait.npy", "w+", dtype=np.uint8,
                                                     shape=(n, 2, GRID**2, 3*PATCH**2))
                exposures = np.empty(n, dtype=np.float32)
                take = Path(captures[person]["path"])
                photo_basis = load_photo_basis(take, rig["lamp_names"])
                stage_portraits(rows, radiance, exposures, portrait, photo_basis)
                del photo_basis
                portrait.flush()
                radiance *= exposures[:, None, None, None]
                luminance = radiance @ RGB
                labels = (luminance @ basis).astype(np.float32)
                mirror = [i for i, row in enumerate(rows) if row["mirror"]]
                labels[mirror] = luminance[mirror] @ mirrored_basis
                np.save(out/"sh.npy", labels)
                for index, rot in enumerate(rotations):
                    tiled = np.lib.format.open_memmap(out/f"cornea-fold-{index}.npy", "w+", dtype=np.uint8,
                                                       shape=(n, 2, 3, optics.GRID, 2*optics.GRID))
                    stage_ray_tiles(person, rows, radiance, geometry, rot, tiled)
                    tiled.flush()
                write_json(out/"rows.json", rows)
                print(f"{person}: {n} pairs, every panorama and {BRIDGE_COUNT_PER_PERSON} adaptation pairs", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panoramas", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    stage(args.output.resolve(), args.panoramas.resolve())


if __name__ == "__main__":
    main()
