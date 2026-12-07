"""Evaluate the ambiguity benchmark under every original full-resolution Laval Outdoor HDRI."""

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import subprocess
import tarfile

import cv2
import numpy as np
from scipy.spatial import cKDTree
import torch

from reverse_cinematography.io import file_hash, product, read_json, workspace_lock, write_json
from reverse_cinematography.sphere import RGB, xyz
from scripts import cornea_tasks_data as eyes
from scripts import lighting_modalities as lighting
from scripts.cornea_tasks_study import paired_bootstrap
from scripts.lighting_ambiguity_expanded_data import SIZE, render_faces
from scripts.lighting_ambiguity_physics import accuracy, raw_templates, template_kernel, trial_margins
from scripts.lighting_ambiguity_study import CandidateRanker, SEEDS, score
from scripts.lighting_ambiguity_trials import populate_eyes, populate_face
from scripts.polar_calibration_audit import robust_rotation, target, trace
from scripts.train_native_laval import native_encoder


ARCHIVE = Path("/data/ishayu/datasets/laval-hdr/outdoorPanosExr.tgz")
SIZE_WH = (7768, 3884)


def lamp_bins(directions):
    width, height = SIZE_WH
    az = 2*np.pi*((np.arange(width)+.5)/width-.5)
    el = np.pi*(.5-(np.arange(height)+.5)/height)
    tree = cKDTree(directions)
    bins = np.empty((height, width), dtype=np.uint8)
    for start in range(0, height, 32):
        distance = xyz(az[None, :], el[start:start+32, None])
        bins[start:start+32] = tree.query(distance, workers=6)[1]
    return bins, np.cos(el).astype(np.float32)


def integrate(member, blob, expected, bins, area, number):
    digest = sha256(blob).hexdigest()
    if expected and digest != expected["source_sha256"]:
        raise ValueError(f"Changed source bytes for {member}")
    image = cv2.imdecode(np.frombuffer(blob, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if image is None or image.shape != (*bins.shape, 3) or not np.isfinite(image).all():
        raise ValueError(f"Could not decode original raster {member}")
    del blob
    yaw = int(eyes.rng("native-outdoor-yaw", member).integers(4))
    projected = bins if not yaw else np.roll(bins, -bins.shape[1]*yaw//4, axis=1)
    flattened = projected.ravel().astype(np.intp)
    result = np.stack([np.bincount(flattened, weights=(np.maximum(image[..., channel], 0.)*area[:, None]).ravel(),
                                    minlength=number) for channel in (2, 1, 0)], axis=1)
    power = float(result.sum(axis=0) @ RGB)
    if power <= 0:
        raise ValueError(f"Panorama has nonpositive energy {member}")
    return {"member":member, "source_sha256":digest, "source_wh":SIZE_WH,
            "prior_benchmark":expected["id"] if expected else None,
            "yaw_degrees":90*yaw, "weights":(result/power).astype(np.float32).tolist()}


def stage_native_weights(root, directions, workers):
    output = root/"outdoor-native"/"panoramas"
    previous = {r["member"]:r for r in read_json(eyes.ENVIRONMENTS) if r["partition"] == "test"}
    source_inventory = ARCHIVE.with_name("outdoor-members.txt")
    source_hash = dict(reversed(line.split()) for line in ARCHIVE.with_name("SHA256SUMS").read_text().splitlines())
    protocol = {"code":file_hash(__file__), "sources":file_hash(source_inventory), "source_wh":SIZE_WH,
                "archive":source_hash[ARCHIVE.name], "lamps":file_hash(root/"protocol.json"),
                "old_environments":file_hash(eyes.ENVIRONMENTS)}
    with workspace_lock(output.parent), product(output, protocol) as temp:
        if temp is not None:
            bins, area = lamp_bins(directions)
            expected = {s for s in source_inventory.read_text().splitlines() if s.endswith(".exr")}
            expected_count = len(expected)
            records = []
            inflight = deque()
            with subprocess.Popen(["pigz", "-p", "4", "-dc", str(ARCHIVE)], stdout=subprocess.PIPE) as process:
                try:
                    with ThreadPoolExecutor(max_workers=workers) as pool:
                        with tarfile.open(fileobj=process.stdout, mode="r|", bufsize=2**20) as archive:
                            for item in archive:
                                if item.name not in expected:
                                    continue
                                expected.remove(item.name)
                                with archive.extractfile(item) as entry:
                                    blob = entry.read()
                                inflight.append(pool.submit(integrate, item.name, blob, previous.get(item.name),
                                                            bins, area, len(directions)))
                                if len(inflight) >= workers:
                                    records.append(inflight.popleft().result())
                                    if len(records) % 16 == 0:
                                        print(f"Integrated {len(records)}/{expected_count} original panoramas", flush=True)
                            while inflight:
                                records.append(inflight.popleft().result())
                        while process.stdout.read(2**20):
                            pass
                    if process.wait() or expected or len(records) != expected_count:
                        raise ValueError("Incomplete Laval archive read")
                finally:
                    process.stdout.close()
                    if process.poll() is None:
                        process.terminate()
            if len({row["source_sha256"] for row in records}) != expected_count:
                raise ValueError("Duplicate native panoramas")
            write_json(temp/"scenes.json", sorted(records, key=lambda row:row["member"]))
            print(f"Verified and integrated all {len(records)} original panoramas", flush=True)
    return read_json(output/"scenes.json")


def evaluate(root, protocol, directions, scenes):
    output = root/"outdoor-native"/"evaluation"
    with workspace_lock(output):
        geometry = read_json(eyes.GEOMETRY)
        glints = read_json(eyes.GLINTS)
        reflected, valid = trace(glints, geometry, "limbus")
        truth = target(glints)
        arch, revision, _ = lighting.BACKBONES["small"]
        location = lighting.snapshot_download(f"timm/{arch}.lvd1689m", revision=revision,
                                              allow_patterns=["model.safetensors"], local_files_only=True)
        encoder = native_encoder(Path(location)/"model.safetensors").eval()
        kernel = template_kernel(directions, directions, 8)
        split = np.array_split(eyes.rng("native-outdoor-trials").permutation(len(scenes)), len(protocol["folds"]))
        all_rows, all_scores = [], {}
        for fold, (roster, environment_ids) in enumerate(zip(protocol["folds"], split, strict=True), 1):
            folder = root/f"fold-{fold}"
            layout_ids = np.load(folder/"layouts.npy")
            lamps = {row["family"]:layout_ids[i] for i, row in enumerate(read_json(folder/"rows.json"))
                     if row["split"]=="test" and row["level"]=="face-matched"}
            omitted = roster["val"]["families"]+roster["test"]["families"]
            available = ~np.isin(np.arange(len(directions)), omitted)
            withheld = {protocol["lamp_names"][i] for i in omitted}
            keep = valid & np.array([row["person"] in roster["train"]["people"] and row["lamp"] not in withheld
                                     for row in glints])
            rotation = robust_rotation(reflected[keep], truth[keep])
            templates = raw_templates(roster["train"]["people"], geometry, rotation, directions, available)
            rows, pairs, radiance = [], [], []
            for ix in environment_ids:
                scene = scenes[ix]
                rng = eyes.rng("native-outdoor-pair", scene["member"])
                ambient = np.asarray(scene["weights"], dtype=np.float32)
                for person in roster["test"]["people"]:
                    for family in rng.choice(sorted(lamps), 2, replace=False):
                        strength = float(rng.uniform(.85, 2.15))
                        exposure = .82/(float(ambient.sum(axis=0).max())+strength)
                        pairs.append(lamps[family])
                        radiance.append((ambient+strength*lamps[family][..., None])*exposure)
                        rows.append({"fold":fold, "person":person, "family":int(family), "split":"test",
                                     "environment":scene["member"], "prior_benchmark":scene["prior_benchmark"]})
            queries = np.asarray(pairs)
            rgb = np.asarray(radiance, dtype=np.float32)
            shape = (len(rows), 2, lighting.GRID**2, encoder.num_features)
            features = np.empty(shape, dtype=np.float16)
            native_face = np.empty((len(rows), 2, SIZE, SIZE, 3), dtype=np.uint8)
            photometry = np.empty((len(rows), 2, 16**2*3), dtype=np.float32)
            eye_names = [f"{mode}-{view}" for mode in ("raw", "ray") for view in ("native", "quarter", "occluded")]
            eye_arrays = {name:np.empty((len(rows), 2, 6, eyes.GRID, eyes.GRID), dtype=np.float16)
                          for name in (*eye_names, "shuffle-native")}
            optical = np.empty((len(rows), 2), dtype=np.float32)
            for person in roster["test"]["people"]:
                ids = np.flatnonzero([row["person"]==person for row in rows])
                populate_face(rows, ids, rgb, root/"face-basis", encoder, features)
                render_faces(root/"face-basis", person, ids, rgb, native_face)
                populate_eyes(rows, ids, queries, rgb, geometry, rotation, directions, eye_arrays, optical)
                shade = np.load(root/"face-pooling"/f"{person}.npy")
                photometry[ids] = np.einsum("nklc,lpc->nkpc", rgb[ids], shade, optimize=True).reshape(len(ids), 2, -1)
            values = {"face":torch.from_numpy(features).cuda(), "shading":torch.from_numpy(photometry).cuda(),
                      "candidates":torch.from_numpy(queries @ kernel).cuda()}
            model = CandidateRanker("face", len(directions), encoder.num_features).cuda()
            face = []
            for seed in SEEDS:
                state = torch.load(root/"runs"/f"fold-{fold}"/f"face-{seed}.pt", map_location="cpu", weights_only=True)
                model.load_state_dict(state["weights"])
                face.append(score(model, values, "face", np.arange(len(rows)), "native")[1])
            margins = trial_margins(rows, queries, rgb, geometry, roster["test"]["people"], rotation, directions,
                                    templates, fold)["native"]
            np.testing.assert_allclose(margins["physical rays"], optical, atol=5e-6)
            margins["masked face"] = np.mean(face, axis=0)
            for mode, values in margins.items():
                all_scores.setdefault(mode, []).extend(accuracy(values).tolist())
            all_rows.extend(rows)
            fold_dir = output/f"fold-{fold}"
            fold_dir.mkdir(exist_ok=True)
            write_json(fold_dir/"rows.json", rows)
            np.savez(fold_dir/"native-inputs.npz", face=native_face, candidates=queries @ kernel,
                     raw=eye_arrays["raw-native"], ray=eye_arrays["ray-native"],
                     shuffle=eye_arrays["shuffle-native"])
            print(f"Fold {fold}: scored {len(rows)} pairs from {len(environment_ids)} full-resolution panoramas", flush=True)
        write_json(output/"scores.json", {"rows":all_rows, "accuracy":all_scores})
        summarize(all_rows, all_scores, output/"report.json")


def summarize(rows, scores, output):
    include = {"all native HDRIs":np.ones(len(rows), dtype=bool),
               "unseen native HDRIs":np.array([row["prior_benchmark"] is None for row in rows])}
    report = {}
    for setting, selected in include.items():
        subset = [row for row, take in zip(rows, selected, strict=True) if take]
        values = {name:np.asarray(vector)[selected] for name, vector in scores.items()}
        differences = {f"physical rays vs {name}":paired_bootstrap(values["physical rays"]-acc, subset, 61)
                       for name, acc in values.items() if name != "physical rays"}
        report[setting] = {"pairs":len(subset), "panoramas":len({row["environment"] for row in subset}),
                           "median_face_rms":float(np.median([row["native_face_rms"] for row in subset])),
                           "accuracy":{name:float(value.mean()) for name, value in values.items()},
                           "paired":differences}
    write_json(output, report)
    print(report, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    torch.set_num_threads(4)
    cv2.setNumThreads(2)
    root = args.study.resolve()
    protocol = read_json(root/"protocol.json")
    directions = xyz(*np.deg2rad(np.asarray(protocol["lamp_degrees"]).T))
    scenes = stage_native_weights(root, directions, args.workers)
    evaluate(root, protocol, directions, scenes)


if __name__ == "__main__":
    main()
