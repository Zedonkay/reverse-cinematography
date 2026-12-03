"""Re-run the POLAR ambient experiment with Laval and score the prior models on the same holdout."""

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

from reverse_cinematography.io import file_hash, linear_to_srgb, product, read_json, workspace_lock, write_json
from reverse_cinematography.model import lock
from scripts.lighting_modalities import SIZE, SphericalEstimator, directions, score


REFERENCE = Path("work/semester-project/full-scale").resolve()


def stage_composites(root, ambient, maps, previous_data):
    lamp_table, filenames, directions, front = ambient.lamp_directions()
    base = read_json(ambient.STUDY / "paper-reproduction" / "assets.json")["polar"]["subjects"]
    roster = read_json(ambient.STUDY / "polar-ray-training" / "identity-splits.json")
    old_labels = read_json(previous_data / "labels.json")
    old_val = read_json(previous_data / "split.json")["val"]
    old_geometry = read_json(previous_data / "geometry.json")
    protocol = {
        "code": file_hash(__file__), "ambient_code": file_hash(ambient.__file__),
        "geometry_code": file_hash(ambient.ray.__file__),
        "lamp_table": file_hash(lamp_table), "environments": file_hash(root / "environments.json"),
        "takes": {person: record["checksums"] for person, record in base.items()}, "roster": roster,
        "validation": file_hash(previous_data / "provenance.json"),
    }
    with product(root / "dataset", protocol) as output:
        if output is None:
            return
        environments = [row for row in maps if row["partition"] != "val"]
        ambient.integrate_environments(environments, directions)
        selected = {part: [row for row in environments if row["partition"] == part] for part in ("train", "test")}
        count = len(old_val) + ambient.REPLICATIONS * sum(
            len(set(roster[part]) & base.keys()) * len(entries) for part, entries in selected.items()
        )
        shapes = {"full": (SIZE, SIZE, 3)}
        shapes.update({key: (ambient.ray.GRID, ambient.ray.GRID, 6)
                       for key in ("cornea", "raw-eye", "shuffled-rays")})
        arrays = {name: np.lib.format.open_memmap(output / f"{name}.npy", "w+", dtype=np.uint8,
                                                  shape=(count, *shape)) for name, shape in shapes.items()}
        for name, array in arrays.items():
            original = np.load(previous_data / f"{name}.npy", mmap_mode="r")
            array[:len(old_val)] = original[old_val]
        rows = [old_labels[i] for i in old_val]
        splits = {"train": [], "val": list(range(len(old_val))), "test": []}
        calibration = {row["person"]: old_geometry[row["person"]] for row in rows}
        with ambient.mp.solutions.face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1,
                                                    refine_landmarks=True) as mesh:
            for part, entries in selected.items():
                for person in sorted(set(roster[part]) & base.keys()):
                    take = Path(base[person]["path"])
                    reference, box, projectors = ambient.camera_geometry(take, mesh)
                    photo, eyes = ambient.basis_for_take(take, filenames, box, projectors)
                    basis = [np.ascontiguousarray(array.transpose(2, 0, 1)) for array in (photo, *eyes)]
                    calibration[person] = {"anchor_frame": reference, "crop_xyxy": box, "camera": "C12"}
                    for environment in entries:
                        rgb_weights = environment["maps"].copy()
                        rng = np.random.default_rng(ambient.seeds(person, environment["id"]))
                        lamps = rng.choice(front, size=ambient.REPLICATIONS, replace=False)
                        ratios = np.tile(np.array([.55, .85, 1.25, 2.]), ambient.REPLICATIONS // 4)
                        rng.shuffle(ratios)
                        rgb_weights[np.arange(ambient.REPLICATIONS), lamps] += ratios[:, None]
                        rgb_weights /= rgb_weights.sum(axis=1).max(axis=-1)[:, None, None]
                        weights = np.ascontiguousarray(rgb_weights.transpose(2, 0, 1))
                        rendered = [
                            np.rint(255 * linear_to_srgb((weights @ pixels).transpose(1, 2, 0))).astype(np.uint8)
                            for pixels in basis
                        ]
                        for draw, lamp in enumerate(lamps):
                            index = len(rows)
                            arrays["full"][index] = rendered[0][draw].reshape(SIZE, SIZE, 3)
                            eye_maps = ambient.eye_inputs(
                                [array[draw] for array in rendered[1:]], projectors,
                                ambient.seeds(person, environment["id"], str(draw)),
                            )
                            for name, eye_map in zip(("cornea", "raw-eye", "shuffled-rays"), eye_maps, strict=True):
                                arrays[name][index] = eye_map
                            splits[part].append(index)
                            rows.append({"person": person, "environment": environment["id"],
                                         "key_ratio": float(ratios[draw]), "lamp": filenames[lamp],
                                         "direction": directions[lamp].tolist()})
                    print(f"{part} {person}: {len(rows)} total composites", flush=True)
        if len(rows) != count:
            raise ValueError("Unexpected number of POLAR composites")
        for array in arrays.values():
            array.flush()
        write_json(output / "labels.json", rows)
        write_json(output / "split.json", splits)
        write_json(output / "geometry.json", calibration)
        print("Composites:", {key: len(indices) for key, indices in splits.items()}, flush=True)


def check_matched_rosters(data, previous):
    rows = read_json(data / "labels.json")
    old_rows = read_json(previous / "labels.json")
    splits = read_json(data / "split.json")
    old_splits = read_json(previous / "split.json")
    if [rows[i] for i in splits["val"]] != [old_rows[i] for i in old_splits["val"]]:
        raise ValueError("Checkpoint selection must use the same validation composites")
    if len(splits["train"]) != len(old_splits["train"]):
        raise ValueError("Laval and Poly Haven must use the same training budget")
    for partition in splits:
        people = {rows[i]["person"] for i in splits[partition]}
        if people != {old_rows[i]["person"] for i in old_splits[partition]}:
            raise ValueError(f"The POLAR subject roster changed in {partition}")


def matched_transfer(root, ambient, source, crossed_interval, summary):
    data = root / "dataset"
    rows = read_json(data / "labels.json")
    splits = read_json(data / "split.json")
    test = np.asarray(splits["test"])
    labels = [rows[index] for index in test]
    laval = read_json(root / "runs" / "test.json")
    if labels != laval["labels"]:
        raise ValueError("Laval test predictions do not match the frozen roster")
    people = [row["person"] for row in labels]
    panoramas = [row["environment"] for row in labels]

    source_protocol = read_json(source / "protocol.json")
    laval_protocol = read_json(root / "runs" / "protocol.json")
    for key in ("code", "backbone", "epochs", "seeds", "batch_size"):
        if source_protocol[key] != laval_protocol[key]:
            raise ValueError(f"Training protocol differs at {key}")
    regimes = ("frozen-dinov3", "scratch")
    weights = {(regime, name, seed): source / f"{regime}-{name}-{seed}.pt"
               for regime in regimes for name in ambient.CONDITIONS for seed in source_protocol["seeds"]}
    protocol = {
        "code": file_hash(__file__), "training": file_hash(source / "protocol.json"),
        "laval_scores": file_hash(root / "runs" / "test.json"),
        "input": laval_protocol["inputs"], "test_split": file_hash(data / "split.json"),
        "weights": {f"{regime}/{name}/{seed}": file_hash(path) for (regime, name, seed), path in weights.items()},
    }
    with product(root / "polyhaven-transfer", protocol) as output:
        if output is None:
            return
        truth = torch.tensor([row["direction"] for row in rows], dtype=torch.float32, device="cuda")
        anchors = directions().cuda()
        errors = {regime: {} for regime in regimes}
        report = {regime: {} for regime in regimes}
        for regime in regimes:
            scratch = regime == "scratch"
            for name, modalities in ambient.CONDITIONS.items():
                eye = name if name in ("raw-eye", "shuffled-rays") else "cornea"
                folder = data if scratch else root / "runs" / f"features-{eye}"
                eye_file = eye if scratch else "cornea"
                arrays = {"full": np.load(folder / "full.npy", mmap_mode="r"),
                          "cornea": np.load(folder / f"{eye_file}.npy", mmap_mode="r")}
                values = []
                for seed in source_protocol["seeds"]:
                    model = SphericalEstimator(scratch, len(anchors), "small").cuda()
                    state = torch.load(weights[regime, name, seed], map_location="cpu", weights_only=True)
                    model.load_state_dict(state["weights"])
                    values.append(score(model, arrays, truth, test, modalities, anchors, 80, "cuda").tolist())
                    del model, state
                errors[regime][name] = values
                trained = laval["scores"][regime][name]
                report[regime][name] = {
                    "laval_indoor": summary(trained, people), "poly_haven": summary(values, people),
                    "laval_minus_poly_haven": crossed_interval(trained, values, people, panoramas),
                }
                print(regime, name, report[regime][name]["laval_minus_poly_haven"], flush=True)
        write_json(output / "predictions.json", {"labels": labels, "errors_deg": errors})
        write_json(output / "report.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    root = args.output.resolve()
    if root == REFERENCE / "ambient":
        raise ValueError("Use a new study directory for Laval")

    sys.path.insert(0, str(REFERENCE))
    import ambient_study
    import ambient_results
    from summarize import summary

    maps = read_json(root / "maps" / "environments.json")
    previous = read_json(REFERENCE / "ambient" / "environments.json")
    if [row for row in maps if row["partition"] == "val"] != [
        row for row in previous if row["partition"] == "val"
    ]:
        raise ValueError("The two runs must use the same validation panoramas")
    if sum(row["partition"] == "train" for row in maps) != sum(
        row["partition"] == "train" for row in previous
    ):
        raise ValueError("The two training cohorts must use the same number of panoramas")
    with workspace_lock(root):
        lock(root / "environments.json", maps)
        ambient_study.ROOT = root
        ambient_results.ROOT = root
        previous_data = REFERENCE / "ambient" / "dataset"
        stage_composites(root, ambient_study, maps, previous_data)
        check_matched_rosters(root / "dataset", previous_data)
        ambient_study.train()
        ambient_results.main()
        matched_transfer(root, ambient_study, REFERENCE / "ambient" / "runs",
                         ambient_results.crossed_interval, summary)


if __name__ == "__main__":
    main()
