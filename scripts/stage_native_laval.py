"""Render ambient benchmark portraits at the original POLAR raster size."""

import argparse
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch

from reverse_cinematography.io import file_hash, product, read_json, srgb_to_linear
from reverse_cinematography.io import workspace_lock, write_json


REFERENCE = Path("work/semester-project/full-scale").resolve()
EYE_INPUTS = ("cornea", "raw-eye", "shuffled-rays")
NATIVE_HW = (1024, 750)


def stage(study, output):
    sys.path.insert(0, str(REFERENCE))
    import ambient_study as ambient

    from_laval = study / "dataset"
    from_poly = REFERENCE / "ambient" / "dataset"
    rows = read_json(from_laval / "labels.json")
    roster = read_json(from_laval / "split.json")
    poly_indices = read_json(from_poly / "split.json")["train"]
    poly_rows = read_json(from_poly / "labels.json")
    indices = {"laval": roster["train"], "poly-haven": list(range(len(rows), len(rows) + len(poly_indices))),
               "val": roster["val"], "test": roster["test"]}
    rows += [poly_rows[index] for index in poly_indices]
    base = read_json(ambient.STUDY / "paper-reproduction" / "assets.json")["polar"]["subjects"]
    maps = read_json(study / "maps" / "environments.json") + [
        row for row in read_json(REFERENCE / "ambient" / "environments.json") if row["partition"] == "train"
    ]
    lamp_table, filenames, directions, _ = ambient.lamp_directions()
    inputs = {
        "code": file_hash(__file__), "ambient_mixing": file_hash(ambient.__file__),
        "lamp_table": file_hash(lamp_table), "maps": {row["id"]: row["sha256"] for row in maps},
        "source_labels": [file_hash(path / "labels.json") for path in (from_laval, from_poly)],
        "source_splits": [file_hash(path / "split.json") for path in (from_laval, from_poly)],
        "eye_inputs": {str(path): {key: file_hash(path / f"{key}.npy") for key in EYE_INPUTS}
                       for path in (from_laval, from_poly)},
        "takes": {person: record["checksums"] for person, record in base.items()},
        "raster_hw": NATIVE_HW,
    }
    if len(inputs["maps"]) != len(maps):
        raise ValueError("Repeated panorama ID across source catalogs")
    with product(output, inputs) as temp:
        if temp is None:
            return
        ambient.integrate_environments(maps, directions)
        environments = {entry["id"]: entry["maps"] for entry in maps}
        groups = defaultdict(lambda: defaultdict(list))
        for index, row in enumerate(rows):
            groups[row["person"]][row["environment"]].append(index)
        lamps = {name: index for index, name in enumerate(filenames)}
        full = np.lib.format.open_memmap(temp / "full.npy", "w+", dtype=np.uint8,
                                        shape=(len(rows), *NATIVE_HW, 3))
        for name in EYE_INPUTS:
            laval = np.load(from_laval / f"{name}.npy", mmap_mode="r")
            poly = np.load(from_poly / f"{name}.npy", mmap_mode="r")
            eye = np.lib.format.open_memmap(temp / f"{name}.npy", "w+", dtype=np.uint8,
                                           shape=(len(rows), *laval.shape[1:]))
            eye[:len(laval)] = laval
            for offset in range(0, len(poly_indices), 256):
                part = poly_indices[offset:offset + 256]
                start = len(laval) + offset
                eye[start:start + len(part)] = poly[part]
            eye.flush()

        torch.set_float32_matmul_precision("highest")
        torch.set_num_threads(2)
        lookup = srgb_to_linear(np.arange(256, dtype=np.float32) / 255)
        size = NATIVE_HW[0] * NATIVE_HW[1]
        basis = torch.empty((3, len(filenames), size), device="cuda", dtype=torch.float32)
        finished = 0
        for person, scene_groups in sorted(groups.items()):
            take = Path(base[person]["path"])
            for index, filename in enumerate(filenames):
                with Image.open(take / filename) as image:
                    upright = image.convert("RGB").transpose(Image.Transpose.ROTATE_270)
                    rgb = np.asarray(upright)
                if rgb.shape != (*NATIVE_HW, 3):
                    raise ValueError(f"No native-raster resampling is permitted: {take / filename}")
                values = lookup[rgb.reshape(-1, 3)].T.copy()
                basis[:, index].copy_(torch.from_numpy(values))
            for environment, selection in scene_groups.items():
                if len(selection) != ambient.REPLICATIONS:
                    raise ValueError(f"Unexpected number of draws for {person}/{environment}")
                weights = environments[environment].copy()
                selected_lamps = np.array([lamps[rows[index]["lamp"]] for index in selection])
                ratios = np.array([rows[index]["key_ratio"] for index in selection], dtype=np.float32)
                weights[np.arange(len(selection)), selected_lamps] += ratios[:, None]
                weights /= weights.sum(axis=1).max(axis=-1)[:, None, None]
                rgb = torch.from_numpy(weights.transpose(2, 0, 1).copy()).to("cuda") @ basis
                pixels = rgb.permute(1, 2, 0).reshape(len(selection), *NATIVE_HW, 3)
                clipped = torch.clamp(pixels, 0, 1)
                # Match the ambient renderer's per-pixel sRGB display encoding.
                display = torch.where(clipped <= .0031308, 12.92 * clipped, 1.055 * clipped.pow(1 / 2.4) - .055)
                full[selection] = (display * 255).round().to(torch.uint8).cpu().numpy()
                finished += len(selection)
            print(f"{person}: {finished}/{len(rows)} native-size composites", flush=True)
        if finished != len(rows):
            raise ValueError("An image is missing from the native cohort")
        full.flush()
        write_json(temp / "labels.json", rows)
        write_json(temp / "split.json", indices)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    with workspace_lock(output.parent):
        stage(args.study.resolve(), output)


if __name__ == "__main__":
    main()
