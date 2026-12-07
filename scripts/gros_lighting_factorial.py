"""Stage the complete measured-light archive for pose and occlusion evaluation."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from reverse_cinematography.io import file_hash, product, read_json, write_json
from scripts.gros_lighting_captures import archive_location


ROW = re.compile(r"part_\d_of_4/(\d+)/(vanilla|glasses|hat)/pos_([0-4])/angle_([1-7])/IMG_\d+\.JPG", re.I)


def archive_file(root, archive):
    return root / "archives" / f"{archive['dataset']}.zip"


def fetch(root, metadata):
    file = archive_file(root, metadata)
    file.parent.mkdir(parents=True, exist_ok=True)
    if not file.is_file():
        pending = file.with_suffix(".part")
        if not pending.is_file() or pending.stat().st_size < metadata["size"]:
            location = archive_location(metadata)["location"]
            result = subprocess.run(["curl", "--fail", "--silent", "--show-error", "--location",
                                     "--retry", "3", "--connect-timeout", "20", "--max-time", "3600",
                                     "--continue-at", "-", "--output", str(pending), location],
                                    check=False, capture_output=True, text=True)
            if result.returncode:
                raise RuntimeError(f"Archive {metadata['dataset']} download exited with code {result.returncode}")
        if pending.stat().st_size != metadata["size"] or file_hash(pending) != metadata["sha256"]:
            raise ValueError(f"Archive {metadata['dataset']} failed size or checksum verification")
        pending.replace(file)
    print(f"Verified archive {metadata['dataset']}: {file.stat().st_size:,} bytes", flush=True)


def download(index, root):
    archives = read_json(index)["archives"]
    with ThreadPoolExecutor(max_workers=2) as pool:
        for _ in pool.map(lambda archive: fetch(root, archive), archives):
            pass


def roster(catalog):
    rows = []
    for asset in catalog["entries"]:
        matched = ROW.fullmatch(asset["name"])
        if matched is None:
            continue
        person, condition, pose, lamp = matched.groups()
        rows.append({**asset, "person": person, "condition": condition.lower(), "pose": int(pose), "lamp": int(lamp)})
    counts = Counter((r["person"], r["condition"], r["pose"], r["lamp"]) for r in rows)
    if len(rows) != 5775 or len({r["person"] for r in rows}) != 11 or set(counts.values()) != {5}:
        raise ValueError("Unexpected participant, pose, or lamp coverage in the published archive")
    return rows


def extract(index, root, dataset):
    import cv2
    import mediapipe as mp
    import numpy as np
    import torch
    from scripts import gros_lighting_transfer as transfer

    pilot = Path("work/real-data-pilot").resolve()
    sys.path.insert(0, str(pilot))
    from split_limbus_models import ELLSEG_PATH, load_ellseg

    catalog = read_json(index)
    records = [r for r in roster(catalog) if r["dataset"] == dataset]
    metadata, = [a for a in catalog["archives"] if a["dataset"] == dataset]
    archive = archive_file(root, metadata)
    if archive.stat().st_size != metadata["size"]:
        raise ValueError("Expected a fully verified local archive")
    spec = {"archive": metadata["sha256"], "index": file_hash(index), "ellseg": file_hash(ELLSEG_PATH),
            "extractor": file_hash(Path(transfer.__file__)), "factorial": file_hash(Path(__file__))}
    cv2.setNumThreads(2)
    torch.set_num_threads(4)
    azimuths = transfer.rig_azimuths()
    with product(root / "features" / dataset, spec) as destination:
        if destination is None:
            return
        rows, inputs = [], []
        with ZipFile(archive) as collection, TemporaryDirectory(dir=destination) as temporary:
            source = Path(temporary) / "portrait.jpg"
            with mp.solutions.face_mesh.FaceMesh(static_image_mode=True, refine_landmarks=True,
                                                 max_num_faces=1) as mesh, torch.inference_mode():
                segment = load_ellseg()
                for i, record in enumerate(records, 1):
                    source.write_bytes(collection.read(record["name"]))
                    try:
                        details, values = transfer.photo_inputs({**record, "path": source}, mesh, segment, azimuths)
                        if values and any(not np.isfinite(value).all() for value in values.values()):
                            raise ValueError("Non-finite image features")
                    except ValueError as error:
                        details, values = {"face": False, "eyes": [], "frame_rejection": str(error)}, {}
                    rows.append({**record, **details})
                    if details["face"]:
                        inputs.append(values)
                    if i % 50 == 0:
                        print(f"{dataset}: {i:,}/{len(records):,} original photos screened", flush=True)
        write_json(destination / "rows.json", rows)
        np.savez(destination / "inputs.npz", **{name: np.stack([r[name] for r in inputs]).astype(np.float32)
                                                for name in ("portrait", "raw", "rays", "optical")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("index", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("--extract", metavar="ARCHIVE_ID")
    args = parser.parse_args()
    if args.extract:
        extract(args.index, args.root, args.extract)
    else:
        download(args.index, args.root)


if __name__ == "__main__":
    main()
