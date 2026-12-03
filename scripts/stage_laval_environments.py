"""Stage stratified Laval HDR panoramas without unpacking the full archives."""

import argparse
from hashlib import sha256
from pathlib import Path
import subprocess
import tarfile

import cv2
import numpy as np

from reverse_cinematography.io import file_hash, product, read_json, workspace_lock, write_json


CATALOGS = {
    "indoor": ("IndoorHDRDatasetReexposedNoRedDotsNoInpaintingOct18.tar.gz", "train", 64),
    "outdoor": ("outdoorPanosExr.tgz", "test", 32),
}
MAP_SIZE = (256, 128)


def archive_selection(index, count):
    names = [name for name in index.read_text().splitlines() if name.lower().endswith(".exr")]
    if len(names) != len(set(names)) or count > len(names):
        raise ValueError(f"Invalid panorama member list: {index}")
    bands = np.array_split(names, count)
    seed = int.from_bytes(sha256(index.name.encode()).digest()[:8], "little")
    rng = np.random.default_rng(seed)
    return [str(rng.choice(band)) for band in bands]


def resample_latlong(image, map_size):
    height = image.shape[0]
    area = np.sin((np.arange(height, dtype=np.float32) + .5) * (np.pi / height))
    image *= area[:, None, None]
    coarse_area = cv2.resize(area[:, None], (1, map_size[1]), interpolation=cv2.INTER_AREA)
    return cv2.resize(image, map_size, interpolation=cv2.INTER_AREA) / coarse_area[..., None]


def stage_catalog(archive, source_names, staged, final, catalog, partition, *, map_size=MAP_SIZE, solid_angle=False):
    selected = {name: idx for idx, name in enumerate(source_names)}
    records = []
    process = subprocess.Popen(["pigz", "-dc", str(archive)], stdout=subprocess.PIPE)
    try:
        with tarfile.open(fileobj=process.stdout, mode="r|", bufsize=2**20) as data:
            for member in data:
                if member.name not in selected:
                    continue
                if not member.isfile():
                    raise ValueError(f"Expected a regular panorama: {member.name}")
                with data.extractfile(member) as stream:
                    encoded = stream.read()
                image = cv2.imdecode(np.frombuffer(encoded, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
                if (image is None or image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.float32
                        or image.shape[1] != 2 * image.shape[0] or not np.isfinite(image).all()):
                    raise ValueError(f"Invalid 2:1 RGB panorama: {member.name}")
                small = resample_latlong(image, map_size) if solid_angle else cv2.resize(
                    image, map_size, interpolation=cv2.INTER_AREA)
                if not np.any(small > 0):
                    raise ValueError(f"Panorama has no positive radiance: {member.name}")
                label = f"laval-{catalog}-{selected.pop(member.name):03d}"
                entry = staged / f"{label}.exr"
                if not cv2.imwrite(str(entry), small):
                    raise OSError(f"Could not encode {label}")
                records.append({
                    "id": label, "partition": partition, "path": str(final / entry.name),
                    "sha256": file_hash(entry), "catalog": f"Laval {catalog}",
                    "archive": archive.name, "member": member.name,
                    "source_sha256": sha256(encoded).hexdigest(), "source_wh": image.shape[1::-1],
                })
                del image, encoded
                if len(records) % 8 == 0:
                    print(f"Laval {catalog}: {len(records)}/{len(source_names)} panoramas", flush=True)
            while process.stdout.read(2**20):
                pass
        if process.wait() != 0:
            raise ValueError(f"Archive decompression failed: {archive.name}")
    finally:
        process.stdout.close()
        if process.poll() is None:
            process.terminate()
            process.wait()
    if selected:
        raise ValueError(f"Selected panorama members are missing from {archive.name}")
    return sorted(records, key=lambda row: row["id"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", type=Path)
    parser.add_argument("reference_environments", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    archives = args.archives.resolve()
    output = args.output.resolve()
    checksums = dict(reversed(line.split()) for line in (archives / "SHA256SUMS").read_text().splitlines())
    manifest = read_json(args.reference_environments)
    validation = [row for row in manifest if row["partition"] == "val"]
    if len(validation) != 16:
        raise ValueError("Expected the same 16 Poly Haven environments as the previous validation")
    members = {catalog: archives / f"{catalog}-members.txt" for catalog in CATALOGS}
    selections = {catalog: archive_selection(members[catalog], spec[2]) for catalog, spec in CATALOGS.items()}
    protocol = {
        "code": file_hash(__file__), "reference": file_hash(args.reference_environments),
        "catalogs": {catalog: {"archive_sha256": checksums[spec[0]], "selection": selections[catalog]}
                     for catalog, spec in CATALOGS.items()},
        "layout": "equirectangular", "width_height": MAP_SIZE,
    }
    cv2.setNumThreads(2)
    with workspace_lock(output.parent), product(output, protocol) as staged:
        if staged is None:
            return
        records = validation.copy()
        for catalog, (name, partition, _) in CATALOGS.items():
            records.extend(stage_catalog(archives / name, selections[catalog], staged, output, catalog, partition))
        for key in ("id", "sha256"):
            if len({row[key] for row in records}) != len(records):
                raise ValueError(f"Duplicate environment {key}")
        source_hashes = [row["source_sha256"] for row in records if "source_sha256" in row]
        if len(set(source_hashes)) != len(source_hashes):
            raise ValueError("Duplicate original Laval panorama bytes")
        write_json(staged / "environments.json", records)
        print(f"Staged {len(records)} environments including {len(validation)} for validation.", flush=True)


if __name__ == "__main__":
    main()
