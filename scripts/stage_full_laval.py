"""Integrate the complete Laval Indoor and Outdoor HDR archives at original resolution."""

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import subprocess
import tarfile

import cv2
import numpy as np

from reverse_cinematography.io import file_hash, product, read_json, workspace_lock, write_json
from reverse_cinematography.sphere import xyz
from scripts.lighting_ambiguity_outdoor import SIZE_WH, integrate, lamp_bins
from scripts.polar_calibration_audit import lamp_table


ARCHIVES = {
    "indoor": "IndoorHDRDatasetReexposedNoRedDotsNoInpaintingOct18.tar.gz",
    "outdoor": "outdoorPanosExr.tgz",
}


def scan(archives, catalog, prior, count, bins, area, workers):
    index = archives/f"{catalog}-members.txt"
    expected = {line for line in index.read_text().splitlines() if line.lower().endswith(".exr")}
    total = len(expected)
    records = []
    inflight = deque()
    with subprocess.Popen(["pigz", "-p", "4", "-dc", str(archives/ARCHIVES[catalog])],
                          stdout=subprocess.PIPE) as process:
        try:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                with tarfile.open(fileobj=process.stdout, mode="r|", bufsize=2**20) as tar:
                    for item in tar:
                        if item.name not in expected:
                            continue
                        expected.remove(item.name)
                        with tar.extractfile(item) as contents:
                            data = contents.read()
                        old = prior.get(item.name)
                        inflight.append(pool.submit(integrate, item.name, data, old, bins, area, count))
                        if len(inflight) >= workers:
                            records.append(inflight.popleft().result())
                            if len(records) % 32 == 0:
                                print(f"{catalog}: integrated {len(records)}/{total} native panoramas", flush=True)
                    while inflight:
                        records.append(inflight.popleft().result())
                while process.stdout.read(2**20):
                    pass
            if process.wait() or expected or len(records) != total:
                raise ValueError(f"Incomplete archive {catalog}")
        finally:
            process.stdout.close()
            if process.poll() is None:
                process.terminate()
    return records


def stage(root, archives, reference, outdoor_catalog, workers):
    lamps = lamp_table()
    directions = xyz(*np.deg2rad(np.asarray([lamp[1:] for lamp in lamps]).T))
    sums = dict(reversed(line.split()) for line in (archives/"SHA256SUMS").read_text().splitlines())
    previous = {row["member"]:row for row in read_json(reference) if "member" in row}
    spec = {"code":file_hash(__file__), "integrator":file_hash(Path(integrate.__code__.co_filename)),
            "source_archive_hashes":{part:sums[name] for part,name in ARCHIVES.items()},
            "lamp_names":[row[0] for row in lamps], "lamp_degrees":[row[1:] for row in lamps],
            "previous_member_index":file_hash(reference), "original_panorama_wh":SIZE_WH,
            "sources":{name:file_hash(archives/f"{name}-members.txt") for name in ARCHIVES}}
    with workspace_lock(root.parent), product(root, spec) as out:
        if out is None:
            return
        bins, area = lamp_bins(directions)
        combined = []
        for catalog in ARCHIVES:
            content = (read_json(outdoor_catalog) if catalog == "outdoor" and outdoor_catalog.is_file()
                       else scan(archives, catalog, previous, len(lamps), bins, area, workers))
            expected = {row for row in (archives/f"{catalog}-members.txt").read_text().splitlines()
                        if row.lower().endswith(".exr")}
            if len(content) != len(expected) or {row["member"] for row in content} != expected:
                raise ValueError(f"{catalog} catalog and archive inventory disagree")
            combined.extend({**row, "catalog":catalog,
                             "capture_key":Path(row["member"]).stem.split()[0].split("-")[0]}
                            for row in content)
            print(f"{catalog}: verified complete catalog of {len(content)}", flush=True)
        by_digest = {}
        for row in combined:
            previous = by_digest.setdefault(row["source_sha256"], row["capture_key"])
            if previous != row["capture_key"]:
                raise ValueError(f"Duplicate panorama across capture groups: {row['member']}")
            row["id"] = sha256(row["member"].encode()).hexdigest()[:20]
        weights = np.asarray([row.pop("weights") for row in combined], dtype=np.float32)
        np.testing.assert_equal(weights.shape, (len(combined), len(lamps), 3))
        if not np.isfinite(weights).all() or np.any(weights < 0):
            raise ValueError("Invalid projected full-archive radiance")
        np.save(out/"weights.npy", weights)
        write_json(out/"panoramas.json", combined)
        print(f"Integrated {len(combined)} native HDRIs", flush=True)


def main():
    base = Path("/data/ishayu/datasets")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    cv2.setNumThreads(2)
    stage(args.output.resolve(), base/"laval-hdr", base/"reverse-cinematography-laval-study/maps/environments.json",
          base/"reverse-cinematography-lighting-ambiguity/outdoor-native/panoramas/scenes.json", args.workers)


if __name__ == "__main__":
    main()
