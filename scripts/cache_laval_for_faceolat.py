"""Preserve every indexed Laval environment on the published FaceOLAT HDR grid."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from reverse_cinematography.io import file_hash, product, read_json, workspace_lock, write_json
from reverse_cinematography.sphere import RGB, xyz
from scripts.stage_laval_environments import CATALOGS, stage_catalog


def cache_catalog(archives, output, catalog, index_map):
    name = CATALOGS[catalog][0]
    archive = archives / name
    index = archives / f"{catalog}-members.txt"
    checksums = dict(reversed(line.split()) for line in (archives / "SHA256SUMS").read_text().splitlines())
    members = [line for line in index.read_text().splitlines() if line.lower().endswith(".exr")]
    if not members or len(members) != len(set(members)):
        raise ValueError(f"Missing or repeated entries in {index}")
    rig = cv2.imread(str(index_map), cv2.IMREAD_UNCHANGED)
    if rig is None or rig.shape != (512, 1024) or rig.min() != 0 or rig.max() != 330:
        raise ValueError("Expected the FaceOLAT release's 512 × 1024 map for 331 lamps")
    grid = rig.shape[::-1]
    spec = {
        "code": file_hash(__file__), "extractor": file_hash(stage_catalog.__code__.co_filename),
        "catalog": catalog, "archive": name, "expected_archive_sha256": checksums[name],
        "member_list_sha256": file_hash(index), "faceolat_voronoi_sha256": file_hash(index_map),
        "width_height": grid, "light": "linear RGB, solid-angle-weighted equirectangular resampling",
        "environment_count": len(members),
    }
    target = output / catalog
    with workspace_lock(output), product(target, spec) as stage:
        if stage is None:
            return
        rows = stage_catalog(archive, members, stage, target, catalog, None, map_size=grid, solid_angle=True)
        write_json(stage / "environments.json", rows)
    print(f"Cached all {len(members)} {catalog} environments at {target}", flush=True)


def cache_projected_first_order(previous, output):
    """Recover LightMatch's normalized ambient vectors from the earlier POLAR integration."""
    row_table = previous / "panoramas.json"
    weights_path = previous / "weights.npy"
    provenance = read_json(previous / "provenance.json")
    directions = xyz(*np.deg2rad(np.asarray(provenance["inputs"]["lamp_degrees"]).T))
    rows = read_json(row_table)
    weights = np.load(weights_path)
    if weights.shape != (len(rows), len(directions), 3) or not np.isfinite(weights).all() or (weights < 0).any():
        raise ValueError("Invalid prior Laval projection")
    spec = {"code": file_hash(__file__), "source_signature": provenance["signature"],
            "source_rows_sha256": file_hash(row_table), "source_weights_sha256": file_hash(weights_path),
            "light": "normalized first-order luminance SH from POLAR-quantized HDR radiance"}
    luminance = weights @ RGB
    flux = luminance.sum(axis=1)
    if np.any(flux <= 0):
        raise ValueError("Every panorama needs positive luminance")
    vectors = np.sqrt(3.) * (luminance @ directions) / flux[:, None]
    with workspace_lock(output.parent), product(output, spec) as stage:
        if stage is not None:
            np.save(stage / "vectors.npy", vectors.astype(np.float32))
            write_json(stage / "environments.json", rows)
    print(f"Cached first-order vectors for {len(rows)} Laval environments at {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("catalog", choices=(*CATALOGS, "projected-first-order"))
    parser.add_argument("--index-map", type=Path,
                        default=Path("work/faceolat/official-tools/relighting/voronoi_indices.exr"))
    args = parser.parse_args()
    cv2.setNumThreads(2)
    if args.catalog == "projected-first-order":
        cache_projected_first_order(args.archives.resolve(), args.output.resolve())
    else:
        cache_catalog(args.archives.resolve(), args.output.resolve(), args.catalog, args.index_map)


if __name__ == "__main__":
    main()
