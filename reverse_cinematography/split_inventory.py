"""Audit the measured SPLiT release before importing calibrated portraits.

Run python -m reverse_cinematography.split_inventory DATASET_ROOT REPORT.json
with DATASET_ROOT containing face/, mask/, and gt_lighting_rect/.
"""

import argparse
import json
from pathlib import Path
import re

from PIL import Image

from .io import file_hash, read_rgb, write_json

FOLDERS = {
    "image": ("face", ".png"),
    "face_mask": ("mask", ".png"),
    "panorama": ("gt_lighting_rect", ".hdr"),
}
SCENE_TYPES = {"I": "indoor", "O": "outdoor"}
EXPECTED_COUNTS = {"indoor": 84, "outdoor": 66}
SAMPLE_ID = re.compile(r"[IO]-[0-9]+")


def inventory(root):
    """Match release files and check decoded inputs without altering the captures."""
    root = Path(root)
    by_id = {}
    for field, (folder, suffix) in FOLDERS.items():
        directory = root / folder
        if not directory.is_dir():
            raise ValueError(f"Missing SPLiT release folder: {directory}")
        for path in sorted(directory.iterdir()):
            if not path.is_file() or path.suffix.lower() != suffix or not SAMPLE_ID.fullmatch(path.stem):
                continue
            files = by_id.setdefault(path.stem, {})
            if field in files:
                raise ValueError(f"Multiple {field} files for {path.stem}: {files[field]} and {path}")
            files[field] = path

    counts = dict.fromkeys(EXPECTED_COUNTS, 0)
    samples = []
    issues = {}
    bytes_indexed = 0
    for sample_id, files in sorted(by_id.items()):
        bytes_indexed += sum(path.stat().st_size for path in files.values())
        missing = FOLDERS.keys() - files.keys()
        if missing:
            issues[sample_id] = "Missing " + ", ".join(sorted(missing))
            continue

        try:
            with Image.open(files["image"]) as face:
                size = list(face.size)
                face.load()
            mask = read_rgb(files["face_mask"])
            if mask.shape[:2] != (512, 512) or not (mask[..., 0] > 0.5).any():
                raise ValueError("Expected a nonempty 512 × 512 face mask")
            hdr = read_rgb(files["panorama"])
            if hdr.shape[:2] != (1024, 2048) or hdr.max() <= 0:
                raise ValueError("Expected a nonblack 2048 × 1024 HDR panorama")
            panorama_sha256 = file_hash(files["panorama"])
        except (OSError, SyntaxError, ValueError) as error:
            issues[sample_id] = str(error)
            continue

        scene_type = SCENE_TYPES[sample_id[0]]
        counts[scene_type] += 1
        samples.append({
            "id": sample_id,
            "scene_type": scene_type,
            **{field: path.relative_to(root).as_posix() for field, path in files.items()},
            "face_size": size,
            "panorama_sha256": panorama_sha256,
        })

    return {
        "readable_triplets": counts,
        "release_counts": EXPECTED_COUNTS,
        "complete_release": counts == EXPECTED_COUNTS and not issues,
        "bytes_indexed": bytes_indexed,
        "issues": issues,
        "samples": samples,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Inventory the released SPLiT face, mask and HDR files by sample ID."
    )
    parser.add_argument("dataset", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    try:
        report = inventory(args.dataset)
        write_json(args.report, report)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    summary = {key: report[key] for key in ("readable_triplets", "complete_release", "bytes_indexed")}
    summary["issue_count"] = len(report["issues"])
    print(json.dumps(summary, indent=2))
    return int(bool(report["issues"]) or not report["samples"])


if __name__ == "__main__":
    raise SystemExit(main())
