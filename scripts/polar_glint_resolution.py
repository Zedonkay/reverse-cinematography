"""Measure glint detector failures under controlled resolution loss in one POLAR take."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from reverse_cinematography.io import atomic_file, file_hash, read_json, write_json


FACTORS = (1, 2, 4, 8, 16)
MAX_ERROR_PX = 6


def detect(crop, search, factor):
    height, width, channels = crop.shape
    rows, cols = height // factor, width // factor
    cropped = crop[:rows * factor, :cols * factor]
    reduced = cropped.reshape(rows, factor, cols, factor, channels).mean(axis=(1, 3))
    white = reduced.min(axis=2)
    y, x = np.ogrid[:rows, :cols]
    x = (x + .5) * factor - .5
    y = (y + .5) * factor - .5
    x0, y0, x1, y1 = search
    inside = (x >= x0) & (x < x1) & (y >= y0) & (y < y1)
    y_peak, x_peak = np.unravel_index(np.where(inside, white, -1).argmax(), white.shape)
    peak = float(white[y_peak, x_peak])
    if not inside[y_peak, x_peak] or peak < 180:
        return None, peak
    distance = (x - x[0, x_peak]) ** 2 + (y - y[y_peak, 0]) ** 2
    weights = np.maximum(white - 150, 0) * (distance <= 4 ** 2) * inside
    return np.array([(weights * coordinate).sum() / weights.sum() for coordinate in (x, y)]), peak


def plot(summary, path):
    import matplotlib.pyplot as plt

    data = list(summary.values())
    counts = [row["within_tolerance"] for row in data]
    total = data[0]["eye_crops"]
    positions = range(len(data))
    fig, ax = plt.subplots(figsize=(8, 4.6), layout="constrained")
    fig.suptitle("Catchlight recovery falls as eye resolution drops", fontsize=18)
    ax.set_title("One POLAR take · seven light positions · two eyes", fontsize=11)
    ax.plot(positions, counts, "o-", color="#20766f", linewidth=2.2, markersize=8)
    for x, count in zip(positions, counts):
        ax.annotate(f"{count}/{total}", (x, count), xytext=(0, 9), textcoords="offset points",
                    ha="center", fontsize=11)
    ax.set_xticks(positions, [row["width_per_eye_crop_px"] for row in data])
    ax.set_ylim(-.8, total + 2)
    ax.set_xlabel("Eye crop width after downsampling (pixels)", fontsize=12)
    ax.set_ylabel("Glints recovered", fontsize=12)
    ax.tick_params(labelsize=11)
    ax.grid(axis="y", alpha=.25)
    with atomic_file(path) as temp:
        fig.savefig(temp, format="png", dpi=180)
    plt.close(fig)


def run(take, pilot, output):
    boxes = read_json(pilot / "summary.json")
    search = boxes["glint_search_box_in_crop_xyxy"]
    eyes = boxes["eye_boxes_upright_xyxy"]
    widths = {x1 - x0 for x0, _, x1, _ in eyes.values()}
    if len(widths) != 1:
        raise ValueError("Expected equal eye crop widths")
    width = widths.pop()
    if boxes["rotation_clockwise_degrees"] != 90:
        raise ValueError("Expected the published C11 upright rotation")
    references = defaultdict(list)
    with (pilot / "horizontal-sweep.csv").open(newline="") as file:
        for row in csv.DictReader(file):
            references[row["frame"]].append(row)
    if len(references) != 7 or any({row["eye"] for row in rows} != set(eyes) or len(rows) != len(eyes)
                                   for rows in references.values()):
        raise ValueError("Expected seven reference frames with both eyes")
    results = []
    hashes = {}
    for frame, rows in references.items():
        hashes[frame] = file_hash(take / frame)
        with Image.open(take / frame) as image:
            upright = image.transpose(Image.Transpose.ROTATE_270)
            for row in rows:
                crop = np.asarray(upright.crop(eyes[row["eye"]]).convert("RGB"))
                reference = np.array([float(row["crop_x_px"]), float(row["crop_y_px"])])
                for factor in FACTORS:
                    estimate, peak = detect(crop, search, factor)
                    error = float(np.linalg.norm(estimate - reference)) if estimate is not None else None
                    status = "below_threshold" if error is None else (
                        "within_tolerance" if error <= MAX_ERROR_PX else "wrong_location")
                    results.append({
                        "frame": frame, "eye": row["eye"], "azimuth_deg": int(row["azimuth_deg"]),
                        "downsample_factor": factor, "peak_rgb_min": peak, "error_native_px": error,
                        "estimate_crop_xy": estimate.tolist() if estimate is not None else None,
                        "native_reference_crop_xy": reference.tolist(), "status": status,
                    })
    if any(row["status"] != "within_tolerance" for row in results if row["downsample_factor"] == 1):
        raise ValueError("Native-resolution detector did not reproduce the pilot glint locations")
    summary = {}
    for factor in FACTORS:
        rows = [row for row in results if row["downsample_factor"] == factor]
        errors = [row["error_native_px"] for row in rows if row["status"] == "within_tolerance"]
        summary[str(factor)] = {
            "width_per_eye_crop_px": width // factor,
            "eye_crops": len(rows),
            "within_tolerance": len(errors),
            "wrong_location": sum(row["status"] == "wrong_location" for row in rows),
            "below_threshold": sum(row["status"] == "below_threshold" for row in rows),
            "median_inlier_error_native_px": float(np.median(errors)) if errors else None,
        }
    write_json(output / "summary.json", {
        "subject": boxes["subject"], "camera": boxes["camera"],
        "expression_archive": boxes["expression_archive"], "tolerance_native_px": MAX_ERROR_PX,
        "summary": summary, "frame_sha256": hashes, "entrypoint_sha256": file_hash(__file__),
        "reference_sha256": file_hash(pilot / "horizontal-sweep.csv"),
        "geometry_sha256": file_hash(pilot / "summary.json"),
    })
    write_json(output / "detections.json", results)
    plot(summary, output / "resolution.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("take", type=Path, help="Directory of native POLAR C11 preview JPEGs")
    parser.add_argument("pilot", type=Path, help="Pilot directory with native centroids and eye crop boxes")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.take, args.pilot, args.output)


if __name__ == "__main__":
    main()
