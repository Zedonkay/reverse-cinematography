"""Test relative corneal ray angles on the public cropped Yale B captures."""

import argparse
from io import BytesIO
from itertools import combinations
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageDraw

from reverse_cinematography.glints import pixel_ray, strongest_glint
from reverse_cinematography.io import atomic_file, file_hash, write_json
from reverse_cinematography.optics import LIMBUS
from reverse_cinematography.sphere import angular, unit


# Approximate iris centers and radii, read from each frontal flash frame.
# The reference frame is excluded from the directional comparisons.
IRISES = {
    "yaleB01": [(36.3, 45.5, 7.7), (130.4, 46.0, 7.8)],
    "yaleB02": [(35.8, 44.1, 8.7), (130.7, 45.8, 8.9)],
    "yaleB05": [(36.1, 47.0, 8.6), (130.0, 47.3, 8.6)],
    "yaleB07": [(35.8, 48.2, 6.7), (131.2, 49.4, 7.0)],
}
AZIMUTHS = (-50, -25, -10, 10, 25, 50)
FOCAL_OVER_WIDTH = 1.5
# Spatial review used the displayed eye patches, with no angular-error threshold.
REJECTED = {
    ("yaleB01", 25, 0): "blink at capture",
    ("yaleB01", 25, 1): "blink at capture",
    ("yaleB02", 25, 0): "author flags corrupt frame",
    ("yaleB02", 25, 1): "author flags corrupt frame",
    ("yaleB07", 50, 0): "detected bright edge misses the visible catchlight",
}


def measure(field, iris, inv, focal):
    x, y, radius = iris
    left, top = int(x) - 10, int(y) - 10
    crop = field[top:top + 21, left:left + 21]
    rows, cols = np.ogrid[top:top + 21, left:left + 21]
    aperture = (cols - x)**2 + (rows - y)**2 <= radius**2
    hit = strongest_glint(np.repeat(crop[..., None], 3, axis=-1), aperture)
    if hit is None:
        return None, None
    location = hit[0] + [left, top]
    center = LIMBUS * focal / radius * (inv @ [x, y, 1.])
    ray = pixel_ray(location, inv, center, -unit(center))
    return location, ray


def plot_pairs(pairs, output):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.8, 5.3), layout="constrained")
    ax.plot([0, 105], [0, 105], color="#87939e", linewidth=1.4, linestyle="--")
    for subject, color in zip(IRISES, ("#235b8c", "#b9682d", "#298273", "#8356a1"), strict=True):
        points = [pair for pair in pairs if pair["subject"] == subject]
        ax.scatter([pair["lamp_separation_deg"] for pair in points],
                   [pair["ray_separation_deg"] for pair in points], alpha=.74, s=38,
                   label=subject, color=color, edgecolors="none")
    ax.set(xlim=(0, 106), ylim=(0, 106), xlabel="Published lamp separation (°)",
           ylabel="Separation between traced rays (°)")
    ax.set_title("Do the traced rays recover the change in light direction?", fontsize=15)
    ax.tick_params(labelsize=11)
    ax.xaxis.label.set_size(12)
    ax.yaxis.label.set_size(12)
    ax.legend(title="Yale B subject", fontsize=10, loc="upper left")
    ax.grid(alpha=.23)
    with atomic_file(output) as temporary:
        fig.savefig(temporary, format="png", dpi=180)
    plt.close(fig)


def run(archive_path, output):
    records = []
    reviewed_pairs = []
    sheet = Image.new("RGB", (160 * len(AZIMUTHS), 82 * len(IRISES) + 28), "#ffffff")
    draw = ImageDraw.Draw(sheet)
    with ZipFile(archive_path) as archive:
        for index, (subject, irises) in enumerate(IRISES.items()):
            for column, azimuth in enumerate(AZIMUTHS):
                name = f"croppedyale/{subject}/{subject}_P00A{azimuth:+04}E+00.pgm"
                with Image.open(BytesIO(archive.read(name))) as source:
                    field = np.asarray(source, dtype=np.float32) / 255
                h, w = field.shape
                focal = FOCAL_OVER_WIDTH * w
                inv = np.linalg.inv([[focal, 0, (w - 1) / 2], [0, focal, (h - 1) / 2], [0, 0, 1.]])
                x, y = column * 160, index * 82 + 26
                draw.text((x + 4, y - 17), f"{subject}  {azimuth:+}°", fill="#222222")
                for side, (cx, cy, radius) in enumerate(irises):
                    pixel, ray = measure(field, (cx, cy, radius), inv, focal)
                    records.append({"subject": subject, "eye": side, "lamp_azimuth_deg": azimuth,
                                    "pixel": pixel.tolist() if pixel is not None else None,
                                    "ray": ray.tolist() if ray is not None else None,
                                    "review_failure": REJECTED.get((subject, azimuth, side))})
                    ox, oy = int(cx) - 10, int(cy) - 10
                    tile = Image.fromarray(np.rint(255 * field[oy:oy + 21, ox:ox + 21]).astype(np.uint8))
                    tile = tile.resize((63, 63), Image.Resampling.NEAREST).convert("RGB")
                    xx = x + 10 + side * 69
                    sheet.paste(tile, (xx, y))
                    if pixel is not None:
                        gx, gy = (pixel - [ox, oy]) * 3 + [xx + 1, y + 1]
                        color = "#ff9659" if (subject, azimuth, side) in REJECTED else "#57f0c0"
                        draw.ellipse((gx - 4, gy - 4, gx + 4, gy + 4), outline=color, width=1)
    automatic_errors = []
    for subject in IRISES:
        for eye in (0, 1):
            rows = [row for row in records if row["subject"] == subject and row["eye"] == eye and row["ray"] is not None]
            for a, b in combinations(rows, 2):
                predicted = float(angular(a["ray"], b["ray"]))
                expected = abs(a["lamp_azimuth_deg"] - b["lamp_azimuth_deg"])
                error = abs(predicted - expected)
                automatic_errors.append(error)
                if a["review_failure"] is None and b["review_failure"] is None:
                    reviewed_pairs.append({"subject": subject, "eye": eye, "lamp_separation_deg": expected,
                                           "ray_separation_deg": predicted, "absolute_error_deg": error})
    output.mkdir(parents=True, exist_ok=True)
    sheet.save(output / "detector-review.png")
    errors = [pair["absolute_error_deg"] for pair in reviewed_pairs]
    write_json(output / "direction-pilot.json", {
        "archive_sha256": file_hash(archive_path), "iris_annotations": IRISES, "focal_over_width": FOCAL_OVER_WIDTH,
        "traced_candidates": sum(row["ray"] is not None for row in records), "eye_frames": len(records),
        "review_pass_count": sum(row["ray"] is not None and row["review_failure"] is None for row in records),
        "automatic_median_absolute_separation_error_deg": float(np.median(automatic_errors)) if automatic_errors else None,
        "angle_comparisons": len(errors), "median_absolute_separation_error_deg": float(np.median(errors)) if errors else None,
        "rows": records, "reviewed_pairs": reviewed_pairs,
    })
    plot_pairs(reviewed_pairs, output / "relative-angles.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.archive, args.output)


if __name__ == "__main__":
    main()
