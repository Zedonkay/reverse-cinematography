"""Screen the complete cropped Yale B release and score a held-out optical sweep."""

import argparse
from collections import Counter, defaultdict
from io import BytesIO
from itertools import combinations
from pathlib import Path
import re
from zipfile import ZipFile

import mediapipe as mp
import numpy as np
from PIL import Image, ImageDraw

from reverse_cinematography.io import file_hash, write_json
from reverse_cinematography.sphere import angular, xyz
from scripts.yale_glint_pilot import AZIMUTHS, FOCAL_OVER_WIDTH, IRISES, measure


NAME = re.compile(r"CroppedYale/(yaleB\d+)/\1_P00A([+-]\d+)E([+-]\d+)\.pgm")
DEV = frozenset(IRISES)
REJECTED_CAPTURE = {
    ("yaleB02", 25, 0), ("yaleB02", 20, -10), ("yaleB02", 95, 0),
    ("yaleB05", 35, 15), ("yaleB05", 35, 40), ("yaleB09", 50, -40), ("yaleB10", 50, -40),
}
# Review used only central-flash reference frames from the failed locator queue.
# Subject 13's limbus remains obscured in that reference.
MANUAL_ANCHORS = {
    "yaleB04": [[37.3, 47.8, 8.4], [130.5, 47.6, 8.4]],
    "yaleB06": [[36.1, 47.6, 9.0], [131.6, 48.2, 9.9]],
    "yaleB08": [[36.2, 41.1, 9.2], [130.7, 41.2, 9.5]],
    "yaleB15": [[35.5, 47.3, 9.4], [131.0, 49.5, 10.0]],
    "yaleB18": [[35.6, 37.9, 8.5], [131.7, 38.9, 8.4]],
    "yaleB23": [[36.2, 42.0, 9.2], [132.5, 41.0, 9.4]],
    "yaleB30": [[35.8, 51.2, 8.9], [131.0, 50.4, 9.7]],
    "yaleB33": [[35.2, 42.7, 8.3], [130.5, 42.4, 8.6]],
    "yaleB34": [[35.7, 44.7, 10.2], [131.4, 41.7, 10.2]],
}


def anchor(image, mesh):
    source = image.convert("RGB").resize((image.width * 3, image.height * 3), Image.Resampling.BILINEAR)
    faces = mesh.process(np.asarray(source)).multi_face_landmarks
    if not faces:
        return None
    points = np.array([[mark.x * image.width, mark.y * image.height] for mark in faces[0].landmark])
    eyes = []
    for start in (468, 473):
        center = points[start]
        radius = float(np.median(np.linalg.norm(points[start + 1:start + 5] - center, axis=1)))
        eyes.append([*center.tolist(), radius])
    eyes.sort()
    left, right = eyes
    if (15 <= left[0] <= 61 and 104 <= right[0] <= 154 and abs(left[1] - right[1]) <= 12
            and all(26 <= y <= 70 and 5 <= radius <= 12 for _, y, radius in eyes)):
        return eyes
    return None


def frames(archive):
    for name in sorted(archive.namelist()):
        match = NAME.fullmatch(name)
        if match:
            subject, az, el = match.groups()
            yield subject, int(az), int(el), name


def comparison_pairs(rows, eyes):
    grouped = defaultdict(list)
    for row in rows:
        if row["ray"] is not None and row["el"] == 0 and row["az"] in AZIMUTHS:
            grouped[row["subject"], row["eye"]].append(row)
    for (person, side), samples in grouped.items():
        radius = eyes[person][side][2]
        for first, second in combinations(samples, 2):
            yield {
                "subject": person, "eye": side, "reference_deg": abs(first["az"] - second["az"]),
                "cornea_deg": float(angular(first["ray"], second["ray"])),
                "normalized_pixel_separation": float(
                    np.linalg.norm(np.array(first["pixel"]) - second["pixel"]) / radius),
            }


def validation_gain(pairs):
    """Fit a nonnegative linear pixel-to-angle scale on development identities."""
    x = np.array([row["normalized_pixel_separation"] for row in pairs if row["subject"] in DEV])
    y = np.array([row["reference_deg"] for row in pairs if row["subject"] in DEV])
    if x @ x <= 0:
        raise ValueError("No nonzero development pixel displacement")
    return float((x @ y) / (x @ x))


def plot(summary, path):
    import matplotlib.pyplot as plt
    from reverse_cinematography.io import atomic_file

    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    table = summary["central_sweep"]["per_subject"]
    x = np.arange(2)
    for row in table.values():
        ax.plot(x, [row["linear"], row["cornea"]], color="#83a4b1", alpha=.5, linewidth=1.1,
                marker="o", markersize=3)
    ax.scatter(x, [summary["central_sweep"]["subject_medians"][key] for key in ("linear", "cornea")],
               label="Median across people", color="#254768", marker="D", s=65, zorder=3)
    ax.set_xticks(x, ["Linear image-plane baseline", "Traced corneal rays"])
    ax.set_ylabel("Median separation error per person (°)", fontsize=12)
    ax.set_title("Relative light direction on held-out Yale B people", fontsize=16)
    ax.tick_params(labelsize=11)
    ax.legend(fontsize=11)
    ax.grid(axis="y", alpha=.25)
    with atomic_file(path) as temp:
        fig.savefig(temp, format="png", dpi=180)
    plt.close(fig)


def run(path, output, rescue=False):
    output.mkdir(parents=True, exist_ok=True)
    people, observations = {}, []
    rescued = []
    with ZipFile(path) as archive:
        inventory = list(frames(archive))
        person_names = sorted({person for person, *_ in inventory})
        sheet = Image.new("RGB", (6 * 170, int(np.ceil(len(person_names) / 6)) * 94), "white")
        draw = ImageDraw.Draw(sheet)
        counts = Counter(person for person, *_ in inventory)
        with mp.solutions.face_mesh.FaceMesh(static_image_mode=True, refine_landmarks=True, max_num_faces=1,
                                            min_detection_confidence=.5) as mesh:
            for i, person in enumerate(person_names):
                with Image.open(BytesIO(archive.read(f"CroppedYale/{person}/{person}_P00A+000E+00.pgm"))) as image:
                    eyes = anchor(image, mesh)
                    tile = image.convert("RGB").crop((0, 17, 168, 89))
                if eyes is None and rescue and person in MANUAL_ANCHORS:
                    eyes = MANUAL_ANCHORS[person]
                    rescued.append(person)
                if eyes:
                    people[person] = eyes
                    marks = ImageDraw.Draw(tile)
                    for cx, cy, radius in eyes:
                        marks.ellipse((cx - radius, cy - 17 - radius, cx + radius, cy - 17 + radius), outline="#2af0c7")
                x, y = i % 6 * 170, i // 6 * 94
                draw.text((x + 4, y + 3), person + ("" if eyes else " · no fit"), fill="#222222")
                sheet.paste(tile, (x, y + 19))
        sheet.save(output / "anchor-review.png")
        for person, az, el, name in inventory:
            if person not in people or (az, el) == (0, 0) or (person, az, el) in REJECTED_CAPTURE:
                continue
            with Image.open(BytesIO(archive.read(name))) as image:
                field = np.asarray(image, dtype=np.float32) / 255
            height, width = field.shape
            focal = FOCAL_OVER_WIDTH * width
            inv = np.linalg.inv([[focal, 0, (width - 1) / 2], [0, focal, (height - 1) / 2], [0, 0, 1.]])
            eccentricity = float(angular(xyz(*np.radians([az, el])), [0, 0, 1]))
            for side, eye in enumerate(people[person]):
                point, ray = measure(field, eye, inv, focal)
                observations.append({"subject": person, "eye": side, "az": az, "el": el, "eccentricity_deg": eccentricity,
                                     "pixel": point.tolist() if point is not None else None,
                                     "ray": ray.tolist() if ray is not None else None})
    pairs = list(comparison_pairs(observations, people))
    gain = validation_gain(pairs)
    errors = defaultdict(lambda: defaultdict(list))
    for row in pairs:
        if row["subject"] in DEV:
            continue
        errors[row["subject"]]["cornea"].append(abs(row["cornea_deg"] - row["reference_deg"]))
        errors[row["subject"]]["linear"].append(abs(gain * row["normalized_pixel_separation"] - row["reference_deg"]))
    central = {person: {method: float(np.median(values)) for method, values in methods.items()}
               for person, methods in errors.items()}
    differences = np.array([row["cornea"] - row["linear"] for row in central.values()])
    rng = np.random.default_rng(8107)
    bootstrap = np.median(rng.choice(differences, (20_000, len(differences))), axis=1)
    sweep = [row for row in observations if row["subject"] not in DEV]
    coverage = {}
    for lower, upper in ((0, 30), (30, 60), (60, 90), (90, 181)):
        selected = [row for row in sweep if lower <= row["eccentricity_deg"] < upper]
        coverage[f"{lower}–{upper}"] = {"attempts": len(selected),
                                      "traced_candidates": sum(row["ray"] is not None for row in selected)}
    summary = {
        "sha256": file_hash(path), "subjects": len(counts), "frames": len(inventory),
        "images_by_subject": dict(counts), "qualified_anchors": len(people), "missing_anchors": sorted(set(counts) - people.keys()),
        "manually_rescued_anchors": rescued,
        "development_subjects": sorted(DEV), "linear_gain_deg": gain, "mediapipe": mp.__version__,
        "candidate_coverage_by_lamp_eccentricity": coverage,
        "central_sweep": {"n_subjects": len(central), "n_pairs": sum(len(v["cornea"]) for v in errors.values()),
                          "per_subject": central,
                          "median_paired_delta_deg": float(np.median(differences)),
                          "paired_bootstrap_95_percent_deg": np.quantile(bootstrap, [.025, .975]).tolist(),
                          "people_with_lower_corneal_error": int(np.count_nonzero(differences < 0)),
                          "subject_medians": {key: float(np.median([row[key] for row in central.values()]))
                                              for key in ("linear", "cornea")}},
    }
    write_json(output / "summary.json", summary)
    write_json(output / "eye-observations.json", observations)
    write_json(output / "anchors.json", people)
    plot(summary, output / "matched-optics.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--rescue", action="store_true", help="Include the inspected locator failures")
    args = parser.parse_args()
    run(args.archive, args.output, args.rescue)


if __name__ == "__main__":
    main()
