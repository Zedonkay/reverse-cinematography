"""Create fixed-crop scratch manifests for the public C11/01 POLAR pilot."""

import argparse
from hashlib import sha256
from pathlib import Path

import mediapipe as mp
import numpy as np
from PIL import Image, ImageDraw

from reverse_cinematography.io import file_hash, write_json
from reverse_cinematography.sphere import xyz
from scripts.polar_preview import PARTIAL


EYE_BOUNDARIES = (
    (33, 7, 163, 144, 145, 153, 154, 155, 133, 246, 161, 160, 159, 158, 157, 173),
    (263, 249, 390, 373, 374, 380, 381, 382, 362, 466, 388, 387, 386, 385, 384, 398),
)
COORDINATES = "POLAR published rig azimuth/elevation"
# Frame 000001 is already upright in two archives while the OLAT frames
# remain rotated. The next unindexed all-light frame matches them.
ALL_LIGHT_FRAME = "000022.jpg"


def padded_box(points, size, padding):
    minimum, maximum = points.min(axis=0), points.max(axis=0)
    span = maximum - minimum
    margin = span * padding
    lo = np.maximum(0, np.floor(minimum - margin)).astype(int)
    hi = np.minimum(size, np.ceil(maximum + margin)).astype(int)
    return [*lo.tolist(), *hi.tolist()]


def generate(root, complete, light_index, output):
    output.mkdir(parents=True, exist_ok=True)
    inputs = {
        frame: {"light": number, "direction": xyz(np.radians(float(az)), np.radians(float(el))).tolist()}
        for frame, number, el, az in (line.split() for line in light_index.read_text().splitlines())
    }
    if len(inputs) != 149 or ALL_LIGHT_FRAME in inputs:
        raise ValueError("Expected the 149 indexed preview frames")
    identities = sorted(("027", *PARTIAL), key=lambda name: sha256(f"polar-c11-study/{name}".encode()).digest())
    splits = {"train": identities[:6], "val": identities[6:8], "test": identities[8:]}
    tiles = []
    with mp.solutions.face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1,
                                        min_detection_confidence=.5) as mesh:
        for subject in sorted(identities):
            folder = complete if subject == "027" else root / subject / "01" / "C11"
            all_light = folder / ALL_LIGHT_FRAME
            rotation = -1
            with Image.open(all_light) as image:
                upright = Image.fromarray(np.rot90(np.asarray(image.convert("RGB")), rotation))
            source = upright.copy()
            source.thumbnail((1000, 1000), Image.Resampling.LANCZOS)
            found = mesh.process(np.asarray(source)).multi_face_landmarks
            if not found:
                raise ValueError(f"Unable to locate fixed eye crops for {subject}")
            points = np.array([[mark.x * upright.width, mark.y * upright.height]
                               for mark in found[0].landmark])
            eyes = sorted((padded_box(points[list(indices)], upright.size, [.35, .85])
                           for indices in EYE_BOUNDARIES), key=lambda bounds: bounds[0])
            if eyes[0][2] >= eyes[1][0]:
                raise ValueError(f"Eye crops overlap for {subject}")
            face = padded_box(points, upright.size, [.16, .18])
            frames = [{"image": str((folder / frame).resolve()), **metadata} for frame, metadata in inputs.items()]
            write_json(output / f"{subject}.json", {
                "take": subject, "identity": subject, "camera": "C11", "rotation_ccw": rotation,
                "coordinates": COORDINATES, "face": face, "eyes": eyes, "frames": frames,
                "all_light_frame": ALL_LIGHT_FRAME, "all_light_sha256": file_hash(all_light),
                "light_index_sha256": file_hash(light_index),
                "crop_method": f"MediaPipe {mp.__version__} fixed from the unindexed all-light JPEG",
            })
            draw = ImageDraw.Draw(upright)
            for bounds in eyes:
                draw.rectangle(bounds, outline="#66ff88", width=max(2, upright.width // 300))
            tile = upright.crop(face)
            tile.thumbnail((200, 200), Image.Resampling.LANCZOS)
            tiles.append((subject, tile))
    sheet = Image.new("RGB", (4 * 210, 3 * 225), "#eeeeee")
    draw = ImageDraw.Draw(sheet)
    for index, (subject, tile) in enumerate(tiles):
        x, y = (index % 4) * 210, (index // 4) * 225
        draw.text((x + 4, y + 4), subject, fill="black")
        sheet.paste(tile, (x + 4, y + 18))
    sheet.save(output / "crop-review.png")
    study = {"identities": splits, "takes": sorted(identities), "coordinates": COORDINATES}
    write_json(output / "study.json", study)
    lights = sorted((row["light"] for row in inputs.values()),
                    key=lambda name: sha256(f"polar-lamp-interpolation/{name}".encode()).digest())
    write_json(output / "study-held-out-lights.json", {
        **study, "lights": {"train": lights[:105], "val": lights[105:127], "test": lights[127:]},
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("preview", type=Path, help="Staged partial subjects")
    parser.add_argument("complete", type=Path, help="Staged complete subject C11/01 take")
    parser.add_argument("light_index", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    generate(args.preview, args.complete, args.light_index, args.output)


if __name__ == "__main__":
    main()
