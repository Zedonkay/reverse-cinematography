"""Decode complete USC demo lighting grids at fixed human-eye crops."""

import argparse
from pathlib import Path
import struct

import mediapipe as mp
import numpy as np
from PIL import Image, ImageDraw
from scipy.fft import idctn

from reverse_cinematography.io import file_hash, write_json


# George Randall is the human participant in the cultural-artifact study.
ARTIFACTS = {"headress"}
ZIGZAG = np.array([
    0, 1, 5, 6, 14, 15, 27, 28, 2, 4, 7, 13, 16, 26, 29, 42, 3, 8, 12, 17, 25, 30, 41, 43,
    9, 11, 18, 24, 31, 40, 44, 53, 10, 19, 23, 32, 39, 45, 52, 54, 20, 22, 33, 38, 46, 51, 55, 60,
    21, 34, 37, 47, 50, 56, 59, 61, 35, 36, 48, 49, 57, 58, 62, 63,
])


def unpack_pixel(payload, offset, result):
    if offset < 0:
        return
    result[:8] = np.frombuffer(payload[offset:offset + 8], dtype=np.uint8)
    offset += 8
    cursor = 8
    while cursor < 512:
        count = payload[offset]
        offset += 1
        result[cursor:cursor + count] = np.frombuffer(payload[offset:offset + count], dtype=np.int8)
        offset += count
        skip = payload[offset]
        offset += 1
        if count + skip == 0:
            raise ValueError("Stalled coefficient run in USC archive")
        cursor += count + skip


def inverse_blocks(packed):
    ordered = packed.copy()
    dc = np.arange(1, 8)
    block_starts = 64 * dc
    ordered[..., dc], ordered[..., block_starts] = packed[..., block_starts], packed[..., dc]
    coefficients = ordered.reshape(*ordered.shape[:-1], 8, 64)[..., ZIGZAG]
    tiles = idctn(coefficients.reshape(*coefficients.shape[:-1], 8, 8), axes=(-2, -1), norm="ortho")
    tiles = tiles.reshape(*ordered.shape[:-1], 2, 4, 8, 8).swapaxes(-3, -2)
    return tiles.reshape(*ordered.shape[:-1], 16, 32)


def read_maps(path):
    blob = path.read_bytes()
    columns, rows, width, height, size = struct.unpack_from("<5i", blob)
    offset = 20 + 12 * width * height
    if (columns, rows) != (32, 16) or len(blob) != offset + size:
        raise ValueError(f"Unexpected USC archive header: {path}")
    indices = np.frombuffer(blob, dtype="<i4", count=3 * width * height, offset=20)
    return indices.reshape(3, height, width)[:, ::-1], memoryview(blob)[offset:]


def eye_boxes(image, locator):
    detection = locator.process(np.asarray(image)).multi_face_landmarks
    if not detection:
        return []
    points = np.array([[point.x * image.width, point.y * image.height] for point in detection[0].landmark])
    eyes = []
    for start in (468, 473):
        center = points[start]
        radius = float(np.median(np.linalg.norm(points[start + 1:start + 5] - center, axis=1)))
        half = max(8, int(np.ceil(2 * radius)))
        x, y = (round(float(coord)) for coord in center)
        box = [max(0, x - half), max(0, y - half), min(image.width, x + half + 1), min(image.height, y + half + 1)]
        eyes.append({"center": center.tolist(), "radius_px": radius, "box": box})
    return sorted(eyes, key=lambda eye: eye["center"][0])


def crop_grid(indices, payload, box):
    x0, y0, x1, y1 = box
    offsets = indices[:, y0:y1, x0:x1]
    packed = np.zeros((*offsets.shape, 512), dtype=np.float32)
    for offset, result in zip(offsets.flat, packed.reshape(-1, 512), strict=True):
        unpack_pixel(payload, int(offset), result)
    return inverse_blocks(packed).transpose(3, 4, 1, 2, 0)


def run(root, output):
    output.mkdir(parents=True, exist_ok=True)
    result = []
    maps = sorted((root / "vendor/usc").rglob("level2.map"))
    sheet = Image.new("RGB", (5 * 205, 2 * 238), "#ffffff")
    draw = ImageDraw.Draw(sheet)
    with mp.solutions.face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1, refine_landmarks=True) as locator:
        for index, path in enumerate(maps):
            key = path.parent.name
            archive_key = "headdress" if key == "headress" else key
            original = root / "results/usc" / key
            with Image.open(original / "uniform.png") as image:
                portrait = image.convert("RGB")
            eyes = eye_boxes(portrait, locator) if key not in ARTIFACTS else []
            if eyes:
                indices, payload = read_maps(path)
                grids = [crop_grid(indices, payload, eye["box"]) for eye in eyes]
                comparisons = []
                for col in range(0, 32, 4):
                    reference = np.load(original / f"row7-col{col}-linear.npy", allow_pickle=False)
                    for eye, grid in zip(eyes, grids, strict=True):
                        x0, y0, x1, y1 = eye["box"]
                        expected = reference[y0:y1, x0:x1]
                        np.testing.assert_allclose(grid[7, col], expected, rtol=1e-5, atol=.001)
                        comparisons.append(float(np.max(np.abs(grid[7, col] - expected))))
                np.savez_compressed(output / f"{archive_key}-eyes.npz", left=grids[0], right=grids[1])
                overlay = ImageDraw.Draw(portrait)
                for eye in eyes:
                    overlay.rectangle(eye["box"], outline="#69f3cb", width=2)
            portrait.thumbnail((194, 206))
            dx, dy = index % 5 * 205, index // 5 * 238
            sheet.paste(portrait, (dx + 5, dy + 24))
            draw.text((dx + 6, dy + 5), archive_key.title() + (" · artifact" if key in ARTIFACTS else ""), fill="#222222")
            result.append({
                "archive": archive_key, "capture": "artifact" if key in ARTIFACTS else "person",
                "sha256": file_hash(root / "downloads" / f"face-{archive_key}.zip"),
                "eyes": eyes, "decoded_grid_directions_per_eye": 512 if eyes else 0,
                "max_error_in_eight_decoder_checks": max(comparisons) if eyes else None,
            })
    sheet.save(output / "release-inventory.png")
    write_json(output / "summary.json", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.root, args.output)


if __name__ == "__main__":
    main()
