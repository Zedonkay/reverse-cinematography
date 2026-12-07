"""Prepare common-camera POLAR preview expressions for matched ray learning."""

import argparse
from collections import defaultdict
from pathlib import Path

import mediapipe as mp
import numpy as np
from PIL import Image

from reverse_cinematography import ray_learning as rl
from reverse_cinematography.io import file_hash, product, read_json, write_json
from reverse_cinematography.sphere import xyz
from scripts.ray_training_probe import encoded


def locate(path, mesh):
    with Image.open(path) as image:
        upright = image.convert("RGB").transpose(Image.Transpose.ROTATE_270)
    locator_image = upright.copy()
    locator_image.thumbnail((1000, 1000), Image.Resampling.LANCZOS)
    found = mesh.process(np.asarray(locator_image)).multi_face_landmarks
    if not found:
        return None
    points = np.array([[mark.x * upright.width, mark.y * upright.height] for mark in found[0].landmark])
    minimum, maximum = points.min(axis=0), points.max(axis=0)
    margin = (maximum - minimum) * .18
    x0, y0 = np.maximum((0, 0), np.floor(minimum - margin)).astype(int).tolist()
    x1, y1 = np.minimum(upright.size, np.ceil(maximum + margin)).astype(int).tolist()
    eyes = []
    for start in (468, 473):
        center = points[start]
        radius = float(np.median(np.linalg.norm(points[start + 1:start + 5] - center, axis=1)))
        if radius < 5 or not (x0 + radius < center[0] < x1 - radius and y0 + radius < center[1] < y1 - radius):
            return None
        eyes.append([float(center[0] - x0), float(center[1] - y0), radius])
    eyes.sort()
    return [x0, y0, x1, y1], eyes


def prepare(preview, complete, light_index, output, identity_roster):
    takes = sorted(preview.glob("*/0[1357]/C11"))
    takes.insert(0, complete)
    index = [(filename, int(el), int(az)) for filename, _, el, az in
             (line.split() for line in light_index.read_text().splitlines())]
    provenance = {"stage": file_hash(__file__), "light_index": file_hash(light_index),
                  "identity_roster": file_hash(identity_roster),
                  "geometry": file_hash(rl.__file__),
                  "checksums": {"/".join(path.parts[-3:]): file_hash(path / ("sha256.txt" if path != complete
                                                                            else "provenance.json")) for path in takes}}
    with product(output, provenance) as temp:
        if temp is None:
            return
        images = defaultdict(list)
        labels, accepted, rejected = [], {}, []
        fields = ("face", *rl.CONDITIONS[1:], *(f"{name}-half" for name in rl.CONDITIONS[1:]))
        with mp.solutions.face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1, refine_landmarks=True) as mesh:
            for take in takes:
                person, expression, camera = take.parts[-3:]
                key = f"{person}/{expression}/{camera}"
                geometry = locate(take / "000022.jpg", mesh)
                if geometry is None:
                    rejected.append(key)
                    continue
                box, eyes = geometry
                accepted[key] = {"box": box, "irises": eyes}
                for filename, el, az in index:
                    with Image.open(take / filename) as source:
                        image = source.transpose(Image.Transpose.ROTATE_270).crop(box)
                    values = encoded(image, eyes, 1.5, [key, filename])
                    for field, value in zip(fields, values, strict=True):
                        images[field].append(value)
                    labels.append({"person": person, "expression": expression, "camera": camera, "az": az, "el": el,
                                   "direction": xyz(*np.radians([az, el])).tolist()})
                print(f"{key} · {len(labels)} staged frames", flush=True)
        for field, arrays in images.items():
            np.save(temp / f"{field}.npy", np.stack(arrays))
        write_json(temp / "labels.json", labels)
        write_json(temp / "take-screen.json", {"accepted": accepted, "rejected": rejected})
        original = read_json(identity_roster)["identities"]
        qualified = {label["person"] for label in labels}
        write_json(temp / "identity-splits.json", {key: [person for person in people if person in qualified]
                                                  for key, people in original.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("preview", "complete", "light_index", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--identity-roster", type=Path,
                        default=Path("work/semester-project/polar-audited/inputs/study.json"))
    args = parser.parse_args()
    prepare(args.preview, args.complete, args.light_index, args.output, args.identity_roster)


if __name__ == "__main__":
    main()
