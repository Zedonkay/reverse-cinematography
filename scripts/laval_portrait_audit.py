"""Qualify Laval Faces and Light for real-portrait corneal validation."""

import argparse
from collections import Counter
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from struct import unpack
import tarfile

import cv2
import mediapipe as mp
import numpy as np

from reverse_cinematography.glints import MAX_EYE_DISAGREEMENT_DEG, pixel_ray, strongest_glint
from reverse_cinematography.io import file_hash, linear_to_srgb, product, write_json
from reverse_cinematography.optics import LIMBUS
from reverse_cinematography.sphere import RGB, angular, unit


EYES = (
    (468, (33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246)),
    (473, (362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398)),
)


def attributes(encoded):
    stream = BytesIO(encoded)
    if stream.read(4) != b"\x76\x2f\x31\x01":
        raise ValueError("Unexpected OpenEXR signature")
    stream.read(4)

    def token():
        chars = bytearray()
        while (char := stream.read(1)) != b"\x00":
            if not char or len(chars) >= 255:
                raise ValueError("Invalid OpenEXR header token")
            chars.extend(char)
        return chars.decode("ascii")

    keys = []
    while name := token():
        attribute_type = token()
        size, = unpack("<I", stream.read(4))
        stream.seek(size, 1)
        keys.append(f"{name}:{attribute_type}")
    return keys


def measure_eyes(linear, mesh):
    h, w = linear.shape[:2]
    exposure = max(float(np.percentile(linear @ RGB, 98)), 1e-6)
    image = np.clip(linear / exposure, 0, 1)
    display = np.rint(255 * linear_to_srgb(image)).astype(np.uint8)
    faces = mesh.process(display).multi_face_landmarks
    if not faces:
        return {"face_detected": False, "eyes": []}
    points = np.array([(point.x * w, point.y * h) for point in faces[0].landmark])
    focal = 1.5 * w
    intrinsics = np.array([[focal, 0., (w - 1) / 2], [0., focal, (h - 1) / 2], [0., 0., 1.]])
    inverse = np.linalg.inv(intrinsics)
    eyes, rays = [], []
    for center_id, contour in EYES:
        center = points[center_id]
        radius = float(np.median(np.linalg.norm(points[center_id + 1:center_id + 5] - center, axis=1)))
        result = {"iris_diameter_px": 2 * radius, "status": "iris diameter below 10 px"}
        eyes.append(result)
        if radius < 5:
            continue
        x0, y0 = np.maximum(0, np.floor(center - radius)).astype(int)
        x1, y1 = np.minimum((w, h), np.ceil(center + radius).astype(int) + 1)
        if x1 <= x0 or y1 <= y0:
            result["status"] = "eye outside image"
            continue
        aperture = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
        cv2.fillPoly(aperture, [np.rint(points[list(contour)] - [x0, y0]).astype(np.int32)], 1)
        yy, xx = np.ogrid[y0:y1, x0:x1]
        visible = aperture.astype(bool) & ((xx - center[0])**2 + (yy - center[1])**2 <= radius**2)
        glint = strongest_glint(image[y0:y1, x0:x1], visible)
        if glint is None:
            result["status"] = "no compact highlight"
            continue
        pixel, contrast = glint
        sphere_center = (inverse @ np.r_[center, 1.]) * LIMBUS * focal / radius
        direction = pixel_ray(pixel + [x0, y0], inverse, sphere_center, -unit(sphere_center))
        result.update(status="compact highlight", contrast=contrast)
        if direction is not None:
            result["ray"] = direction.tolist()
            rays.append(direction)
    return {"face_detected": True, "eyes": eyes,
            "binocular_separation_deg": float(angular(*rays)) if len(rays) == 2 else None}


def audit(path, output):
    rows = {}
    with tarfile.open(path, "r|gz") as archive, mp.solutions.face_mesh.FaceMesh(
        static_image_mode=True, max_num_faces=1, refine_landmarks=True,
    ) as mesh:
        for member in archive:
            if member.isdir():
                continue
            identity, kind = Path(member.name).stem.rsplit("-", 1)
            if not member.isfile() or kind not in ("face", "envmap"):
                raise ValueError(f"Unexpected Faces and Light member {member.name}")
            row = rows.setdefault(identity, {"session": identity.rsplit("-", 1)[0]})
            if kind in row:
                raise ValueError(f"Duplicate {kind} for {identity}")
            with archive.extractfile(member) as stream:
                encoded = stream.read()
            bgr = cv2.imdecode(np.frombuffer(encoded, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
            if bgr is None or bgr.ndim != 3 or bgr.shape[2] != 3 or not np.isfinite(bgr).all():
                raise ValueError(f"Could not decode {member.name}")
            record = {"member": member.name, "sha256": sha256(encoded).hexdigest(),
                      "width_height": bgr.shape[1::-1], "header": attributes(encoded)}
            if kind == "face":
                record.update(measure_eyes(bgr[..., ::-1], mesh))
            row[kind] = record
    if len(rows) != 137 or any("face" not in row or "envmap" not in row for row in rows.values()):
        raise ValueError("Expected 137 exact portrait and environment stem matches")

    portraits = [row["face"] for row in rows.values()]
    diameters = [eye["iris_diameter_px"] for portrait in portraits for eye in portrait["eyes"]]
    separation = [row["binocular_separation_deg"] for row in portraits
                  if row.get("binocular_separation_deg") is not None]
    probes = [row["envmap"] for row in rows.values()]
    report = {
        "pairs": len(rows), "capture_groups": len({row["session"] for row in rows.values()}),
        "distinct_probe_bytes": len({row["sha256"] for row in probes}),
        "portrait_sizes": sorted({row["width_height"] for row in portraits}),
        "probe_sizes": sorted({row["width_height"] for row in probes}),
        "portrait_header_attributes": sorted({key for row in portraits for key in row["header"]}),
        "probe_header_attributes": sorted({key for row in probes for key in row["header"]}),
        "faces_detected": sum(row["face_detected"] for row in portraits),
        "median_native_iris_diameter_px": float(np.median(diameters)) if diameters else None,
        "eye_status": dict(Counter(eye["status"] for row in portraits for eye in row["eyes"])),
        "portraits_with_two_traced_glints": len(separation),
        "two_eye_agreement_threshold_deg": MAX_EYE_DISAGREEMENT_DEG,
        "portraits_with_agreeing_glints": sum(value <= MAX_EYE_DISAGREEMENT_DEG for value in separation),
        "optical_assumptions": "Approximate focal length of 1.5 image widths and a camera-facing corneal axis.",
    }
    write_json(output / "pairs.json", rows)
    write_json(output / "report.json", report)
    print(report, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(2)
    with product(args.output, {"archive": file_hash(args.archive), "code": file_hash(__file__)}) as output:
        if output is not None:
            audit(args.archive, output)


if __name__ == "__main__":
    main()
