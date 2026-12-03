"""One frontal take per invocation. Source manifests stay alongside private data."""

from io import BytesIO
import os
from pathlib import Path, PurePosixPath
import shutil
from urllib.error import URLError
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
from PIL import Image

from .io import (TB, atomic_file, decode_rgb, disk_check, fingerprint, ident, linear_to_srgb,
                 product, read_json, read_rgb, signature, size_bytes, write_json)
from .sphere import AREA, AXES, RGB, SHAPE, cells, panorama, unit

SPLITS = ("train", "val", "test")


def partition(study):
    """Resolve identity and family independently. Origins group derivatives."""
    identities, families, origins = {}, {}, {}
    for split in SPLITS:
        for identity in study["identities"][split]:
            if ident(identity) in identities:
                raise ValueError(f"Identity appears more than once: {identity}")
            identities[identity] = split
        for family in study["families"][split]:
            if ident(family) in families:
                raise ValueError(f"Lighting family appears more than once: {family}")
            families[family] = split
    setups, arrangements = {}, {}
    for setup in study["setups"]:
        name = ident(setup["id"])
        if name in setups:
            raise ValueError(f"Duplicate setup {name}")
        split = families[setup["family"]]
        origin = ident(setup.get("origin", setup["family"]))
        if origins.setdefault(origin, split) != split:
            raise ValueError(f"Lighting origin crosses splits: {origin}")
        absolute = {key: np.asarray(value, dtype=float) for group in setup["groups"]
                    for key, value in group.items()}
        scale = max((value.max() for value in absolute.values()), default=0)
        if scale <= 0 or not np.isfinite(scale):
            raise ValueError(f"Invalid lighting arrangement for {name}")
        arrangement = tuple(sorted((key, *np.round(value / scale, 9)) for key, value in absolute.items()))
        if arrangements.setdefault(arrangement, split) != split:
            raise ValueError(f"Same lighting arrangement crosses splits: {name}")
        setups[name] = (split, setup)
    return identities, setups


def stage(spec_path, root, budget=TB):
    """Download one selected archive and extract only explicitly listed ZIP members."""
    spec_path, root = Path(spec_path), Path(root)
    spec = read_json(spec_path)
    take = ident(spec["take"])
    incoming = root / "stage"
    incoming.mkdir(parents=True, exist_ok=True)
    total_at_start = size_bytes(root)
    archive = (spec_path.parent / spec["archive"]).resolve() if "archive" in spec else None
    remote_archive = archive is None
    if remote_archive:
        archive = incoming / f"{take}.zip"
        size = int(spec["archive_bytes"])
        if not archive.exists():
            disk_check(root, size, budget)
            try:
                with atomic_file(archive) as temp:
                    with urlopen(os.environ[spec["url_env"]], timeout=60) as response, temp.open("wb") as dest:
                        received = 0
                        for block in iter(lambda: response.read(1024**2), b""):
                            received += len(block)
                            if received > size:
                                raise ValueError("Remote archive exceeds its declared byte size")
                            dest.write(block)
                    if received != size:
                        raise ValueError("Incomplete archive transfer")
            except URLError:
                raise RuntimeError(f"Unable to download archive for {take}") from None
        elif archive.stat().st_size != size:
            raise ValueError("Existing staged ZIP differs from declared byte size")
    target = incoming / take
    # Also account for an archive placed alongside, rather than inside, the work root.
    external = 0 if archive.is_relative_to(root.resolve()) else archive.stat().st_size
    with product(target, {"spec": spec, "archive": fingerprint(archive)}) as temp:
        if temp is not None:
            with ZipFile(archive) as source:
                members = [source.getinfo(name) for name in spec["members"]]
                disk_check(root, sum(item.file_size for item in members), budget - external)
                for item in members:
                    name = PurePosixPath(item.filename)
                    if name.is_absolute() or ".." in name.parts or item.is_dir():
                        raise ValueError(f"Expected an ordinary relative file: {name}")
                    dest = temp.joinpath(*name.parts)
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    with source.open(item) as entry, dest.open("wb") as file:
                        shutil.copyfileobj(entry, file)
            write_json(temp / "disk.json", {
                "archive_bytes": archive.stat().st_size, "extracted_bytes": size_bytes(temp),
                "workspace_bytes_before": total_at_start, "workspace_bytes_staged": size_bytes(root),
                "archive_on_workspace": archive.is_relative_to(root.resolve()),
            })
    return target


class Take:
    """Read calibrated OLAT frames as linear RGB without downsampling their eye pixels."""

    def __init__(self, path):
        self.path = Path(path)
        self.spec = spec = read_json(self.path)
        self.root = self.path.parent
        self.dataset = spec["dataset"]
        self.transfer = spec["transfer"]
        self.camera = spec["camera"]
        self.k = np.asarray(self.camera["K"])
        if self.k.shape != (3, 3) or not np.isfinite(self.k).all() or min(self.k[0, 0], self.k[1, 1]) <= 0:
            raise ValueError("Expected native rectified 3 x 3 camera intrinsics")
        self.color = np.asarray(spec.get("color_matrix", np.eye(3)), dtype=np.float32)
        if self.color.shape != (3, 3) or not np.isfinite(self.color).all():
            raise ValueError("Expected a finite 3 x 3 linear RGB color matrix")
        if self.dataset not in {"polar", "faceolat", "becominglit", "usc", "fixture"}:
            raise ValueError(f"Unknown light-stage dataset {self.dataset!r}")
        self.parquet = self.root / spec["parquet"] if self.dataset == "polar" else None
        self.rotation = int(spec.get("rotation_ccw", 0))
        self.black = spec.get("black_frame")
        self.black_level = np.asarray(spec.get("black_level_rgb", [0, 0, 0]), dtype=np.float32)
        self.reexposure = float(spec.get("capture_exposure_scale", 1))
        if (self.black and np.any(self.black_level)) or not np.isfinite(self.reexposure) or self.reexposure <= 0:
            raise ValueError("Use a black frame or a fixed black level and a positive capture exposure scale")
        if self.parquet:
            import pyarrow.parquet as pq

            self.reader = pq.ParquetFile(self.parquet)
            info = self.reader.read(columns=["info"])["info"].to_pylist()
            if len(info) != 1 or info[0] != spec["parquet_info"]:
                raise ValueError("POLAR parquet does not match the selected OLAT take/camera")
        self.lights = {}
        for light in spec["lights"]:
            name = ident(light["id"])
            vector = np.asarray(light["direction"], dtype=float)
            if name in self.lights or vector.shape != (3,) or not np.isfinite(vector).all() or not np.any(vector):
                raise ValueError(f"Invalid light or duplicate ID: {name}")
            energy = np.asarray(light["incident_rgb"], dtype=float)
            gain = float(light["capture_gain"])
            if energy.shape != (3,) or not np.isfinite(energy).all() or np.any(energy < 0) or not (energy @ RGB > 0 and np.isfinite(gain) and gain > 0):
                raise ValueError(f"Invalid radiometric calibration for {name}")
            self.lights[name] = {**light, "direction": unit(vector), "incident_rgb": energy}

    def raw(self, frame):
        if self.parquet:
            blob = self.reader.read(columns=[frame])[frame][0].as_py()
            with Image.open(BytesIO(blob)) as image:
                return np.rot90(decode_rgb(np.array(image.convert("RGB")), self.transfer), self.rotation)
        return np.rot90(read_rgb(self.root / frame, self.transfer), self.rotation)

    def dependencies(self, weights):
        if self.parquet:
            return [fingerprint(self.parquet)]
        frames = {self.lights[key]["frame"] for key in weights}
        if self.black:
            frames.add(self.black)
        return [fingerprint(self.root / frame) for frame in sorted(frames)]

    def render(self, terms):
        dark = self.raw(self.black) * self.reexposure if self.black else self.black_level
        composed = None
        for light, amount in terms.items():
            meta = self.lights[light]
            image = (self.raw(meta["frame"]) * self.reexposure - dark) @ self.color.T
            if self.dataset == "faceolat":
                np.maximum(image, 0, out=image)
            image *= np.asarray(amount, dtype=np.float32) * meta["capture_gain"]
            if composed is None:
                composed = image
            else:
                if image.shape != composed.shape:
                    raise ValueError("OLAT views must be aligned at identical resolution")
                composed += image
        return np.maximum(composed, 0)


def reference(take, setup):
    image = np.zeros((*SHAPE, 3), dtype=np.float32)
    groups, weights = [], {}
    for group in setup["groups"]:
        vectors, energies, bins = [], [], set()
        for light, values in group.items():
            rgb = np.array(values, dtype=float)
            if (light in weights or rgb.shape != (3,) or not np.isfinite(rgb).all()
                    or np.any(rgb < 0) or not np.any(rgb)):
                raise ValueError(f"Invalid or repeated setup contribution for {light}")
            meta = take.lights[light]
            direction = meta["direction"]
            if direction[2] < 0:
                raise ValueError(f"Annotated light {light} is outside the evaluation hemisphere")
            incoming = meta["incident_rgb"] * rgb
            energy = incoming @ RGB
            if energy <= 0:
                raise ValueError(f"Setup applied no calibrated energy for {light}")
            cell = tuple(int(i) for i in cells(direction))
            image[cell] += incoming / AREA[cell]
            bins.add(cell)
            weights[light] = values
            vectors.append(direction)
            energies.append(energy)
        if not energies:
            raise ValueError("A source group cannot be empty")
        center = unit(np.asarray(energies) @ np.asarray(vectors))
        groups.append({"direction": center.tolist(), "energy": float(sum(energies)),
                       "directions": len(energies), "cells": len(bins)})
    if not groups:
        raise ValueError("A setup needs at least one source group")
    return image, groups, weights


def appearance(linear, config):
    gain = float(config["exposure"])
    if not np.isfinite(gain) or gain <= 0:
        raise ValueError("Exposure must be positive and finite")
    image = gain * linear
    if config["tone"] == "reinhard":
        return image / (1 + image)
    if config["tone"] == "clip":
        return np.clip(image, 0, 1)
    raise ValueError("Tone map must be clip or reinhard")


def native_crops(image, eyes):
    crops = {}
    h, w = image.shape[:2]
    for eye, spec in eyes.items():
        x0, y0, x1, y1 = spec["box"]
        if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
            raise ValueError(f"Eye box outside native image: {eye}")
        crops[ident(eye)] = image[y0:y1, x0:x1]
    return crops


def save_portrait(temp, linear, eyes, max_side):
    crops = native_crops(linear, eyes)
    np.savez_compressed(temp / "eyes.npz", **crops)
    display = Image.fromarray(np.rint(linear_to_srgb(linear) * 255).astype(np.uint8))
    display.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    display.save(temp / "portrait.png")


def render(study_path, take_path, root, budget=TB):
    study = read_json(study_path)
    identities, setups = partition(study)
    take = Take(take_path)
    spec = take.spec
    identity = ident(spec["identity"])
    split = identities[identity]
    ident(spec["take"])
    ident(spec["camera"]["id"])
    root = Path(root)
    rows = []
    study_sig = signature(study)
    for name, (setup_split, setup) in setups.items():
        if setup_split != split:
            continue
        image, sources, weights = reference(take, setup)
        record = {"id": f"{identity}--{name}", "identity": identity, "family": setup["family"],
                  "origin": setup.get("origin", setup["family"]), "split": split, "setup": name,
                  "sources": sources, "dataset": take.dataset, "take": spec["take"],
                  "eyes": spec["eyes"], "K": take.k.tolist(), "study": study_sig}
        meta = {"take": spec, "record": record, "appearance": study["appearance"], "setup": setup,
                "face_max_side": study.get("face_max_side", 1024), "frames": take.dependencies(weights)}
        target = root / "rendered" / record["id"]
        with product(target, meta) as temp:
            if temp is not None:
                linear = appearance(take.render(weights), study["appearance"])
                native_bytes = sum(crop.nbytes for crop in native_crops(linear, spec["eyes"]).values())
                bound = native_bytes * 2 + min(linear.nbytes, meta["face_max_side"]**2 * 12) + 100_000
                disk_check(root, bound, budget)
                save_portrait(temp, linear, spec["eyes"], meta["face_max_side"])
                np.save(temp / "reference.npy", image)
                write_json(temp / "record.json", record)
        rows.append(record["id"])
    if not rows:
        raise ValueError(f"No {split} lighting setups selected for {identity}")
    return rows


def import_portrait(spec_path, root, budget=TB):
    """Import a calibrated measured SPLiT pair or a user-supplied film frame."""
    spec_path, root = Path(spec_path), Path(root)
    spec = read_json(spec_path)
    base = spec_path.parent
    name = ident(spec["id"])
    face = base / spec["image"]
    paths = [fingerprint(face)]
    measured = "panorama" in spec
    if measured:
        for field in ("identity", "room"):
            ident(spec[field])
        if spec["split"] not in SPLITS:
            raise ValueError("Measured samples must be labeled train, val, or test by room")
        paths.append(fingerprint(base / spec["panorama"]))
    record = {key: value for key, value in spec.items() if key not in ("image", "panorama")}
    record["dataset"] = "split-measured" if measured else "film"
    record["sources"] = spec.get("sources", [])
    if measured:
        record["family"] = record["origin"] = spec["room"]
    with product(root / "rendered" / name, {"spec": spec, "files": paths}) as temp:
        if temp is not None:
            linear = read_rgb(face, spec.get("transfer", "srgb"))
            disk_check(root, linear.nbytes * 2 + (0 if measured else face.stat().st_size) + 100_000, budget)
            save_portrait(temp, linear, spec["eyes"], spec.get("face_max_side", 1024))
            if not measured:
                # A consistent safe filename for the local gallery.
                shutil.copyfile(face, temp / ("still" + face.suffix.lower()))
            else:
                ref = panorama(read_rgb(base / spec["panorama"]), spec["pano_to_camera"])
                np.save(temp / "reference.npy", ref)
            write_json(temp / "record.json", record)
    return name


def becominglit(config_path, output):
    """Convert the released per-frame pattern metadata to a single-camera take spec."""
    base = Path(config_path).parent
    spec = read_json(config_path)
    metadata, mapping = (read_json(base / spec[field]) for field in ("light_metadata", "frame_patterns"))
    mapping = {str(frame): pattern for frame, pattern in
               (mapping.items() if isinstance(mapping, dict) else mapping)}
    calibration = spec["calibration"]
    transform = np.asarray(calibration["world_to_cam"])
    center = np.asarray(calibration["subject_center_world"])
    patterns = metadata["light_pattern"] if "light_pattern" in metadata else metadata["light_patterns"]
    pattern_key = spec.get("pattern_key", "light_index_durations" if "light_pattern" in metadata else "lights")
    lights = []
    for key in spec["frames"]:
        pattern = patterns[mapping[str(key)]]
        pulses = pattern[pattern_key]
        if len(pulses) != 1 or pulses[0][1] <= 0:
            raise ValueError(f"Frame {key} does not contain one calibrated light")
        light, duration = pulses[0]
        position = np.asarray(metadata["light_positions"][light])
        direction = AXES * (transform[:3, :3] @ (position - center))
        radiometry = spec["light_calibration"][str(light)]
        lights.append({"id": str(radiometry["id"]), "frame": spec["frame_template"].format(frame=key),
                       "direction": unit(direction).tolist(), "incident_rgb": radiometry["incident_rgb"],
                       "capture_gain": radiometry["capture_gain"] / duration})
    result = {key: spec[key] for key in ("identity", "take", "transfer", "camera", "eyes")}
    result.update(dataset="becominglit", lights=lights, color_matrix=calibration["color_matrix"])
    for key in ("black_frame", "black_level_rgb", "capture_exposure_scale"):
        if key in spec:
            result[key] = spec[key]
    output = Path(output)
    if output.parent.resolve() != base.resolve():
        raise ValueError("Save the converted manifest next to the source manifest for relative frame paths")
    write_json(output, result)
    return output


def faceolat(config_path, output):
    """Index the release's zero-based capture frames and one-based active light IDs."""
    config_path, output = Path(config_path), Path(output)
    spec = read_json(config_path)
    if output.parent.resolve() != config_path.parent.resolve():
        raise ValueError("Save the generated manifest next to its source configuration")
    patterns = read_json(config_path.parent / spec["frame_patterns"])
    radiometry = spec["light_calibration"]
    lights = []
    for frame, pattern in enumerate(patterns):
        active = str(pattern[1])
        if active not in radiometry:
            continue
        calibrated = radiometry[active]
        lights.append({
            "id": calibrated.get("id", active),
            "frame": spec["frame_template"].format(take=spec["take"], camera=spec["camera"]["id"], frame=frame),
            **{key: calibrated[key] for key in ("direction", "incident_rgb", "capture_gain")},
        })
    if not lights:
        raise ValueError("No selected single-light frames in the FaceOLAT frame table")
    fields = ("identity", "take", "transfer", "camera", "eyes", "color_matrix", "black_level_rgb",
              "black_frame", "capture_exposure_scale", "rotation_ccw")
    result = {key: spec[key] for key in fields if key in spec}
    write_json(output, {**result, "dataset": "faceolat", "lights": lights})
    return output
