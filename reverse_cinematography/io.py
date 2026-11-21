"""Atomic products and image I/O at workflow boundaries."""

from contextlib import contextmanager
from hashlib import sha256
import json
import fcntl
import os
from pathlib import Path
import re
import shutil
import tempfile

import numpy as np
from PIL import Image

TB = 10**12


def read_json(path):
    return json.loads(Path(path).read_text())


def signature(value):
    return sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def file_hash(path):
    with Path(path).open("rb") as file:
        digest = sha256()
        for block in iter(lambda: file.read(1024**2), b""):
            digest.update(block)
        return digest.hexdigest()


def ident(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", value):
        raise ValueError(f"Invalid identifier {value!r}")
    return value


@contextmanager
def atomic_file(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".rc-partial-file-", delete=False) as file:
        temp = Path(file.name)
    try:
        yield temp
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def write_json(path, value):
    with atomic_file(path) as temp:
        temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


@contextmanager
def product(path, spec):
    """Publish a complete directory, or reuse one generated from identical inputs."""
    path = Path(path)
    key = signature(spec)
    if path.exists():
        if read_json(path / "provenance.json")["signature"] != key:
            raise ValueError(f"Inputs changed for {path}. Use a fresh output directory.")
        yield None
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = Path(tempfile.mkdtemp(prefix=".rc-partial-product-", dir=path.parent))
    try:
        yield temp
        write_json(temp / "provenance.json", {"signature": key, "inputs": spec})
        temp.rename(path)
    finally:
        if temp.exists():
            shutil.rmtree(temp)



@contextmanager
def workspace_lock(root, sections=()):
    """Serialize writers in one workspace and reclaim interrupted private temporaries."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".rc-workspace.lock").open("a") as file:
        fcntl.flock(file, fcntl.LOCK_EX)
        for directory in (root, *(root / section for section in sections)):
            for path in directory.glob(".rc-partial-*"):
                if path.is_dir() and not path.is_symlink():
                    shutil.rmtree(path)
                else:
                    path.unlink()
        yield


def size_bytes(root):
    return sum(path.stat().st_size for path in Path(root).rglob("*") if path.is_file())


def disk_check(root, needed, budget=TB):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    used = size_bytes(root)
    if needed > shutil.disk_usage(root).free or used + needed > budget:
        raise ValueError(f"Disk budget exceeded at {root}: {used} used + {needed} requested")
    return used


def srgb_to_linear(image):
    return np.where(image <= .04045, image / 12.92, ((image + .055) / 1.055) ** 2.4)


def linear_to_srgb(image):
    image = np.clip(image, 0, 1)
    return np.where(image <= .0031308, image * 12.92, 1.055 * image ** (1 / 2.4) - .055)


def rgb_float(array):
    array = np.asarray(array)
    if array.ndim != 3 or array.shape[-1] != 3:
        raise ValueError("Expected H x W x 3 RGB image")
    if np.issubdtype(array.dtype, np.integer):
        return array.astype(np.float32) / np.iinfo(array.dtype).max
    return array.astype(np.float32)



def png_16bit(path):
    if path.suffix.lower() != ".png":
        return False
    with path.open("rb") as file:
        header = file.read(25)
    return header[24:] == b"\x10"


def read_rgb(path, transfer="linear"):
    path = Path(path)
    if path.suffix == ".npy":
        array = np.load(path, allow_pickle=False)
    elif path.suffix.lower() in {".hdr", ".exr", ".tif", ".tiff"} or png_16bit(path):
        os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
        import cv2

        array = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if array is None:
            raise ValueError(f"Could not decode {path}")
        array = array[..., [2, 1, 0]] if array.ndim == 3 and array.shape[2] >= 3 else array
    else:
        with Image.open(path) as image:
            array = np.array(image.convert("RGB"))
    return decode_rgb(array, transfer)


def decode_rgb(array, transfer):
    rgb = rgb_float(array)
    if not np.isfinite(rgb).all() or np.any(rgb < 0):
        raise ValueError("RGB samples must be finite and nonnegative")
    if transfer == "srgb":
        return srgb_to_linear(rgb)
    if transfer != "linear":
        raise ValueError(f"Unknown transfer {transfer!r}")
    return rgb


def png(path, image):
    Image.fromarray(np.rint(np.clip(image, 0, 1) * 255).astype(np.uint8)).save(path)


def fingerprint(path):
    path = Path(path).resolve()
    stat = path.stat()
    return [str(path), stat.st_size, stat.st_mtime_ns]


def manifest(root):
    entries = []
    for record in sorted(Path(root).glob("*/record.json")):
        entry = read_json(record)
        entry["path"] = record.parent
        entries.append(entry)
    if not entries:
        raise ValueError(f"No sample products in {root}")
    return entries
