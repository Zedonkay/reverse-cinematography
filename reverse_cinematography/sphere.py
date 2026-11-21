"""Directions point from subject to light: +x image right, +y up, +z toward camera."""

import numpy as np
from scipy.ndimage import map_coordinates

SHAPE = (32, 64)
RGB = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
EL = np.linspace(np.pi / 2, -np.pi / 2, SHAPE[0] + 1)
AZ = np.linspace(-np.pi / 2, np.pi / 2, SHAPE[1] + 1)
AREA = np.broadcast_to((np.sin(EL[:-1]) - np.sin(EL[1:]))[:, None] * np.diff(AZ), SHAPE)
AXES = np.array([1, -1, -1])


def unit(vector):
    vector = np.asarray(vector)
    return vector / np.linalg.norm(vector, axis=-1, keepdims=True)


def xyz(az, el):
    return np.stack(np.broadcast_arrays(np.sin(az) * np.cos(el), np.sin(el),
                                        np.cos(az) * np.cos(el)), axis=-1)


DIRECTIONS = xyz((AZ[1:] + AZ[:-1])[None, :] / 2, (EL[1:] + EL[:-1])[:, None] / 2)


def angles(directions):
    x, y, z = np.moveaxis(unit(directions), -1, 0)
    return np.arctan2(x, z), np.arcsin(np.clip(y, -1, 1))


def cells(directions):
    az, el = angles(directions)
    rows = np.floor((0.5 - el / np.pi) * SHAPE[0]).astype(int)
    cols = np.floor((0.5 + az / np.pi) * SHAPE[1]).astype(int)
    return np.clip(rows, 0, SHAPE[0] - 1), np.clip(cols, 0, SHAPE[1] - 1)


def angular(a, b):
    a, b = unit(a), unit(b)
    return np.degrees(np.arctan2(np.linalg.norm(np.cross(a, b), axis=-1),
                                 np.sum(a * b, axis=-1)))


def normalize(image):
    mean = np.sum((image @ RGB) * AREA) / AREA.sum()
    return image / mean if mean > 0 else np.zeros_like(image)


def sample(image, rows, cols):
    return np.stack([map_coordinates(c, (rows, cols), order=1, mode="nearest")
                     for c in np.moveaxis(image, -1, 0)], axis=-1)


def mirror_ball(image):
    """SPLiT uses an orthographic sphere with +z normal at its center."""
    if image.shape[0] != image.shape[1]:
        raise ValueError("SPLiT mirror ball must be square")
    half_vector = unit(DIRECTIONS + [0, 0, 1])
    half = image.shape[0] / 2
    return sample(image, (1 - half_vector[..., 1]) * half - .5,
                  (1 + half_vector[..., 0]) * half - .5)


def panorama(image, pano_to_camera):
    """Full equirectangular RGB, azimuth from -pi to pi and elevation north to south."""
    rotation = np.asarray(pano_to_camera, dtype=float)
    if (rotation.shape != (3, 3) or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5)
            or not np.isclose(np.linalg.det(rotation), 1, atol=1e-5)):
        raise ValueError("Panorama registration must be a proper rotation")
    az, el = angles(DIRECTIONS @ rotation)
    h, w = image.shape[:2]
    wrapped = np.concatenate([image[:, -1:], image, image[:, :1]], axis=1)
    return sample(wrapped, (0.5 - el / np.pi) * h - .5, (0.5 + az / (2 * np.pi)) * w + .5)
