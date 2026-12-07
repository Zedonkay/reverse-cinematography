"""Sparse corneal reflection measurements and an optional directional correction."""

import numpy as np
from scipy.ndimage import binary_erosion, gaussian_filter

from .optics import DEFAULT_FIT, ellipse, gaze_axis, reflect
from .sphere import RGB, angular, unit


MIN_CONTRAST = .012
PERTURBATIONS = 24
LIMBUS_NOISE_PX = .6
GLINT_NOISE_PX = .5
MIN_VALID_FRACTION = .75
MAX_EYE_DISAGREEMENT_DEG = 16
MAX_FACE_DISTANCE_DEG = 45


def strongest_glint(image, aperture):
    """Find a subpixel maximum of compact positive contrast inside the cornea."""
    if image.shape != (*aperture.shape, 3) or aperture.ndim != 2:
        raise ValueError("Expected a native RGB eye crop and matching aperture")
    if not np.any(aperture):
        return None
    interior = binary_erosion(aperture)
    if not np.any(interior):
        return None
    field = image @ RGB

    def smooth(sigma):
        weight = gaussian_filter(aperture.astype(np.float32), sigma)
        return gaussian_filter(field * aperture, sigma) / np.maximum(weight, 1e-6)

    contrast = smooth(.65) - smooth(2.4)
    row, col = np.unravel_index(np.where(interior, contrast, -np.inf).argmax(), aperture.shape)
    height = float(contrast[row, col])
    if height < MIN_CONTRAST:
        return None
    y, x = np.ogrid[:aperture.shape[0], :aperture.shape[1]]
    weights = np.maximum(contrast - .5 * height, 0) * interior * ((y - row)**2 + (x - col)**2 <= 4)
    center = np.array([(weights * x).sum(), (weights * y).sum()]) / weights.sum()
    return center, height


def pixel_ray(pixel, intrinsics_inverse, center, axis):
    camera_ray = unit(intrinsics_inverse @ np.r_[pixel, 1.])
    directions, valid = reflect(camera_ray[None, :], center, axis)
    return directions[0] if valid[0] else None


def measure_glint(image, aperture, box, limbus, intrinsics, outward, seed):
    """Trace a highlight and replay pixel/limbus perturbations for sensitivity."""
    found = strongest_glint(image, aperture)
    if found is None:
        return {"status": "no compact highlight"}
    location, contrast = found
    offset = np.array(box[:2])
    location = location + offset
    points = np.asarray(limbus) + offset
    inv = np.linalg.inv(intrinsics)
    center, _, _, _ = ellipse(points, intrinsics, DEFAULT_FIT)
    direction = pixel_ray(location, inv, center, outward)
    report = {"pixel": location.tolist(), "contrast": contrast}
    if direction is None:
        return {**report, "status": "outside traced front hemisphere"}

    rng = np.random.default_rng(seed)
    perturbations = []
    for _ in range(PERTURBATIONS):
        try:
            fitted, minor, tilt, _ = ellipse(points + rng.normal(0, LIMBUS_NOISE_PX, points.shape),
                                            intrinsics, DEFAULT_FIT)
            axis = gaze_axis(fitted, minor, tilt, {"gaze_xy": outward[:2]}, DEFAULT_FIT)
        except ValueError:
            continue
        ray = pixel_ray(location + rng.normal(0, GLINT_NOISE_PX, 2), inv, fitted, axis)
        if ray is not None:
            perturbations.append(ray)
    fraction = len(perturbations) / PERTURBATIONS
    report.update(direction=direction.tolist(), perturbed_valid_fraction=fraction)
    if fraction < MIN_VALID_FRACTION:
        return {**report, "status": "unstable ray support"}
    spread = np.percentile(angular(np.asarray(perturbations), direction), 90)
    return {**report, "status": "measured", "spread_deg": float(spread)}


def eye_direction(eyes, maximum_spread, require_pair):
    """Use a single stable reading or consensus between two stable readings."""
    stable = [eye for eye in eyes if eye["status"] == "measured" and eye["spread_deg"] <= maximum_spread]
    if not stable or (require_pair and len(stable) < 2):
        return None, "too few stable eye rays"
    directions = np.asarray([eye["direction"] for eye in stable])
    if len(directions) == 2 and angular(*directions) > MAX_EYE_DISAGREEMENT_DEG:
        return None, "eyes disagree"
    return unit(directions.sum(axis=0)), "accepted"


def correct_direction(face, eyes, maximum_spread, require_pair, weight):
    """Blend unit directions after the eye-specific and facial consistency gates."""
    if weight == 0:
        return face, "face-only rule"
    direction, status = eye_direction(eyes, maximum_spread, require_pair)
    if direction is None:
        return face, status
    if angular(face, direction) > MAX_FACE_DISTANCE_DEG:
        return face, "eyes and face disagree"
    return unit((1 - weight) * face + weight * direction), "accepted"
