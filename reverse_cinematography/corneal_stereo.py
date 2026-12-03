"""Image formation and two-eye geometry in Nishino and Nayar (IJCV 2006)."""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import uniform_filter
from scipy.sparse import csr_matrix

from .optics import CURVATURE, LIMBUS_DEPTH, P, trace_reflection
from .sphere import AXES, unit


@dataclass(frozen=True)
class View:
    """Visible camera pixels, surface intersections, and outgoing scene rays."""

    center: np.ndarray
    outward: np.ndarray
    pixels: np.ndarray
    points: np.ndarray
    directions: np.ndarray
    indices: np.ndarray


def trace(pixels, intrinsics, center, outward):
    pixels = np.asarray(pixels, dtype=float)
    camera = unit(np.c_[pixels, np.ones(len(pixels))] @ np.linalg.inv(intrinsics).T)
    directions, points, valid = trace_reflection(camera, center, outward, front_hemisphere=False)
    return View(np.asarray(center), np.asarray(outward), pixels[valid], points[valid],
                directions[valid] * AXES, np.flatnonzero(valid))


def stereo_frame(left, right):
    """Right-handed basis with horizontal limbus baseline and forward toward camera."""
    middle = (left.center + right.center) / 2
    if np.linalg.norm(right.center - left.center) < 1e-8:
        raise ValueError("Stereo requires two distinct limbus centers")
    horizontal = unit(right.center - left.center)
    vertical = np.cross(-middle, horizontal)
    if np.linalg.norm(vertical) < 1e-8:
        raise ValueError("Stereo baseline points at the camera")
    vertical = unit(vertical)
    return middle, np.stack([horizontal, vertical, np.cross(horizontal, vertical)])


def spherical_coordinates(rays):
    x, y, z = unit(rays).T
    return np.c_[np.arctan2(x, z), np.arcsin(np.clip(y, -1, 1))]


def epipolar_coordinates(view, frame):
    """A raster resampling of Eq. 20, with one row per epipolar plane."""
    _, basis = frame
    direction = view.directions @ basis.T
    spoke = (view.points - view.center) @ basis.T
    meridian = np.arctan2(spoke[:, 1], spoke[:, 2])
    meridian = (meridian + np.pi / 2) % np.pi - np.pi / 2
    horizontal = np.arctan2(direction[:, 0], np.hypot(direction[:, 1], direction[:, 2]))
    return np.c_[horizontal, meridian]


def central_coordinates(view, frame, depth_mm=np.inf):
    """Common pinhole stereo warp with a fixed plane and limbus-center viewpoints."""
    middle, basis = frame
    rays = view.directions @ basis.T
    if np.isfinite(depth_mm):
        origin = (view.center - middle) @ basis.T
        distance = np.divide(depth_mm - origin[2], rays[:, 2],
                             out=np.full(len(rays), np.nan), where=rays[:, 2] > 1e-9)
        rays = origin + rays * distance[:, None]
    x, y, z = rays.T
    return np.c_[np.where(z > 0, np.arctan2(x, z), np.nan),
                 np.where(z > 0, np.arctan2(y, z), np.nan)]


def gaze_coordinates(view):
    """Perspective coordinates of the paper's gaze-centered retinal view."""
    horizontal = unit(np.cross([0, -1, 0], view.outward))
    vertical = np.cross(view.outward, horizontal)
    rays = view.directions @ np.stack([horizontal, vertical, view.outward]).T
    x, y, z = rays.T
    return np.c_[np.where(z > 0, np.arctan2(x, z), np.nan),
                 np.where(z > 0, np.arctan2(y, z), np.nan)]


def raster_weights(coordinates, shape, extent, *, wrap=False):
    """Bilinear splat of native samples with normalized weights and measured support."""
    height, width = shape
    x_limit, y_limit = extent
    abscissa, ordinate = np.asarray(coordinates).T
    valid = (abs(abscissa) <= x_limit) & (abs(ordinate) <= y_limit)
    sample = np.flatnonzero(valid)
    x = (abscissa[valid] / x_limit + 1) * width / 2 - .5
    y = (1 - ordinate[valid] / y_limit) * height / 2 - .5
    col = np.floor(x).astype(int)
    row = np.floor(y).astype(int)
    pixels, sources, weights = [], [], []
    for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1)):
        columns = (col + dx) % width if wrap else col + dx
        rows = row + dy
        keep = (rows >= 0) & (rows < height) & (columns >= 0) & (columns < width)
        weight = (1 - abs(x - col - dx)) * (1 - abs(y - row - dy))
        pixels.append((rows * width + columns)[keep])
        sources.append(sample[keep])
        weights.append(weight[keep])
    matrix = csr_matrix((np.concatenate(weights).astype(np.float32),
                         (np.concatenate(pixels), np.concatenate(sources))),
                        shape=(height * width, len(coordinates)))
    mass = np.asarray(matrix.sum(axis=1)).ravel()
    normalizer = np.divide(1, mass, out=np.zeros_like(mass), where=mass > 1e-6)
    return matrix.multiply(normalizer[:, None]).tocsr(), (mass > 1e-6).reshape(shape)


def paper_curve(anchor, left_center, other_center, other_outward, intrinsics, samples=256):
    """Project the two branches of Eqs. 20–21 into the other cornea."""
    baseline = other_center - left_center
    plane_normal = np.cross(baseline, anchor - left_center)
    size = np.linalg.norm(plane_normal)
    if size < 1e-10:
        return np.full((2, samples, 2), np.nan)
    plane_normal /= size
    inward = -other_outward
    parallel = plane_normal - (plane_normal @ inward) * inward
    length = np.linalg.norm(parallel)
    if length < 1e-10:
        return np.full((2, samples, 2), np.nan)
    horizontal = parallel / length
    vertical = np.cross(inward, horizontal)
    height = np.linspace(0, LIMBUS_DEPTH, samples)
    radius_sq = 2 * CURVATURE * height - P * height**2
    offset = -(height - LIMBUS_DEPTH) * (plane_normal @ inward) / length
    residual = radius_sq - offset**2
    base = other_center + (height - LIMBUS_DEPTH)[:, None] * inward + offset[:, None] * horizontal
    delta = np.sqrt(np.maximum(residual, 0))[:, None] * vertical
    surface = np.stack([base + delta, base - delta])
    apex = other_center - LIMBUS_DEPTH * inward
    normal = surface - apex + ((P - 1) * height - CURVATURE)[None, :, None] * inward
    visible = (residual >= -1e-10) & (np.sum(normal * surface, axis=-1) < 0) & (surface[..., 2] > 0)
    projection = surface @ intrinsics.T
    return np.where(visible[..., None], projection[..., :2] / projection[..., 2:], np.nan)


def triangulate(left_points, left_dirs, right_points, right_dirs):
    """Closest points on noncentral reflected rays, in original camera millimeters."""
    a, b = unit(left_dirs), unit(right_dirs)
    delta = right_points - left_points
    cosine = np.sum(a * b, axis=-1)
    denominator = 1 - cosine**2
    q = np.sum(a * delta, axis=-1)
    r = np.sum(b * delta, axis=-1)
    usable = denominator > 1e-10
    t = np.divide(q - cosine * r, denominator, out=np.full_like(q, np.nan), where=usable)
    s = np.divide(cosine * q - r, denominator, out=np.full_like(q, np.nan), where=usable)
    p, g = left_points + t[..., None] * a, right_points + s[..., None] * b
    return (p + g) / 2, np.linalg.norm(p - g, axis=-1), np.stack([t, s], axis=-1)


def correspond(left, right, left_mask, right_mask, max_shift):
    """Match within Eq. 20 rows using local zero-mean normalized luminance."""
    left = np.asarray(left, dtype=np.float32)
    right = np.asarray(right, dtype=np.float32)
    width = left.shape[-1]
    max_shift = min(max_shift, width - 1)
    # Filter along only the local image patch. Leading dimensions are batches.
    window = (1,) * (left.ndim - 2) + (3, 5)

    def cost(reference, candidate, valid):
        mass = uniform_filter(valid.astype(np.float32), window, mode="constant")
        mean_a = uniform_filter(reference * valid, window, mode="constant")
        mean_b = uniform_filter(candidate * valid, window, mode="constant")
        denom = np.maximum(mass, 1e-6)
        var_a = uniform_filter(reference**2 * valid, window, mode="constant") - mean_a**2 / denom
        var_b = uniform_filter(candidate**2 * valid, window, mode="constant") - mean_b**2 / denom
        covariance = (uniform_filter(reference * candidate * valid, window, mode="constant")
                      - mean_a * mean_b / denom)
        measured = valid & (mass >= .6) & (var_a > 1e-9) & (var_b > 1e-9)
        return np.where(measured, covariance / np.sqrt(np.maximum(var_a * var_b, 1e-18)), -np.inf)

    shifts = np.arange(-max_shift, max_shift + 1, dtype=np.int16)
    best = np.full_like(left, -np.inf)
    second = np.full_like(left, -np.inf)
    match = np.zeros(left.shape, dtype=np.int16)
    columns = np.arange(width)
    for shift in shifts:
        candidates = columns + shift
        clipped = np.clip(candidates, 0, width - 1)
        valid = left_mask & right_mask[..., clipped] & (candidates == clipped)
        corr = cost(left, right[..., clipped], valid)
        improve = corr > best
        second = np.where(improve, best, np.maximum(second, corr))
        best = np.where(improve, corr, best)
        match = np.where(improve, shift, match)
    confidence = np.zeros_like(best)
    np.subtract(best, second, out=confidence, where=np.isfinite(best) & np.isfinite(second))
    valid = (best > .4) & (confidence > .07)
    return np.where(valid, match, 0), np.where(valid, confidence, 0), valid
