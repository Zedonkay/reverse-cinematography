"""Spherical source metrics on one shared evaluation hemisphere."""

from functools import lru_cache

import numpy as np
from scipy.ndimage import label, maximum_filter
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree

from .sphere import AREA, DIRECTIONS, RGB, SHAPE, angular, unit

DEFAULT_METRICS = {"smoothing_deg": 3., "peak_prominence": .10, "match_deg": 15.,
                   "min_source_fraction": .03, "min_width_directions": 4}


@lru_cache(maxsize=8)
def smoother(degrees):
    dirs = DIRECTIONS.reshape(-1, 3)
    radius = 2 * np.sin(np.radians(degrees * 3) / 2)
    neighborhoods = cKDTree(dirs).query_ball_point(dirs, radius)
    rows = np.repeat(np.arange(len(dirs)), [len(indices) for indices in neighborhoods])
    cols = np.concatenate(neighborhoods)
    angle = angular(dirs[rows], dirs[cols])
    values = np.exp(-.5 * (angle / degrees)**2) * AREA.ravel()[cols]
    values /= np.bincount(rows, weights=values)[rows]
    return csr_matrix((values, (rows, cols)), shape=(len(dirs), len(dirs)))


def luminance(image, sigma, valid=None):
    field = image @ RGB
    if sigma <= 0:
        return field if valid is None else np.where(valid, field, 0)
    operator = smoother(sigma)
    if valid is None:
        return (operator @ field.ravel()).reshape(SHAPE)
    cover = (operator @ valid.ravel()).reshape(SHAPE)
    estimate = (operator @ (field * valid).ravel()).reshape(SHAPE)
    return np.divide(estimate, cover, out=np.zeros_like(estimate), where=cover > 0) * valid


def component_center(field, region):
    return unit(np.sum(DIRECTIONS[region] * (field * AREA)[region, None], axis=0))


def half_peak_component(field):
    index = np.unravel_index(field.argmax(), SHAPE)
    components, _ = label(field >= .5 * field[index])
    return components == components[index]


def peak_region(field, valid=None):
    known = field if valid is None else field[valid]
    if not known.size or known.max() <= 0 or np.ptp(known) <= known.max() * 1e-6:
        return None, 0.
    region = half_peak_component(field)
    diameter = np.degrees(2 * np.arccos(np.clip(1 - AREA[region].sum() / (2 * np.pi), -1, 1)))
    return component_center(field, region), float(diameter)


def peaks(field, prominence, valid=None):
    supported = np.ones(SHAPE, bool) if valid is None else valid
    base = field[supported]
    amplitude = np.ptp(base) if base.size else 0
    if amplitude <= (base.max() if base.size else 0) * 1e-6:
        return np.empty((0, 3))
    threshold = prominence * base.max()
    maxima = supported & (field == maximum_filter(np.where(supported, field, -np.inf), size=3)) & (field - base.min() >= threshold)
    plateaus, count = label(maxima, structure=np.ones((3, 3)))
    centers = []
    indices = np.arange(field.size).reshape(SHAPE)
    for k in range(1, count + 1):
        region = plateaus == k
        index = tuple(np.argwhere(region)[0])
        height = field[index]
        above, _ = label(supported & (field > height - threshold), structure=np.ones((3, 3)))
        higher = (field > height) | (maxima & ~region & (field == height) & (indices < indices[index]))
        if np.any((above == above[index]) & higher):
            continue
        centers.append(component_center(field, region))
    return np.asarray(centers).reshape(-1, 3)


def match(predicted, truth, tolerance):
    if not len(predicted) or not len(truth):
        return []
    distances = angular(np.asarray(predicted)[:, None], np.asarray(truth)[None])
    n, m = distances.shape
    dummy = (min(n, m) + 1) * (tolerance + 1)
    costs = np.concatenate([np.where(distances <= tolerance, distances, 2 * dummy),
                            np.full((n, n), dummy)], axis=1)
    rows, cols = linear_sum_assignment(costs)
    return [(int(i), int(j), float(distances[i, j])) for i, j in zip(rows, cols) if j < m]


def scores(image, target, sources, config, visibility, geometry_only=False):
    mask = visibility if geometry_only else None
    output = luminance(image, config["smoothing_deg"], mask)
    reference = luminance(target, config["smoothing_deg"])
    total_energy = sum(item["energy"] for item in sources)
    result = {}
    if len(sources) == 1 or not sources:
        truth, width = peak_region(reference)
        pred, predicted_width = peak_region(output, mask)
        if truth is not None:
            result["direction_deg"] = float(angular(pred, truth)) if pred is not None else 180.
            result["reference_visible"] = bool(visibility.flat[np.argmax(DIRECTIONS.reshape(-1, 3) @ truth)])
            result["degenerate"] = pred is None
            if sources:
                region = half_peak_component(reference)
                occupied = np.count_nonzero(region & ((target @ RGB) > 0))
            if (sources and min(sources[0].get("directions", 0), occupied)
                    >= config["min_width_directions"]):
                result["width_deg"] = abs(width - predicted_width)
                result["reference_width_deg"] = width
    if len(sources) > 1:
        wanted = [item for item in sources if item["energy"] / total_energy >= config["min_source_fraction"]]
        predicted = peaks(output, config["peak_prominence"], mask)
        found = match(predicted, [item["direction"] for item in wanted], config["match_deg"])
        result.update(
            weighted_recall=sum(wanted[j]["energy"] for _, j, _ in found) / total_energy,
            recall=len(found) / len(wanted) if wanted else 0.,
            precision=len(found) / len(predicted) if len(predicted) else None,
            detections=len(predicted), matches=len(found),
            matched_angle_deg=float(np.mean([angle for _, _, angle in found])) if found else None,
            secondary_ratio=sorted((item["energy"] for item in sources), reverse=True)[1] /
            max(item["energy"] for item in sources),
            minimum_separation_deg=float(min(angular(a["direction"], b["direction"])
                                            for i, a in enumerate(sources) for b in sources[i + 1:])),
        )
    return result
