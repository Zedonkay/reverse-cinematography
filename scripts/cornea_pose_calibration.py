"""Evaluate geometry refinement with independently reserved lamp observations."""

import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from reverse_cinematography.io import read_json, write_json
from reverse_cinematography.optics import reflect
from reverse_cinematography.sphere import angular, unit
from scripts.polar_calibration_audit import STUDY, robust_rotation, target, trace


def pose_seeds(eye):
    position = np.asarray(eye['position'])
    minor = np.asarray(eye['minor'])
    tilt = eye['tilt']
    options = np.c_[np.stack((minor, -minor)) * np.sin(tilt), np.full(2, -np.cos(tilt))]
    return position, options[np.argsort(options @ -unit(position))[::-1]]


def camera_rays(pixels, inverse):
    return unit(np.c_[pixels, np.ones(len(pixels))] @ inverse.T)


def spread_indices(directions, count):
    """Choose a fixed number of diverse known lamps, independent of image error."""
    first = int(np.argmax(directions[:, 2]))
    selected = [first]
    closest = 1 - directions @ directions[first]
    for _ in range(1, min(count, len(directions))):
        closest[selected] = -np.inf
        next_index = int(np.argmax(closest))
        selected.append(next_index)
        closest = np.minimum(closest, 1 - directions @ directions[next_index])
    return selected


def refine_pose(pixels, directions, intrinsics, eye, registration, mode):
    """Fit eye position and optical axis while keeping camera intrinsics fixed."""
    inverse = np.linalg.inv(intrinsics)
    rays = camera_rays(pixels, inverse)
    position, axes = pose_seeds(eye)
    center = (intrinsics @ (position / position[2]))[:2]

    def geometry(offset, axis):
        if mode == 'tilt-only':
            moved = position
        else:
            moved = (inverse @ np.r_[center + offset[2:4], 1.]) * position[2] * np.exp(offset[4])
        orientation = Rotation.from_rotvec(np.r_[offset[:2], 0.]).apply(axis)
        return moved, orientation

    # The first two parameters are eye pitch/yaw in radians; translation is
    # specified in native pixels and depth as a log scale of the ellipse estimate.
    sigma = np.array([.22, .22, 1.2, 1.2, .08])
    limits = np.array([np.deg2rad(22.), np.deg2rad(22.), 2.5, 2.5, .18])
    if mode == 'tilt-only':
        sigma, limits = sigma[:2], limits[:2]
    candidates = []
    for axis in axes:
        def residual(offset):
            prediction, valid = reflect(rays, *geometry(offset, axis))
            delta = registration.apply(prediction) - directions
            return np.r_[delta.ravel(), (~valid) * .12, .08 * offset / sigma]

        fit = least_squares(residual, np.zeros(len(limits)), bounds=(-limits, limits),
                            loss='soft_l1', f_scale=.07, max_nfev=150)
        candidates.append((fit.cost, geometry(fit.x, axis), fit.x))
    _, fitted, offset = min(candidates, key=lambda candidate: candidate[0])
    return fitted, offset.tolist()


def score(rows, geometry):
    people = np.array([row['person'] for row in rows])
    eyes = np.array([row['eye'] for row in rows])
    is_cal = np.array([row['calibration_lamp'] for row in rows])
    expected = target(rows)
    pixels = np.asarray([row['pixel'] for row in rows])
    roster = sorted(geometry)
    errors, fits = {}, []
    base_rays = {mode: trace(rows, geometry, mode) for mode in ('crop', 'limbus')}
    for holdout in (roster[::2], roster[1::2]):
        subject_in_test = np.isin(people, holdout)
        train = ~subject_in_test & is_cal
        registrations = {}
        for mode, (rays, valid) in base_rays.items():
            registration = robust_rotation(rays[train & valid], expected[train & valid])
            registrations[mode] = registration
            test = subject_in_test & ~is_cal & valid
            result = errors.setdefault(f'{mode}-rig-rotation', np.full(len(rows), np.nan))
            result[test] = angular(registration.apply(rays[test]), expected[test])
        registration = registrations['limbus']
        for person in holdout:
            view = geometry[person]
            intrinsics = np.asarray(view['K'])
            for side, eye in enumerate(view['eyes']):
                group = (people == person) & (eyes == side)
                test_rows = np.flatnonzero(group & ~is_cal)
                eligible = np.flatnonzero(group & is_cal)
                configs = [('tilt-only', None), ('joint', 4), ('joint', 8), ('joint', None)]
                for mode, budget in configs:
                    name = f'{mode}-{budget or "all"}'
                    result = errors.setdefault(name, np.full(len(rows), np.nan))
                    if len(eligible) < max(4, budget or 4):
                        continue
                    chosen = eligible if budget is None else eligible[spread_indices(expected[eligible], budget)]
                    pose, offset = refine_pose(pixels[chosen], expected[chosen], intrinsics, eye, registration, mode)
                    prediction, valid = reflect(camera_rays(pixels[test_rows], np.linalg.inv(intrinsics)), *pose)
                    accepted = test_rows[valid]
                    result[accepted] = angular(registration.apply(prediction[valid]), expected[accepted])
                    fits.append({'person': person, 'eye': side, 'method': name, 'offset': offset,
                                 'limbus_center_mm': pose[0].tolist(), 'axis_opencv': pose[1].tolist(),
                                 'rig_rotation': registration.as_matrix().tolist(),
                                 'calibration_lamps': [rows[i]['lamp'] for i in chosen]})
    common = np.logical_and.reduce([np.isfinite(values) for values in errors.values()])
    common_people = sorted(set(people[common]))
    counts = {name: int(np.isfinite(values).sum()) for name, values in errors.items()}
    matched = {name: [float(np.median(values[common & (people == person)])) for person in common_people]
               for name, values in errors.items()}
    return {'held_out_glints': int((~is_cal).sum()), 'common_glints': int(common.sum()), 'people': common_people,
            'methods': {name: {'valid_glints': counts[name], 'person_medians_deg': values,
                               'median_deg': float(np.median(values))} for name, values in matched.items()},
            'fits': fits}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=STUDY / 'calibration-audit-replay')
    parser.add_argument('--output', type=Path, default=STUDY / 'native-cornea' / 'pose-calibration.json')
    args = parser.parse_args()
    report = score(read_json(args.source / 'glints.json'), read_json(args.source / 'geometry.json'))
    write_json(args.output, report)
    print(report['common_glints'], {name: row['median_deg'] for name, row in report['methods'].items()})


if __name__ == '__main__':
    main()
