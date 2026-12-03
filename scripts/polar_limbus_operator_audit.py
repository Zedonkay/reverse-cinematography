"""Test the Nishino–Nayar limbus operator on the C12 reference images."""

from pathlib import Path
import shutil

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.optimize import minimize

from reverse_cinematography.io import read_json, write_json
from reverse_cinematography.optics import ellipse
from scripts.polar_calibration_audit import FIT, STUDY, evaluate, upright


def limbus_samples(parameters, angles):
    x, y, a, b, rotation = parameters
    cos, sin = np.cos(rotation), np.sin(rotation)
    sample = np.stack((a * np.cos(angles), b * np.sin(angles)), axis=-1)
    return sample @ [[cos, sin], [-sin, cos]] + [x, y]


def radial_edge(image, initial, visible):
    """Approximate Eq. 3 with centered differences of elliptical arc integrals."""
    circle = np.arange(128) * (2 * np.pi / 128)
    seed = limbus_samples(initial, circle)
    inward = initial[:2] + .86 * (seed - initial[:2])
    # The eyelids obscure the top and bottom. Fix the valid arcs before the search.
    is_visible = map_coordinates(visible.astype(float), inward[:, ::-1].T, order=1) >= .75
    keep = is_visible & (abs(seed[:, 1] - initial[1]) <= .54 * initial[3])
    if keep.sum() < 12:
        return initial, int(keep.sum())
    arc = circle[keep]
    smooth = gaussian_filter(image, .8)

    def integral(parameters):
        locations = limbus_samples(parameters, arc)
        value = map_coordinates(smooth, locations[:, ::-1].T, order=1, mode='nearest')
        a, b = parameters[2:4]
        ds = np.hypot(a * np.sin(arc), b * np.cos(arc))
        return np.sum(value * ds)

    delta_a, delta_b = np.eye(5)[2:4] * .45

    def score(parameters):
        derivatives = [integral(parameters + delta) - integral(parameters - delta) for delta in (delta_a, delta_b)]
        return -abs(sum(derivatives))

    radius = np.array([1.75, 1.75, 2., 2., np.deg2rad(20)])
    bounds = np.column_stack([initial - radius, initial + radius])
    result = minimize(score, initial, method='Nelder-Mead', bounds=bounds,
                      options={'xatol': 1e-3, 'maxiter': 500})
    return result.x, int(keep.sum())


def compare_geometry(baseline, radial):
    paired = []
    geometry = [read_json(directory / 'geometry.json') for directory in (baseline, radial)]
    for directory in (baseline, radial):
        rows = read_json(directory / 'test-glints.json')
        paired.append({(row['person'], row['eye'], row['lamp']): row['errors'] for row in rows if row['shared']})
    keys = sorted(paired[0].keys() & paired[1].keys())
    subjects = [[key for key in keys if key[0] == person] for person in sorted({key[0] for key in keys})]
    result = {'shared': len(keys), 'methods': {}}
    for label, values in zip(('ellseg', 'radial_operator'), paired, strict=True):
        result['methods'][label] = {name: float(np.median([np.median([values[key][name] for key in subset])
                                                         for subset in subjects])) for name in values[keys[0]]}
    tilts = [abs(base['tilt'] - new['tilt']) for person in geometry[0]
             for base, new in zip(geometry[0][person]['eyes'], geometry[1][person]['eyes'], strict=True)]
    result['median_absolute_tilt_change_deg'] = float(np.rad2deg(np.median(tilts)))
    write_json(radial / 'matched-comparison.json', result)


def main():
    previous = STUDY / 'calibration-audit-replay'
    output = STUDY / 'calibration-radial-operator'
    output.mkdir(parents=True, exist_ok=True)
    geo = read_json(previous / 'geometry.json')
    takes = read_json(STUDY / 'paper-reproduction' / 'assets.json')['polar']['subjects']
    explored = {}
    for person, view in geo.items():
        frame = upright(Path(takes[person]['path']) / view['ref'])
        matrix = np.asarray(view['K'])
        explored[person] = []
        for eye in view['eyes']:
            if eye['fit'] is None:
                continue
            box = eye['box']
            eye_image = np.asarray(frame.crop(box).convert('L'), dtype=float) / 255
            visible = np.zeros(eye_image.shape, dtype=bool)
            visible[tuple(np.asarray(eye['pixels_yx']).T)] = True
            position = np.asarray(eye['position'])
            center = (matrix @ (position / position[2]))[:2] - box[:2]
            major, minor = eye['fit']['radius_px'], eye['minor']
            initial = np.r_[center, major, major * np.cos(eye['tilt']), np.arctan2(-minor[0], minor[1])]
            fitted, points = radial_edge(eye_image, initial, visible)
            if points >= 12:
                polygon = limbus_samples(fitted, np.arange(128) * (2 * np.pi / 128)) + box[:2]
                position, minor, tilt, stats = ellipse(polygon, matrix, FIT)
                eye.update(position=position.tolist(), minor=minor.tolist(), tilt=tilt, fit=stats)
            explored[person].append({'arc_points': points, 'initial': initial.tolist(), 'radial': fitted.tolist()})
    write_json(output / 'geometry.json', geo)
    write_json(output / 'operator.json', explored)
    shutil.copyfile(previous / 'glints.json', output / 'glints.json')
    evaluate(output)
    compare_geometry(previous, output)


if __name__ == '__main__':
    main()
