"""Audit corneal projection and camera-to-light-rig registration on POLAR."""

import argparse
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import sys

import cv2
import mediapipe as mp
import numpy as np
from PIL import Image
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
import torch

from reverse_cinematography.glints import strongest_glint
from reverse_cinematography.io import read_json, write_json
from reverse_cinematography.optics import DEFAULT_FIT, LIMBUS, ellipse, reflect
from reverse_cinematography.sphere import angular, unit, xyz
from scripts.polar_ray_inputs import locate


STUDY = Path('work/semester-project')
EYES = ((468, (33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7)),
        (473, (362, 398, 384, 385, 386, 387, 388, 466, 263, 249, 390, 373, 374, 380, 381, 382)))
FIT = dict(DEFAULT_FIT, min_radius_px=3., max_residual_px=1.5, max_tilt_deg=65.)


def camera_matrix(width, height, focal_widths=1.5):
    focal = focal_widths * width
    return np.array([[focal, 0, (width - 1) / 2], [0, focal, (height - 1) / 2], [0, 0, 1.]])


def upright(path):
    with Image.open(path) as image:
        return image.convert('RGB').transpose(Image.Transpose.ROTATE_270)


def limbus_geometry(take, mesh, segment):
    for name in ('000022.jpg', '000023.jpg', '000001.jpg', '000032.jpg'):
        found = locate(take / name, mesh)
        if found is not None:
            break
    else:
        raise ValueError(f'No reference face in {take}')
    box, old_eyes = found
    image = upright(take / name)
    width, height = image.size
    image_input = image.copy()
    image_input.thumbnail((1000, 1000), Image.Resampling.LANCZOS)
    points = np.array([[mark.x * width, mark.y * height]
                       for mark in mesh.process(np.asarray(image_input)).multi_face_landmarks[0].landmark])
    # Record the camera matrix that the previous benchmark implicitly assumed.
    old_matrix = camera_matrix(box[2] - box[0], box[3] - box[1])
    old_matrix[:2, 2] += box[:2]
    matrix = camera_matrix(width, height)
    geometry = []
    for (start, outline), old in zip(EYES, old_eyes, strict=True):
        x, y, radius = old
        center = np.array([x + box[0], y + box[1]])
        if np.linalg.norm(points[start] - center) > radius:
            raise ValueError(f'Iris order changed in {take}')
        half_size = max(12, int(np.ceil(3.5 * radius)))
        left, top = np.rint(center).astype(int) - half_size
        eye_box = (int(left), int(top), int(left + 2 * half_size), int(top + 2 * half_size))
        native = np.asarray(image.crop(eye_box))
        _labels, boundary = segment(native)
        boundary = boundary + [left, top]
        try:
            position, minor, tilt, statistics = ellipse(boundary, matrix, FIT)
            mean = boundary.mean(axis=0)
            if np.linalg.norm(mean - center) > .60 * radius or not .65 * radius < statistics['radius_px'] < 1.45 * radius:
                raise ValueError('Predicted limbus disagrees with reference iris landmarks')
        except ValueError:
            position = LIMBUS * matrix[0, 0] / radius * (np.linalg.inv(matrix) @ [*center, 1])
            minor, tilt, statistics = np.array([0., 1.]), 0., None
        old_position = LIMBUS * old_matrix[0, 0] / radius * (np.linalg.inv(old_matrix) @ [*center, 1])
        outline_points = points[list(outline)] - [left, top]
        visible = np.zeros(native.shape[:2], dtype=np.uint8)
        cv2.fillPoly(visible, [np.rint(outline_points).astype(np.int32)], 1)
        yy, xx = np.indices(visible.shape)
        distance = (xx + left - center[0])**2 + (yy + top - center[1])**2
        aperture = visible.astype(bool) & (distance <= (1.08 * radius)**2)
        geometry.append({'box': eye_box, 'aperture': aperture, 'radius_px': radius, 'position': position,
                         'minor': minor, 'tilt': tilt, 'fit': statistics, 'old_position': old_position})
    return image, name, old_matrix, matrix, geometry


def lamp_table():
    path = STUDY / 'paper-reproduction' / 'polar-light_157.txt'
    return [(name, int(az), int(el)) for name, _, el, az in map(str.split, path.read_text().splitlines())]


def fold_lamp(name):
    return sha256(f'polar-registration-v1/{name}'.encode()).digest()[0] % 2 == 0


def capture_observations(output):
    sys.path.insert(0, str(Path('work/real-data-pilot').resolve()))
    from split_limbus_models import load_ellseg

    segment = load_ellseg()
    takes = read_json(STUDY / 'paper-reproduction' / 'assets.json')['polar']['subjects']
    lamps = [(name, az, el) for name, az, el in lamp_table()
             if abs(az) <= 60 and -30 <= el <= 45]
    output.mkdir(parents=True, exist_ok=True)
    records, geometry = [], {}
    with torch.inference_mode(), mp.solutions.face_mesh.FaceMesh(static_image_mode=True, refine_landmarks=True,
                                                                 max_num_faces=1) as mesh:
        for person, row in sorted(takes.items()):
            take = Path(row['path'])
            image, reference, old_matrix, matrix, eyes = limbus_geometry(take, mesh, segment)
            geometry[person] = {'ref': reference, 'size': image.size, 'K': matrix.tolist(), 'K_old': old_matrix.tolist(),
                                'eyes': [{**{k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in eye.items()
                                             if k != 'aperture'}, 'pixels_yx': np.argwhere(eye['aperture']).tolist()}
                                         for eye in eyes]}
            for name, az, el in lamps:
                portrait = upright(take / name)
                for side, eye in enumerate(eyes):
                    crop = np.asarray(portrait.crop(eye['box']), dtype=np.float32) / 255
                    hit = strongest_glint(crop, eye['aperture'])
                    if hit is None:
                        continue
                    location, contrast = hit
                    x, y = np.rint(location).astype(int)
                    whiteness = float(crop[y, x].min())
                    if contrast < .035 or whiteness < .40:
                        continue
                    records.append({'person': person, 'eye': side, 'lamp': name, 'az': az, 'el': el,
                                    'calibration_lamp': fold_lamp(name), 'contrast': contrast,
                                    'pixel': (location + eye['box'][:2]).tolist()})
            print(person, len(records), 'glint detections so far', flush=True)
    write_json(output / 'geometry.json', geometry)
    write_json(output / 'glints.json', records)


def target(rows):
    return xyz(*np.deg2rad([[row['az'] for row in rows], [row['el'] for row in rows]]))


def trace(rows, geometry, mode, adjust=None):
    results = np.empty((len(rows), 3))
    validity = np.zeros(len(rows), dtype=bool)
    groups = defaultdict(list)
    for index, row in enumerate(rows):
        groups[row['person'], row['eye']].append(index)
    for (person, side), indices in groups.items():
        view = geometry[person]
        eye = view['eyes'][side]
        matrix = np.asarray(view['K_old' if mode == 'crop' else 'K'])
        position = np.asarray(eye['old_position' if mode == 'crop' else 'position'])
        axis = -unit(position)
        if mode == 'limbus':
            minor = np.asarray(eye['minor'])
            angle = eye['tilt']
            options = np.c_[np.stack((minor, -minor)) * np.sin(angle), np.full(2, -np.cos(angle))]
            axis = options[np.argmax(options @ axis)]
        if adjust is not None and (person, side) in adjust:
            axis = Rotation.from_rotvec(adjust[person, side]).apply(axis)
        pixels = np.asarray([rows[i]['pixel'] for i in indices])
        camera_rays = unit(np.c_[pixels, np.ones(len(pixels))] @ np.linalg.inv(matrix).T)
        values, valid = reflect(camera_rays, position, axis)
        results[indices] = values
        validity[indices] = valid
    return results, validity


def robust_rotation(directions, truth):
    weights = np.ones(len(directions))
    for _ in range(6):
        rotation, _ = Rotation.align_vectors(truth, directions, weights=weights)
        error = angular(rotation.apply(directions), truth)
        weights = 1 / (1 + (error / 8.)**2)
    return rotation


def evaluate(output):
    rows = read_json(output / 'glints.json')
    geo = read_json(output / 'geometry.json')
    roster = sorted(geo)
    people = np.array([row['person'] for row in rows])
    lamps = np.array([row['calibration_lamp'] for row in rows])
    truth = target(rows)
    base, fits, results = {}, [], []
    for mode in ('crop', 'limbus'):
        base[mode] = trace(rows, geo, mode)
    for fold in (roster[::2], roster[1::2]):
        test_people = np.isin(people, fold)
        train = ~test_people & lamps
        test = test_people & ~lamps
        predictions = {}
        for mode, (directions, valid) in base.items():
            accepted = train & valid
            rotation = robust_rotation(directions[accepted], truth[accepted])
            fits.append({'mode': mode, 'test_people': fold, 'calibration_glints': int(accepted.sum()),
                         'rotvec_deg': np.rad2deg(rotation.as_rotvec()).tolist()})
            predictions[mode] = (directions, valid)
            predictions[f'{mode}_rotation'] = (rotation.apply(directions), valid)
            if mode == 'crop':
                continue
            adjustments = {}
            for person in fold:
                for side in (0, 1):
                    calibration = [row for row in rows if row['person'] == person and row['eye'] == side
                                   and row['calibration_lamp']]
                    if len(calibration) < 5:
                        continue
                    expected = target(calibration)

                    def residual(delta):
                        trial, _ = trace(calibration, geo, mode, {(person, side): np.r_[delta, 0.]})
                        return np.r_[(rotation.apply(trial) - expected).ravel(), 3 * delta]

                    bound = np.deg2rad(15.)
                    fit = least_squares(residual, [0., 0.], bounds=(-bound, bound), loss='soft_l1', f_scale=.15)
                    adjustments[person, side] = np.r_[fit.x, 0.]
            directions, valid = trace(rows, geo, mode, adjustments)
            predictions['limbus_rotation_with_known_light_eye_fit'] = (rotation.apply(directions), valid)
        common = np.logical_and.reduce([valid for _, valid in predictions.values()]) & test
        for index in np.flatnonzero(test):
            results.append({**rows[index], 'shared': bool(common[index]),
                            'errors': {name: float(angular(direction[index], truth[index])) if valid[index] else None
                                       for name, (direction, valid) in predictions.items()}})
    shared = [row for row in results if row['shared']]
    report = {'test_glints': len(results), 'shared_glints': len(shared),
              'people': len({row['person'] for row in shared}), 'fits': fits, 'models': {},
              'limbus_successes': sum(eye['fit'] is not None for view in geo.values() for eye in view['eyes'])}
    for mode in shared[0]['errors']:
        errors = np.array([np.median([row['errors'][mode] for row in shared if row['person'] == name])
                           for name in sorted({row['person'] for row in shared})])
        report['models'][mode] = {'median_person_error': float(np.median(errors)),
                                  'mean_person_median_error': float(errors.mean()),
                                  'valid': sum(row['errors'][mode] is not None for row in results),
                                  'person_medians': errors.tolist()}
    write_json(output / 'report.json', report)
    write_json(output / 'test-glints.json', results)
    print(report, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    if not (args.output / 'glints.json').is_file():
        capture_observations(args.output)
    evaluate(args.output)


if __name__ == '__main__':
    main()
