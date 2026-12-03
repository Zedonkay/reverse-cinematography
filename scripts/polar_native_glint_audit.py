"""Hold optics fixed and measure how reducing POLAR pixels affects lamp recovery."""

from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from reverse_cinematography.glints import strongest_glint
from reverse_cinematography.io import linear_to_srgb, read_json, srgb_to_linear, write_json
from reverse_cinematography.optics import reflect
from reverse_cinematography.sphere import angular
from scripts.cornea_pose_calibration import camera_rays
from scripts.polar_calibration_audit import STUDY, target, upright


FACTORS = (1, 2, 4)


def detect(crop, mask, factor):
    h, w = mask.shape
    if factor > 1:
        size = (round(w / factor), round(h / factor))
        crop = linear_to_srgb(cv2.resize(srgb_to_linear(crop), size, interpolation=cv2.INTER_AREA))
        mask = cv2.resize(mask.astype(np.float32), size, interpolation=cv2.INTER_AREA) >= .6
    observation = strongest_glint(crop, mask)
    if observation is None:
        return None
    point, contrast = observation
    x, y = np.rint(point).astype(int)
    if contrast < .035 or crop[y, x].min() < .40:
        return None
    return (point + .5) * np.array([w, h]) / crop.shape[1::-1] - .5


def score(rows, errors):
    available = np.isfinite(errors)
    common = available.all(axis=0)
    subjects = np.array([row['person'] for row in rows])

    def person_median(error, mask):
        return (float(np.median([np.median(error[mask & (subjects == person)]) for person in np.unique(subjects[mask])]))
                if mask.any() else None)

    summary = {}
    for factor, error, accepted in zip(FACTORS, errors, available, strict=True):
        matched = accepted & available[0]
        summary[str(factor)] = {'valid_glints': int(accepted.sum()), 'common_median_deg': person_median(error, common),
                                'matched_with_native': int(matched.sum()),
                                'factor_median_matched_deg': person_median(error, matched),
                                'native_median_matched_deg': person_median(errors[0], matched)}
    return summary, int(common.sum())


def main():
    calibration = STUDY / 'calibration-audit-replay'
    root = STUDY / 'native-cornea'
    geo = read_json(calibration / 'geometry.json')
    takes = read_json(STUDY / 'paper-reproduction' / 'assets.json')['polar']['subjects']
    fits = {(row['person'], row['eye']): row for row in read_json(root / 'pose-calibration.json')['fits']
            if row['method'] == 'joint-8'}
    rows = [row for row in read_json(calibration / 'glints.json') if not row['calibration_lamp']]
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[row['person'], row['lamp']].append(i)
    directions = target(rows)
    errors = np.full((len(FACTORS), len(rows)), np.nan)
    for (person, lamp), indices in groups.items():
        image = np.asarray(upright(Path(takes[person]['path']) / lamp), dtype=np.float32) / 255
        view = geo[person]
        inverse = np.linalg.inv(view['K'])
        for i in indices:
            side = rows[i]['eye']
            fit = fits.get((person, side))
            if fit is None:
                continue
            eye = view['eyes'][side]
            x0, y0, x1, y1 = eye['box']
            crop = image[y0:y1, x0:x1]
            mask = np.zeros(crop.shape[:2], dtype=bool)
            mask[tuple(np.asarray(eye['pixels_yx']).T)] = True
            for j, factor in enumerate(FACTORS):
                point = detect(crop, mask, factor)
                if point is None:
                    continue
                ray = camera_rays(np.array([point + [x0, y0]]), inverse)
                prediction, valid = reflect(ray, np.asarray(fit['limbus_center_mm']), np.asarray(fit['axis_opencv']))
                if valid[0]:
                    errors[j, i] = angular(np.asarray(fit['rig_rotation']) @ prediction[0], directions[i])
    summary, common = score(rows, errors)
    report = {'opportunities_with_native_detection': len(rows), 'common_valid_glints': common,
              'calibration': 'joint-8 on reserved native-resolution lamps; fixed across scales', 'summary': summary}
    write_json(root / 'polar-resolution.json', report)
    print(report)


if __name__ == '__main__':
    main()
