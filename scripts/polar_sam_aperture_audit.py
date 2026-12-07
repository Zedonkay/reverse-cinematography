"""Compare apertures on the same captures, holding corneal pose and intrinsics fixed."""

from pathlib import Path
import sys

import numpy as np
import torch

from reverse_cinematography.io import read_json, write_json
from reverse_cinematography.optics import polygon_mask, reflect
from reverse_cinematography.sphere import angular, xyz
from scripts.cornea_pose_calibration import camera_rays
from scripts.eyenerf_native_resolution import ellipse_boundary, mask_overlap, visible_sam31
from scripts.polar_calibration_audit import STUDY, fold_lamp, lamp_table, upright
from scripts.polar_native_glint_audit import detect


@torch.inference_mode()
def apertures(geometry, takes):
    sys.path.insert(0, str(Path('work/real-data-pilot').resolve()))
    from split_sam31 import load_model, propose

    patcher, model = load_model()
    result = {}
    for person, view in geometry.items():
        image = upright(Path(takes[person]['path']) / view['ref'])
        intrinsics = np.asarray(view['K'])
        for side, eye in enumerate(view['eyes']):
            if eye['fit'] is None:
                continue
            box = eye['box']
            crop = np.asarray(image.crop(box))
            mask = np.zeros(crop.shape[:2], dtype=bool)
            mask[tuple(np.asarray(eye['pixels_yx']).T)] = True
            position = np.asarray(eye['position'])
            center = (intrinsics @ (position / position[2]))[:2] - box[:2]
            major = eye['fit']['radius_px']
            minor = major * np.cos(eye['tilt'])
            a, b = eye['minor']
            boundary = ellipse_boundary(center, [major, minor], np.arctan2(-a, b))
            proposal, _ = visible_sam31(crop, boundary, model, propose)
            result[person, side] = {'legacy': mask, 'sam31': proposal & polygon_mask(mask.shape, boundary)}
    return result


def summary(rows, names):
    shared = [row for row in rows if all(name in row['errors'] for name in names)]
    people = sorted({row['person'] for row in shared})
    return {'attempts': len(rows), 'common_glints': len(shared), 'people': people,
            **{name: {'valid_glints': sum(name in row['errors'] for row in rows),
                      'median_person_median_error_deg': float(np.median([np.median([row['errors'][name] for row in shared
                                                                                   if row['person'] == person])
                                                                         for person in people]))}
               for name in names}}


def main():
    root = STUDY / 'native-cornea'
    geo = read_json(STUDY / 'calibration-audit-replay' / 'geometry.json')
    takes = read_json(STUDY / 'paper-reproduction' / 'assets.json')['polar']['subjects']
    fits = {(row['person'], row['eye']): row for row in read_json(root / 'pose-calibration.json')['fits']
            if row['method'] == 'joint-8'}
    torch.set_num_threads(3)
    masks = apertures(geo, takes)
    known = [(lamp, xyz(*np.deg2rad([az, el]))) for lamp, az, el in lamp_table()
             if abs(az) <= 60 and -30 <= el <= 45 and not fold_lamp(lamp)]
    rows = []
    for person, view in geo.items():
        inverse = np.linalg.inv(view['K'])
        take = Path(takes[person]['path'])
        for lamp, target in known:
            image = np.asarray(upright(take / lamp), dtype=np.float32) / 255
            for side, eye in enumerate(view['eyes']):
                key = (person, side)
                if key not in masks or key not in fits:
                    continue
                fit = fits[key]
                x0, y0, x1, y1 = eye['box']
                crop = image[y0:y1, x0:x1]
                errors = {}
                for name, mask in masks[key].items():
                    selected = detect(crop, mask, 1)
                    if selected is None:
                        continue
                    ray = camera_rays((selected + [x0,y0])[None], inverse)
                    value, valid = reflect(ray, np.asarray(fit['limbus_center_mm']), np.asarray(fit['axis_opencv']))
                    if valid[0]:
                        errors[name] = float(angular(np.asarray(fit['rig_rotation']) @ value[0], target))
                rows.append({'person': person, 'eye': side, 'lamp': lamp, 'errors': errors})
    report = summary(rows, ('legacy', 'sam31'))
    report['median_mask_iou'] = float(np.median([mask_overlap(item['sam31'], item['legacy']) for item in masks.values()]))
    write_json(root / 'polar-sam-aperture.json', report)
    print(report)


if __name__ == '__main__':
    main()
