"""Summarize matched lighting gains across people, camera views and ambient strength."""

import argparse
from collections import defaultdict
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
from scipy.spatial import cKDTree

from reverse_cinematography.glints import strongest_glint
from reverse_cinematography.io import read_json, write_json
from reverse_cinematography.sphere import AXES, angular, unit
from scripts.faceolat_basis import GAMMA, OFFICIAL, ROOT, key
from scripts.faceolat_lighting import EXPERIMENT, people_split


def identity(row):
    return tuple(row.get(k) for k in ('take', 'local', 'person', 'lamp', 'environment', 'draw'))


def person_effect(rows, difference, mask):
    groups = defaultdict(list)
    for row, value, keep in zip(rows, difference, mask, strict=True):
        if keep:
            groups[row['person']].append(float(value))
    if not groups:
        return None
    people = {p: float(np.median(values)) for p, values in groups.items()}
    effect = np.asarray(list(people.values()))
    rng = np.random.default_rng(4492)
    interval = np.quantile(rng.choice(effect, (6000, len(effect)), replace=True).mean(1), [.025, .975])
    return {'examples': sum(map(len, groups.values())), 'people': len(people),
            'mean_person_median_gain_deg': float(effect.mean()), 'person_bootstrap_95_deg': interval.tolist(),
            'person_median_gain_deg': people}


def coverage(rows, root):
    """Return how many eye apertures contain a ray within 12 degrees of the lamp."""
    grouped = defaultdict(list)
    for k, row in enumerate(rows):
        grouped[row['take']].append(k)
    hits = np.zeros(len(rows), dtype=int)
    boundary = 2 * np.sin(np.deg2rad(12)/2)
    for take, indices in grouped.items():
        targets = np.asarray([rows[i]['actual'] for i in indices])
        for side in (0, 1):
            with np.load(root/'bases'/take/f'eye-{side}-native.npz') as data:
                tree = cKDTree(data['rays'] * AXES)
            hits[indices] += (tree.query(targets)[0] <= boundary)
    return hits


def camera_offsets(rows, snapshot):
    primary = {row['subject']: row['camera'] for row in snapshot if row['primary']}
    result = {}
    for person in {r['person'] for r in rows}:
        xml = ET.parse(OFFICIAL/'calibration/cameras'/f'{person}.xml').getroot()
        axes = {e.attrib['label']: unit(np.fromstring(e.findtext('transform'), sep=' ').reshape(4, 4)[:3, 2])
                for e in xml.findall('.//camera') if e.findtext('transform')}
        for camera in {r['camera'] for r in rows if r['person'] == person}:
            result[person, camera] = float(angular(axes[primary[person]], axes[camera]))
    return np.asarray([result[r['person'], r['camera']] for r in rows])


def summarize(experiment, data, *, output=None):
    result = {}
    for task in ('direct', 'mixed'):
        runs = experiment/task/'runs'
        for regime in ('frozen', 'scratch'):
            primary = runs/regime/'portrait'/'scores.json'
            if not primary.is_file():
                continue
            rows = read_json(primary)
            baseline = np.asarray([r['error_deg'] for r in rows])
            nominal = np.asarray([r['primary'] for r in rows])
            visibility = coverage(rows, data)
            predicates = {'primary': nominal, 'separate_camera': ~nominal}
            predicates.update({f'camera_{cam}': np.asarray([r['camera'] == cam for r in rows])
                               for cam in sorted({r['camera'] for r in rows})})
            if any(r.get('confirmation') for r in rows):
                fresh = np.asarray([r.get('confirmation', False) for r in rows])
                angles = camera_offsets(rows, read_json(data/'first-cohort.json'))
                predicates.update(view_shift_0_to_10=angles < 10, view_shift_10_to_30=(angles >= 10)&(angles < 30),
                                  view_shift_30_plus=angles >= 30)
                predicates.update({f'new_people_{k}': mask & fresh for k, mask in list(predicates.items())})
                predicates['original_test_people_primary'] = nominal & ~fresh
            predicates.update({f'primary_eye_support_{k}': nominal & (visibility == k) for k in (0, 1, 2)})
            if task == 'mixed':
                ratio = np.asarray([r['ratio'] for r in rows])
                predicates.update(weak=nominal & (ratio < 1), medium=nominal & (ratio >= 1) & (ratio < 2),
                                  strong=nominal & (ratio >= 2))
            arms = {}
            for path in sorted((runs/regime).glob('*/scores.json')):
                if path == primary:
                    continue
                other = read_json(path)
                if [identity(r) for r in other] != [identity(r) for r in rows]:
                    raise ValueError(f'Score rows do not match the portrait baseline: {path}')
                gain = baseline - np.asarray([r['error_deg'] for r in other])
                arms[path.parent.name] = {name: person_effect(rows, gain, mask) for name, mask in predicates.items()}
            result[f'{task}/{regime}'] = arms
    write_json(output or experiment/'paired-lighting-gains.json', result)


def glint_observations(path):
    with np.load(path) as eye:
        xy, rgb, directions = (eye[k] for k in ('pixels', 'rgb', 'rays'))
    xy = xy - xy.min(axis=0)
    x, y = xy.T
    mask = np.zeros((y.max()+1, x.max()+1), bool)
    mask[y, x] = True
    field = np.zeros((*mask.shape, 3), dtype=np.float32)
    lookup = cKDTree(xy)
    result = []
    for sample in rgb:
        field[y, x] = (sample.astype(np.float32)/255)**GAMMA
        peak = strongest_glint(field, mask)
        result.append((directions[lookup.query(peak[0])[1]]*AXES, peak[1]) if peak is not None else None)
    return result


def glint_baseline(experiment, data):
    snapshot = read_json(data/'first-cohort.json')
    split = people_split(snapshot)
    outputs = []
    for row in snapshot:
        if split.get(row['subject']) != 'test':
            continue
        name = key(row)
        take = data/'bases'/name
        if not (take/'provenance.json').is_file():
            continue
        lamps = read_json(take/'take.json')['lamps']
        true = np.load(take/'directions.npy')
        views = [glint_observations(take/f'eye-{i}-native.npz') for i in (0, 1)]
        for lamp, target, left, right in zip(lamps, true, *views, strict=True):
            valid = [item for item in (left, right) if item is not None]
            best = max(valid, key=lambda value: value[1])[0] if valid else None
            total = sum((ray*score for ray, score in valid), start=np.zeros(3))
            outputs.append({'person': row['subject'], 'take': name, 'camera': row['camera'], 'primary': row['primary'],
                            'lamp': lamp, 'eyes_with_peak': len(valid),
                            'strongest_error_deg': float(angular(best, target)) if best is not None else None,
                            'two_eye_weighted_error_deg': float(angular(unit(total), target)) if np.linalg.norm(total) > 1e-8 else None})
    summary = {}
    for label, rows in (('primary', [r for r in outputs if r['primary']]), ('extra', [r for r in outputs if not r['primary']])):
        errors = [r['strongest_error_deg'] for r in rows if r['strongest_error_deg'] is not None]
        if rows:
            summary[label] = {'count': len(rows), 'accepted': len(errors), 'acceptance_rate': len(errors)/len(rows),
                              'median_accepted_error_deg': float(np.median(errors)) if errors else None}
    write_json(experiment/'glint-baseline.json', {'summary': summary, 'rows': outputs})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment', type=Path, default=EXPERIMENT)
    parser.add_argument('--data', type=Path, default=ROOT)
    parser.add_argument('--glints', action='store_true')
    args = parser.parse_args()
    if args.glints:
        glint_baseline(args.experiment, args.data)
    else:
        summarize(args.experiment, args.data)


if __name__ == '__main__':
    main()
