"""Train the three frozen inputs with a global lamp sector excluded from fitting."""

import argparse
from pathlib import Path
from time import sleep

import numpy as np
import torch

from reverse_cinematography.io import file_hash, read_json, signature, workspace_lock, write_json
from scripts import faceolat_full, faceolat_lighting as lighting
from scripts.faceolat_compute import gpu_lane
from scripts.faceolat_control_repeats import link
from scripts.faceolat_lighting_report import identity, person_effect
from scripts.faceolat_raw_control import read_plan


def holdout(data, sector_start=0):
    # Fix the sector from the lexicographically first primary training take, without test outcomes.
    canonical = min(data.rows[i]['take'] for i in data.indices['base'])
    rows = [data.rows[i] for i in data.groups[canonical]]
    azimuth = {row['lamp']: np.degrees(np.arctan2(row['actual'][0], row['actual'][2])) for row in rows}
    withheld = {lamp for lamp, degrees in azimuth.items() if sector_start <= degrees < sector_start + 90}
    if not withheld or len(withheld) == len(azimuth):
        raise ValueError('The protocol needs both withheld and retained measured lamps')
    return canonical, withheld


def selection(data, withheld):
    keep = np.asarray([row['lamp'] not in withheld for row in data.rows])
    for name in ('base', 'adaptation', 'val'):
        data.indices[name] = data.indices[name][keep[data.indices[name]]]
    primary = np.asarray([row['primary'] for row in data.rows])
    data.indices['test'] = data.indices['test'][primary[data.indices['test']]]


def score(output, paths, withheld):
    rows = read_json(paths['portrait'])
    row_ids = [identity(row) for row in rows]
    errors = {'portrait': np.asarray([row['error_deg'] for row in rows])}
    for label in ('raw', 'corneal'):
        scores = read_json(paths[label])
        if [identity(row) for row in scores] != row_ids:
            raise ValueError('Lamp-sector arms do not share identical primary-camera rows')
        errors[label] = np.asarray([row['error_deg'] for row in scores])
    novel = np.asarray([row['lamp'] in withheld for row in rows])
    results = {}
    for name, mask in (('held_out_lamps', novel), ('seen_lamps', ~novel)):
        results[name] = {
            'examples': int(mask.sum()),
            'median_error_deg': {label: float(np.median(values[mask])) for label, values in errors.items()},
            'corneal_over_raw': person_effect(rows, errors['raw'] - errors['corneal'], mask),
            'corneal_over_portrait': person_effect(rows, errors['portrait'] - errors['corneal'], mask),
            'raw_over_portrait': person_effect(rows, errors['portrait'] - errors['raw'], mask),
        }
    write_json(output / 'lamp-holdout-results.json', results)


def run(output, raw, angular, sector_start):
    reference = faceolat_full.RUN
    data = read_plan(reference, output)
    canonical, withheld = holdout(data, sector_start)
    plan = output / 'training-plan'
    spec = {
        'source': read_json(data.plan / 'provenance.json')['signature'], 'code': file_hash(__file__),
        'reference_training_take': canonical, 'azimuth_deg': [sector_start, sector_start + 90],
        'withheld_lamps': sorted(withheld), 'selection': 'exclude this sector from training and validation',
    }
    protocol = {'signature': signature(spec), 'inputs': spec}
    provenance = plan / 'provenance.json'
    if provenance.exists() and read_json(provenance) != protocol:
        raise ValueError('Lamp holdout plan changed; use a fresh directory')
    write_json(provenance, protocol)
    original = read_json(reference / 'direct' / 'runs' / 'frozen' / 'combined' / 'protocol.json')
    paths = {}
    for label, source, mode in (('portrait', raw, 'portrait'), ('raw', raw, 'combined'),
                                ('corneal', angular, 'combined')):
        root = output / label
        data = read_plan(reference, root)
        data.plan = plan
        selection(data, withheld)
        link(root / 'direct' / 'features', source / 'direct' / 'features')
        print(f'Starting lamp holdout, {label}, {len(withheld)} test lamps', flush=True)
        with gpu_lane():
            lighting.train(data, 'frozen', mode, original['micro'])
        paths[label] = root / 'direct' / 'runs' / 'frozen' / mode / 'scores.json'
    score(output, paths, withheld)


def run_shuffle(output, features, sector_start):
    reference = faceolat_full.RUN
    root = output / 'shuffled'
    data = read_plan(reference, root)
    canonical, withheld = holdout(data, sector_start)
    data.plan = output / 'training-plan'
    saved = read_json(data.plan / 'provenance.json')['inputs']
    if saved['reference_training_take'] != canonical or saved['withheld_lamps'] != sorted(withheld):
        raise ValueError('The shuffle must use the original lamp-sector plan')
    selection(data, withheld)
    data.groups = {name: ids for name, ids in data.groups.items() if data.rows[ids[0]]['primary']}
    link(root / 'direct' / 'features', features)
    original = read_json(reference / 'direct' / 'runs' / 'frozen' / 'combined' / 'protocol.json')
    print(f'Starting lamp holdout, shuffled, {len(withheld)} test lamps', flush=True)
    with gpu_lane():
        lighting.train(data, 'frozen', 'combined', original['micro'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw', required=True, type=Path)
    parser.add_argument('--angular-cache', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--sector-start', type=int, choices=(-90, 0), default=0)
    parser.add_argument('--start-after', type=Path, help='Run when the specified prior GPU run has scored')
    parser.add_argument('--shuffle-features', type=Path, help='Add a shuffle arm to an existing sector plan')
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('high')
    with workspace_lock(args.output):
        while args.start_after is not None and not args.start_after.is_file():
            sleep(20)
        if args.shuffle_features is None:
            run(args.output, args.raw, args.angular_cache, args.sector_start)
        else:
            run_shuffle(args.output, args.shuffle_features, args.sector_start)


if __name__ == '__main__':
    main()
