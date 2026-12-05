"""Publish scored FaceOLAT control histories without capture identifiers or weights."""

import argparse
from dataclasses import dataclass
import gzip
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

from build_archive import DATA, ROOT, manifest, write


RELEASE = DATA / 'faceolat/training-full'
LEDGER = RELEASE / 'ablation-runs.json'
REFERENCE = RELEASE / 'direct/scores.json.gz'
ROW_FIELDS = ('camera', 'primary', 'confirmation', 'lamp', 'local', 'actual')
PROTOCOL_FIELDS = ('task', 'mode', 'regime', 'batch', 'micro', 'checkpoint', 'phases', 'plan', 'code')
HISTORY_FIELDS = ('phase', 'epoch', 'val_sh_mse', 'microbatch', 'seconds')
REPORT_FIELDS = ('task', 'people', 'test_examples', 'median_primary_error_deg', 'median_by_camera_deg', 'unresolved')


@dataclass(frozen=True)
class Run:
    name: str
    directory: str
    seed: int
    package: str
    score_keys: tuple[str, ...]
    primary_only: bool = False

    @property
    def score_source(self):
        return {'file': f'{self.package}.json.gz', 'keys': list(self.score_keys)}


def runs():
    arms = {'portrait': 'portrait', 'raw': 'raw_fusion', 'corneal': 'corneal_fusion'}
    yield Run('matched-camera-space', 'faceolat-raw-control', 607, 'raw-camera-control', ('raw_fusion_error_deg',))
    for seed in (608, 609):
        for local, arm in arms.items():
            yield Run(f'seed-{seed}/{arm}', f'faceolat-rebuttal-repeats/seed-{seed}/{local}', seed,
                      'representation-seeds', ('seeds', str(seed), 'scores_deg', arm))
    yield Run('seed-607/portrait-replay', 'faceolat-rebuttal-portrait-replay', 607, 'representation-seeds',
              ('portrait_replay', 'scores_deg'))
    for sector, directory, package in (
            ('positive', 'faceolat-rebuttal-lamp-sector', 'camera-lamp-sector-holdout'),
            ('negative', 'faceolat-rebuttal-negative-sector', 'camera-lamp-negative-sector-holdout')):
        for local, arm in arms.items():
            yield Run(f'{sector}-sector/{arm}', f'{directory}/{local}', 607, package, ('scores_deg', arm), True)
    yield Run('positive-sector/shuffled', 'faceolat-rebuttal-lamp-sector/shuffled', 607,
              'camera-lamp-sector-holdout', ('shuffle', 'scores_deg'), True)
    yield Run('seed-607/shuffled', 'faceolat-rebuttal-shuffle', 607, 'angular-shuffle-control',
              ('shuffled_fusion_error_deg',), True)
    yield Run('seed-608/shuffled', 'faceolat-rebuttal-shuffle-608', 608, 'angular-shuffle-control',
              ('seed_608', 'scores_deg'), True)
    yield Run('seed-607/constant-aperture', 'faceolat-rebuttal-mask', 607, 'angular-mask-control',
              ('mask_error_deg',), True)


def take_fields(record, fields):
    return {key: record[key] for key in fields}


def score_values(package, run):
    for key in run.score_keys:
        package = package[key]
    return package


def test_statistics(rows, values):
    cameras = sorted({row['camera'] for row in rows})
    paired = list(zip(rows, values, strict=True))
    return {
        'people': len({row['person'] for row in rows}),
        'test_examples': len(rows),
        'median_primary_error_deg': median(value for row, value in paired if row['primary']),
        'median_by_camera_deg': {camera: median(value for row, value in paired if row['camera'] == camera)
                                 for camera in cameras},
    }


def export(work, shuffle_root):
    reference = REFERENCE.read_bytes()
    digest = sha256(reference).hexdigest()
    all_rows = json.loads(gzip.decompress(reference))['rows']
    primary_rows = [row for row in all_rows if row['primary']]
    packages = {}
    records = {}
    for run in runs():
        directory = shuffle_root if run.name == 'seed-607/shuffled' else work / run.directory
        mode = 'portrait' if run.name.endswith(('/portrait', '/portrait-replay')) else 'combined'
        root = directory / 'direct/runs/frozen' / mode
        if run.package not in packages:
            package_path = RELEASE / run.score_source['file']
            packages[run.package] = json.loads(gzip.decompress(package_path.read_bytes()))
        package = packages[run.package]
        if package['reference_sha256'] != digest:
            raise ValueError(f'{run.name} uses a different held-out score reference')
        values = score_values(package, run)
        expected = primary_rows if run.primary_only else all_rows
        local = json.loads((root / 'scores.json').read_text())
        if (len(expected) != len(local)
                or any(take_fields(a, ROW_FIELDS) != take_fields(b, ROW_FIELDS) for a, b in zip(expected, local))
                or [row['error_deg'] for row in local] != values):
            raise ValueError(f'{run.name} does not match the archived held-out rows and errors')

        protocol = json.loads((root / 'protocol.json').read_text())
        if protocol.get('seed', 607) != run.seed:
            raise ValueError(f'{run.name} does not match its declared seed')
        history = [take_fields(row, HISTORY_FIELDS) for row in json.loads((root / 'history.json').read_text())]
        report = take_fields(json.loads((root / 'test-report.json').read_text()), REPORT_FIELDS)
        best = min(history, key=lambda row: row['val_sh_mse'])
        records[run.name] = {
            'seed': run.seed, 'primary_only': run.primary_only, 'scores': run.score_source,
            'protocol': take_fields(protocol, PROTOCOL_FIELDS), 'validation_history': history,
            'selected_epoch': best['epoch'], 'test_report': report,
        }
    write(LEDGER, {'reference_sha256': digest, 'runs': records})
    manifest()
    print(f'Archived {len(records)} scored control runs in {LEDGER.relative_to(ROOT)}.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, default=ROOT / 'work')
    parser.add_argument('--shuffle-root', type=Path, required=True,
                        help='Seed 607 shuffle workspace containing direct/runs/frozen/combined')
    args = parser.parse_args()
    export(args.work, args.shuffle_root)
