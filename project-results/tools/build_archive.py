"""Collect scored evidence, model outputs, and local-only media into the project archive."""

import argparse
from collections import Counter
from datetime import datetime
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re
import secrets
from shutil import copy2, copytree
import sys
import subprocess
from zoneinfo import ZoneInfo

from catalog import HISTORICAL

OUT = Path(__file__).resolve().parents[1]
ROOT = OUT.parent
W = ROOT / 'work'
F = W / 'faceolat'
P = W / 'semester-project'
EXT = P / 'native-cornea/experiment/becominglit-faceolat-transfer'
R = W / 'scientific-report'
FILM = W / 'film-stills'
DEMO = FILM / 'faceolat-demo'
GEO = W / 'corneal-geometry-study'
ARCH = Path('/data/ishayu/datasets')
COHORTS = {'training-v1': ('direct', 'mixed'), 'training-full': ('direct', 'mixed'),
           'training-hdr': ('direction', 'hdr')}
FROZEN = ['portrait', 'eyes', 'combined', 'simple-eyes', 'simple-combined', 'epipolar-eyes',
          'epipolar-combined', 'matched-eyes', 'matched-combined']
SCORE_FIELDS = ['error_deg', 'brightest_direction_error_deg', 'log_map_mae', 'log_probe_mae',
                'log_energy_error', 'native_log_map_mae']
METADATA = ['take', 'person', 'camera', 'primary', 'confirmation', 'lamp', 'local', 'draw', 'ratio',
            'actual', 'panorama', 'catalog', 'environment', 'yaw', 'pair', 'fov_index',
            'max_fov_sphere_fraction', 'native_sphere_fraction', 'represented_energy']
CREDENTIAL = re.compile(r'(secret|password|credential|bearer|access_token|signed_url|api_key)', re.I)
LOCAL = OUT / 'local'
FIG = OUT / 'data/figure_inputs'
DATA = OUT / 'data'
TAKE = re.compile(r'^([0-9]{3})-(Cam[0-9]{2})-ID[0-9]+$')


def read(p):
    return json.loads(Path(p).read_text())


def write(p, data, compact=False):
    p.parent.mkdir(parents=True, exist_ok=True)
    serial = json.dumps(data, indent=None if compact else 2,
                        separators=(',', ':') if compact else None, allow_nan=False) + '\n'
    temp = p.with_name(p.name + '.tmp')
    if p.suffix == '.gz':
        temp.write_bytes(gzip.compress(serial.encode(), compresslevel=6, mtime=0))
    else:
        temp.write_text(serial)
    temp.replace(p)


def plain(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(text)
    temp.replace(path)


def salted_labels(names, prefix, salt):
    return {name: prefix + sha256(salt + prefix.encode() + name.encode()).hexdigest()[:7].upper()
            for name in names}


def clean(value, people=None):
    """Preserve numeric records and strip host-specific paths."""
    if isinstance(value, dict):
        return {clean(k, people): clean(v, people) for k, v in value.items() if not CREDENTIAL.search(k)}
    if isinstance(value, list):
        return [clean(x, people) for x in value]
    if isinstance(value, str):
        if people:
            if value in people:
                return people[value]
            if match := TAKE.fullmatch(value):
                return people[match[1]] + '-' + match[2]
        value = value.replace(str(ROOT) + '/', '')
        value = value.replace(str(ARCH) + '/', 'datasets/')
        value = re.sub(r'/home/[^/\s]+/', 'local-user/', value)
        if value.startswith(('/tmp/', '/mnt/')):
            value = 'local-workspace/' + Path(value).name
        return value
    if isinstance(value, float) and (not -float('inf') < value < float('inf')):
        return None
    return value


def preserve_result(source, target, *, people=None, compression_threshold=512_000, archive=OUT):
    result = clean(read(source), people)
    if source.stat().st_size > compression_threshold:
        target = target.with_suffix(target.suffix + '.gz')
    write(target, result, compact=target.suffix == '.gz')
    return str(target.relative_to(archive))


def faceolat(people, *, source_root=F, archive=OUT, include_standalone_eyes=False):
    run_index = []
    data_root = archive/'data'
    standalone = ['portrait', 'eyes', 'combined'] if include_standalone_eyes else ['portrait', 'combined']
    for cohort, tasks in COHORTS.items():
        src = source_root / cohort
        dest = data_root / 'faceolat' / cohort
        if not include_standalone_eyes:
            for name in ('matrix.json', 'complete.json', 'paired-lighting-gains.json', 'paired-comparisons.json'):
                if (src / name).is_file():
                    preserve_result(src / name, dest / name, people=people, archive=archive)
        for task in tasks:
            source = src / 'runs' / task if cohort == 'training-hdr' else src / task / 'runs'
            out = dest / task
            score_records = {}
            row_metadata = None
            for regime, arms in [('frozen', FROZEN), ('scratch', standalone)]:
                for arm in arms:
                    folder = source / regime / arm
                    run = out / 'runs' / regime / arm
                    status = (folder / 'test-report.json').is_file()
                    entry = {'cohort': cohort, 'task': task, 'regime': regime, 'arm': arm,
                             'status': 'scored' if status else 'training'}
                    for artifact in ['protocol.json', 'history.json', 'test-report.json']:
                        path = folder / artifact
                        if path.is_file():
                            key = artifact.removesuffix('.json').replace('-', '_')
                            entry[key] = preserve_result(path, run / artifact, people=people, archive=archive)
                            if artifact == 'history.json':
                                entry['saved_epochs'] = len(read(path))
                    run_index.append(entry)
                    if not status:
                        continue
                    raw = read(folder / 'scores.json')
                    shared = clean([{k: row[k] for k in METADATA if k in row} for row in raw], people)
                    if row_metadata is None:
                        row_metadata = shared
                    elif shared != row_metadata:
                        raise ValueError(f'Row mismatch for {cohort}/{task}/{regime}/{arm}')
                    metrics = [k for k in SCORE_FIELDS if k in raw[0]]
                    score_records[f'{regime}/{arm}'] = {k: [row[k] for row in raw] for k in metrics}
            write(out / 'scores.json.gz', {'rows': row_metadata, 'scores_by_arm': score_records}, compact=True)
    planned = sum(map(len, COHORTS.values())) * (len(FROZEN) + len(standalone))
    if len(run_index) != planned:
        raise ValueError(f'Expected {planned} planned FaceOLAT runs')
    write(data_root / 'faceolat/run-index.json', run_index)
    return run_index


def external():
    source = read(EXT / 'paired-transfer.json')
    labels = {p: f'T{i:02d}' for i, p in enumerate(sorted({
        row['person'] for row in source['exposures']}), start=1)}
    expos = []
    for number, row in enumerate(source['exposures'], start=1):
        fields = ['lamp', 'truth_vector', 'truth_az_el_deg', 'native_samples', 'quality', 'models']
        expos.append({'exposure': number, 'person': labels[row['person']],
                      **{k: row[k] for k in fields}})
    shared = {'primary': source['primary'], 'sample_definition': source['sample_definition'],
              'calibration': source['calibration'], 'summary': clean(source['summary'], labels),
              'exposures': expos}
    write(DATA / 'becominglit/paired-transfer.json', shared)
    write(FIG / 'becominglit.json', shared)


def historical():
    catalog = []
    for category, patterns in HISTORICAL.items():
        seen = set()
        for pattern in patterns:
            dataset = pattern.startswith('@data/')
            directory = ARCH if dataset else ROOT
            relative = pattern.removeprefix('@data/')
            found = [f for f in sorted(directory.glob(relative)) if f.is_file()]
            if not found:
                catalog.append({'study': category, 'source_pattern': pattern, 'status': 'missing'})
            for source in found:
                key = source.relative_to(directory)
                if source in seen:
                    continue
                seen.add(source)
                origin = 'datasets' if dataset else 'workspace'
                out = DATA / 'experiments' / category / origin / key
                saved = preserve_result(source, out)
                catalog.append({'study': category, 'source': str(key), 'file': saved, 'status': 'archived'})
    gaze = read(W / 'gaze-target-data/gazefollow-test-report.json')
    gaze_path = DATA / 'experiments/auxiliary-and-implementation/gazefollow-metrics.json'
    write(gaze_path, {k: gaze[k] for k in ('frames', 'people', 'results')})
    catalog.append({'study': 'auxiliary-and-implementation', 'source': 'GazeFollow test report (summary)',
                    'file': str(gaze_path.relative_to(OUT)), 'status': 'archived'})
    write(DATA / 'experiments/catalog.json', catalog)


def figure_inputs():
    write(FIG / 'camera-and-people.json', read(DATA / 'faceolat/training-full/paired-lighting-gains.json'))
    write(FIG / 'matched-scores.json', read(DATA / 'faceolat/training-hdr/paired-comparisons.json'))
    curves = {f'{task}/{regime}/{arm}': read(DATA / f'faceolat/training-hdr/{task}/runs/{regime}/{arm}/history.json')
              for task in ('direction', 'hdr') for regime in ('frozen', 'scratch')
              for arm in ('portrait', 'eyes', 'combined')
              if (DATA / f'faceolat/training-hdr/{task}/runs/{regime}/{arm}/history.json').is_file()}
    write(FIG / 'training.json', curves)
    weak = read(W / 'corneal-paper-scale/reports/weak-fill-seed-0.json')
    write(FIG / 'weak-fill.json', weak)
    polar = read(P / 'polar-resolution/summary.json')
    eye = read(P / 'native-cornea/experiment/eyenerf/native-resolution.json')
    write(FIG / 'sampling.json', {'polar': polar['summary'], 'eyenerf': eye['summary']})
    stereo = read(W / 'corneal-stereo-study/measured-correspondence.json')
    write(FIG / 'stereo.json', stereo)
    cap = read(W / 'corneal-stereo-study/eyenerf/captures.json')
    write(FIG / 'eyenerf-stereo-coverage.json', clean(cap))


def native_maps():
    import numpy as np

    hdrs = {}
    source = F / 'training-hdr/runs/hdr/frozen'
    for arm in ('portrait', 'eyes', 'combined', 'epipolar-combined'):
        path = source / arm / 'held-out-example.npz'
        with np.load(path) as a:
            values = {k: a[k].tolist() for k in ('estimate', 'fov', 'native_fov')}
        hdrs[arm] = values
    write(FIG / 'held-out-model-radiance.json.gz', hdrs, compact=True)
    depth = W / 'corneal-depth-ambiguity/dataset/test'
    case = {name: np.load(depth / f'{name}.npy', mmap_mode='r')[:2].tolist()
            for name in ['rgb', 'depth_mm', 'surface_id']}
    case['test_row_indices'] = [0, 1]
    write(FIG / 'depth-ambiguity-test-pair.json.gz', case, compact=True)


def manifest():
    records = []
    for path in sorted(OUT.rglob('*')):
        rel = path.relative_to(OUT)
        if (not path.is_file() or 'local' in rel.parts or '__pycache__' in rel.parts
                or rel.as_posix() == 'data/files.json'
                or rel.parts[0] not in ('figures', 'demos', 'data', 'report', 'eyenerf')):
            continue
        records.append({'file': str(rel), 'bytes': path.stat().st_size, 'sha256': sha256(path.read_bytes()).hexdigest()})
    write(DATA / 'files.json', records)


def local_media():
    copytree(FILM, LOCAL / 'work/film-stills', dirs_exist_ok=True, ignore=lambda _, names: {
        n for n in names if n in ('__pycache__',) or n.endswith(('.lock', '.pyc'))})
    for source in [F / 'training-hdr/matrix.json', GEO / 'geometry-holdout-example.png']:
        if source.is_file():
            dest = LOCAL / source.relative_to(ROOT)
            dest.parent.mkdir(parents=True, exist_ok=True)
            copy2(source, dest)
    copies = {
        'work/scientific-report/corneal-imaging-scientific-report.pdf': R / 'corneal-imaging-scientific-report.pdf',
        'work/scientific-report/corneal-imaging-scientific-report.docx': R / 'corneal-imaging-scientific-report.docx',
        'work/scientific-report/siggraph/corneal-imaging-siggraph-report.pdf': R / 'siggraph/corneal-imaging-siggraph-report.pdf',
        'work/scientific-report/corneal-imaging-siggraph-source.zip': R / 'corneal-imaging-siggraph-source.zip',
        'optics/polar-catchlight-sweep.mp4': P / 'talk-assets/polar-catchlight-sweep.mp4',
        'optics/polar-horizontal-sweep.png': W / 'polar-pilot/glint-check/horizontal-sweep.png',
        'optics/two-lamp-check.png': P / 'native-cornea/experiment/becominglit-two-lamp/two-lamp-check.png',
        'transfer/qualified-exposures.jpg': EXT / 'qualified-exposures.jpg',
        'transfer/qualification.json': EXT / 'qualification.json',
        'transfer/paired-transfer.json': EXT / 'paired-transfer.json',
        'figure-inputs/full-beam-index.json': F / 'training-hdr/examples/coverage.json',
        'figures/eyenerf-recovered-stereo.png': W / 'corneal-stereo-study/eyenerf/recovered-stereo-example.png',
        'figures/catadioptric-rays.png': P / 'talk-assets/catadioptric-rays.png',
        'figures/depth-ambiguity-original.png': W / 'corneal-depth-ambiguity/paired-depth-example.png',
    }
    for name, source in copies.items():
        if source.is_file():
            dest = LOCAL / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            copy2(source, dest)
    copytree(R / 'source/figures', LOCAL / 'figures', dirs_exist_ok=True)
    for arm in ('portrait', 'combined', 'epipolar-combined'):
        source = F / 'training-hdr/runs/hdr/frozen' / arm / 'held-out-example.npz'
        dest = LOCAL / 'figure-inputs' / f'matched-hdr-{arm}.npz'
        copy2(source, dest)


def build():
    from demo_assets import shareable_output

    parser = argparse.ArgumentParser()
    parser.add_argument('--local', action='store_true', help='Also snapshot full media and reports in the ignored local folder.')
    args = parser.parse_args()
    LOCAL.mkdir(exist_ok=True)
    salt_path = LOCAL / 'subject-label-key'
    if not salt_path.exists():
        salt_path.write_bytes(secrets.token_bytes(32))
        salt_path.chmod(0o600)
    names = read(F / 'training-hdr/examples/coverage.json')['split']
    people = salted_labels(names, 'F', salt_path.read_bytes())
    runs = faceolat(people)
    external()
    historical()
    figure_inputs()
    native_maps()
    demos = shareable_output()
    if args.local:
        local_media()
    durations = Counter(i['cohort'] for i in runs if i['status'] == 'scored')
    write(DATA / 'status.json', {
        'snapshot_time': datetime.now(ZoneInfo('America/New_York')).isoformat(timespec='minutes'),
        'lighting_runs': {'planned': len(runs), 'scored': sum(durations.values()), 'by_cohort': dict(durations)},
        'pending': [i for i in runs if i['status'] != 'scored'],
        'demos': demos,
    })
    subprocess.run([sys.executable, str(OUT / 'figures/reproduce.py')], check=True)
    subprocess.run([sys.executable, str(OUT / 'figures/report_figures.py')], check=True)
    manifest()
    print('Archived', sum(durations.values()), 'of', len(runs), 'FaceOLAT scores and', demos)


if __name__ == '__main__':
    build()
