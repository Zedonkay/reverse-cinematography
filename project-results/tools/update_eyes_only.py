"""Promote the verified eyes-only supplement into the full portable archive."""

import argparse
from collections import Counter
from datetime import datetime
from hashlib import sha256
from pathlib import Path
from shutil import copy2
from statistics import mean
from zoneinfo import ZoneInfo

from build_archive import OUT, manifest, read, write

INPUTS = ('portrait', 'eyes', 'combined')
REGIMES = ('frozen', 'scratch')
HDR_METRICS = (
    ('brightest_direction_error_deg', 'HDR peak (degrees)', 2),
    ('log_map_mae', 'HDR log RGB MAE', 4),
    ('log_probe_mae', 'HDR log probe MAE', 4),
    ('log_energy_error', 'HDR log energy error', 4),
    ('native_log_map_mae', 'HDR native-support log RGB MAE', 4),
)


def checked_files(supplement):
    listed = {}
    for record in read(supplement/'data/files.json'):
        relative = Path(record['file'])
        path = supplement/relative
        if relative.is_absolute() or '..' in relative.parts or path.is_symlink() or not path.is_file():
            raise ValueError(f'Invalid supplement path: {relative}')
        if path.stat().st_size != record['bytes'] or sha256(path.read_bytes()).hexdigest() != record['sha256']:
            raise ValueError(f'Supplement hash differs for {relative}')
        listed[relative] = path
    return listed


def reports():
    index = read(OUT/'data/faceolat/run-index.json')
    groups = Counter((r['cohort'], r['task']) for r in index)
    if len(groups) != 6 or set(groups.values()) != {12} or any(r['status'] != 'scored' for r in index):
        raise ValueError('Require six complete 12-arm FaceOLAT tasks.')
    return {(r['cohort'], r['task'], r['regime'], r['arm']): read(OUT/r['test_report']) for r in index}


def comparison(scored, transfer):
    rows = []

    def row(label, statistic, values, digits=2):
        rows.append({'label': label, 'statistic': statistic, 'digits': digits,
                     'values': {regime: {arm: values(regime, arm) for arm in INPUTS} for regime in REGIMES}})

    for cohort, name in (('training-v1', 'First'), ('training-full', 'Expanded')):
        for task, label in (('direct', 'single lamp'), ('mixed', 'mixed lighting')):
            row(f'{name} {label} (degrees)', 'Pooled primary-camera median',
                lambda regime, arm: scored[cohort, task, regime, arm]['median_primary_error_deg'])
    row('Matched direction (degrees)', 'Pooled mean on 7,118 exposures',
        lambda regime, arm: scored['training-hdr', 'direction', regime, arm]['overall']['brightest_direction_error_deg'])
    for key, label, digits in HDR_METRICS:
        row(label, 'Pooled mean on 7,118 exposures',
            lambda regime, arm: scored['training-hdr', 'hdr', regime, arm]['overall'][key], digits)
    for cohort, name in (('training-v1', 'First'), ('training-full', 'Expanded')):
        row(f'BecomingLit, {name.lower()} (degrees)', 'Person-weighted mean on 20 exposures from five people',
            lambda regime, arm: transfer['summary'][f'{cohort}/{regime}']['subject_weighted_mean_deg'][arm])
    return rows


def latex_tables(scored, rows, status, film):
    generated = OUT/'report/generated'
    cutoff = datetime.fromisoformat(status['snapshot_time']).astimezone(ZoneInfo('America/New_York'))
    evidence = f'{cutoff.day} {cutoff:%B %Y, %-I:%M %p %Z}'
    counts = status['demos']
    runs = status['lighting_runs']
    (generated/'status.tex').write_text(
        rf'\newcommand{{\RunStatus}}{{Evidence cutoff {evidence}. {runs["scored"]} of {runs["planned"]} lighting arms have held-out scores.}}' + '\n' +
        rf'\newcommand{{\FilmStatus}}{{The gallery contains {counts["direction_models"]} direction checkpoints, '
        f'{counts["hdr_models"]} HDR checkpoints, {counts["hdr_maps"]} rendered HDR maps, and '
        f'{counts["scene_maps"]} scene outputs.}}\n'
    )

    def eyes_row(values):
        return 'Standalone & Independent eyes & ' + ' & '.join(values) + r' \\' + '\n'

    def insert_eyes(path, label, values):
        text = path.read_text()
        start = text.index(r'\label{' + label + '}')
        end = text.index(r'\end{table}', start)
        table = text[start:end]
        table = ''.join(line for line in table.splitlines(keepends=True)
                        if not line.startswith('Standalone & Independent eyes &'))
        anchor = 'Standalone & Portrait + independent &'
        table = table.replace(anchor, eyes_row(values) + anchor, 1)
        path.write_text(text[:start] + table + text[end:])

    primary = [scored[cohort, task, 'scratch', 'eyes']['median_primary_error_deg']
               for cohort in ('training-v1', 'training-full') for task in ('direct', 'mixed')]
    insert_eyes(generated/'tables.tex', 'tab:primary', [f'{value:.2f}' for value in primary])
    direction = scored['training-hdr', 'direction', 'scratch', 'eyes']['overall']['brightest_direction_error_deg']
    hdr = scored['training-hdr', 'hdr', 'scratch', 'eyes']['overall']
    insert_eyes(generated/'tables.tex', 'tab:matched', [f'{direction:.2f}', f'{hdr[HDR_METRICS[0][0]]:.2f}']
                + [f'{hdr[key]:.3f}' for key, _, _ in HDR_METRICS[1:]])
    camera = [scored['training-full', task, 'scratch', 'eyes']['median_by_camera_deg'].get(cam)
              for task in ('direct', 'mixed') for cam in ('Cam06', 'Cam08', 'Cam38', 'Cam39')]
    insert_eyes(generated/'extended-tables.tex', 'tab:camera',
                [f'{value:.2f}' if value is not None else '--' for value in camera])

    body = []
    for item in rows:
        values = [f'{item["values"][regime][arm]:.{item["digits"]}f}' for regime in REGIMES for arm in INPUTS]
        body.append(' & '.join([item['label'].replace('(degrees)', r'(\degmark{})'), *values]) + r' \\')
    table = r'''\begin{table}[H]
\centering
\caption{Three-input comparison on matched test rows. First and expanded FaceOLAT direction entries are primary-camera medians. Matched direction and HDR rows are pooled means on 7,118 exposures. BecomingLit reports person-weighted means over five people and 20 exposures. Lower is better in every row.}
\label{tab:three-inputs}
\small
\begin{tabular}{lrrrrrr}
\toprule
& \multicolumn{3}{c}{Frozen DINOv3} & \multicolumn{3}{c}{Standalone DeiT} \\
\cmidrule(lr){2-4}\cmidrule(lr){5-7}
Test and metric & Portrait & Eyes & Fusion & Portrait & Eyes & Fusion \\
\midrule
'''
    (generated/'three-inputs.tex').write_text(table + '\n'.join(body) + '\n' +
                                              r'\bottomrule' + '\n' + r'\end{tabular}' + '\n' + r'\end{table}' + '\n')

    path = generated/'film-table.tex'
    previous = path.read_text().splitlines(keepends=True)
    refreshed = []
    ordered = sorted(film.values(), key=lambda row: (row['title'].casefold(), row['role'].casefold()))
    labels = {row['title'].replace('&', r'\&'): row['title'] for row in ordered}
    by_title = {title: [row for row in ordered if row['title'] == title] for title in labels.values()}
    for line in previous:
        values = line.split(' & ')
        title = labels.get(values[0])
        if title and len(values) == 7:
            role = values[1].casefold()
            shot = next((row for row in by_title[title] if row['role'].casefold() == role), None)
            if shot is not None:
                values[4:7] = [str(len(shot[key])) for key in ('directions', 'hdr', 'scene')]
                line = ' & '.join(values) + r' \\' + '\n'
        refreshed.append(line)
    path.write_text(''.join(refreshed))


def legacy_scores(work):
    def reports_at(pattern):
        return sorted(work.glob(pattern))

    def angles(paths):
        result = []
        for path in paths:
            test = read(path)
            labels = test['labels']
            people = {row['person'] for row in labels}
            groups = {person: [i for i, row in enumerate(labels) if row['person'] == person] for person in people}

            def score(seeds):
                return mean(mean(mean(values[i] for i in ids) for ids in groups.values()) for values in seeds)

            results = {}
            for regime, conditions in test['scores'].items():
                results[regime] = {
                    mode: {res: score(seeds) for res, seeds in values.items()} if isinstance(values, dict) else score(values)
                    for mode, values in conditions.items()
                }
            result.append({'setting': str(path.parent.relative_to(work)), 'examples': len(labels),
                           'people': len(people), 'person_weighted_mean_error_deg': results})
        return result

    rays = angles(reports_at('legacy-rays/scores/*/*/test.json'))
    modalities = angles(reports_at('legacy-modalities/*/*/test.json'))
    sources = []
    for roster in read(work/'legacy-source/roster.json'):
        path = work/'legacy-source'/roster['study']/f'fold-{roster["fold"]}'/f'seed-{roster["seed"]}'/'test-report.json'
        sources.append({**roster, 'held_out_metrics': read(path)['methods']})
    if (len(rays), len(modalities), sum(len(x['modes']) for x in sources)) != (16, 9, 8):
        raise ValueError('The earlier eyes-only follow-up scores are incomplete.')
    write(OUT/'data/experiments/eyes-only-follow-up.json',
          {'ray_probe_settings': rays, 'full_scale_transfer_settings': modalities, 'source_estimation': sources})


def update(supplement, work):
    listed = checked_files(supplement)
    trail = read(supplement/'data/status.json')
    if trail['pending'] or trail['lighting_runs']['scored'] != 72:
        raise ValueError('Require the completed 72-arm supplement.')
    for relative, path in listed.items():
        if relative.parts[:2] == ('data', 'faceolat') or relative.parts[0] == 'demos':
            if relative.as_posix() in ('demos/index.html', 'demos/gallery.js', 'demos/style.css'):
                continue
            if relative.parts[0] == 'demos' and relative.suffix not in ('.js', '.json', '.gz', '.png', '.css', '.html'):
                raise ValueError(f'Unexpected film artifact: {relative}')
            target = OUT/relative
            target.parent.mkdir(parents=True, exist_ok=True)
            copy2(path, target)

    inputs = OUT/'data/figure_inputs'
    for source, target in (
        ('first-direction.json', 'faceolat/training-v1/paired-lighting-gains.json'),
        ('expanded-direction.json', 'faceolat/training-full/paired-lighting-gains.json'),
        ('matched-direction-and-hdr.json', 'faceolat/training-hdr/paired-comparisons.json'),
        ('expanded-direction.json', 'figure_inputs/camera-and-people.json'),
        ('matched-direction-and-hdr.json', 'figure_inputs/matched-scores.json'),
        ('held-out-model-radiance.json.gz', 'figure_inputs/held-out-model-radiance.json.gz'),
    ):
        copy2(listed[Path('data')/source], OUT/'data'/target)
    transfer_path = OUT/'data/becominglit/paired-transfer.json'
    transfer = read(listed[Path('data/becominglit.json')])
    transfer = {**{k: v for k, v in read(transfer_path).items() if k not in ('exposures', 'summary')}, **transfer}
    transfer['exposures'] = [{'exposure': i, **row} for i, row in enumerate(transfer['exposures'], 1)]
    write(transfer_path, transfer)
    write(inputs/'becominglit.json', transfer)
    histories = {f'{task}/{regime}/{arm}': read(OUT/'data/faceolat/training-hdr'/task/'runs'/regime/arm/'history.json')
                 for task in ('direction', 'hdr') for regime in REGIMES for arm in INPUTS}
    write(inputs/'training.json', histories)

    matrix_path = OUT/'data/faceolat/training-hdr/matrix.json'
    matrix = read(matrix_path)
    arms = [row for row in matrix['arms'] if (row['training_regime'], row['imaging_system']) != ('scratch', 'eyes')]
    for index in reversed(range(len(arms))):
        row = arms[index]
        if (row['training_regime'], row['imaging_system']) == ('scratch', 'combined'):
            arms.insert(index, {**row, 'imaging_system': 'eyes', 'output': row['output'].removesuffix('combined') + 'eyes'})
    matrix['arms'] = arms
    write(matrix_path, matrix)
    write(matrix_path.with_name('complete.json'), matrix)
    film_data = read(OUT/'demos/predictions.json')
    stills = film_data['stills']
    trail['demos'] = {
        'stills': len(stills), 'direction_models': len(film_data['models']),
        'direction_predictions': sum(len(row['directions']) for row in stills.values()),
        'hdr_maps': sum(len(row['hdr']) for row in stills.values()),
        'scene_maps': sum(len(row['scene']) for row in stills.values()),
        'hdr_models': len({key for row in stills.values() for key in row['hdr']}),
        'scene_models': len({key for row in stills.values() for key in row['scene']}),
    }
    write(OUT/'data/status.json', trail)
    scored = reports()
    rows = comparison(scored, transfer)
    write(OUT/'data/three-input-comparison.json', {'inputs': INPUTS, 'regimes': REGIMES, 'metrics': rows})
    latex_tables(scored, rows, trail, stills)
    legacy_scores(work)
    manifest()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work', type=Path, help='The completed workstation follow-up output directory.')
    args = parser.parse_args()
    update(args.work/'shareable', args.work)
