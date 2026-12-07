"""Refresh held-out comparisons, transfer scores and film demos for all eyes-only arms."""

import argparse
from pathlib import Path
import subprocess
import sys
from time import sleep

import cv2
import torch

from reverse_cinematography.io import atomic_file, read_json, workspace_lock, write_json
from scripts import becominglit_transfer, faceolat_film_demo, faceolat_full, faceolat_hdr
from scripts import faceolat_lighting, film_hdr_demo
from scripts.faceolat_compute import gpu_lane
from scripts.faceolat_lighting_report import summarize

OUTPUT = Path('work/faceolat/eyes-only-parity')
FILM = Path('work/film-stills')
PROJECT = Path(__file__).resolve().parents[1]
TASKS = {
    'first': (faceolat_lighting.EXPERIMENT, ('direct', 'mixed')),
    'expanded': (faceolat_full.RUN, ('direct', 'mixed')),
    'matched': (faceolat_hdr.RUN, faceolat_hdr.TASKS),
}


def status():
    rows = []
    for cohort, (experiment, tasks) in TASKS.items():
        for task in tasks:
            base = experiment/'runs'/task if cohort == 'matched' else experiment/task/'runs'
            mode = base/'scratch'/'eyes'
            history = mode/'history.json'
            report = mode/'test-report.json'
            rows.append({
                'cohort': cohort,
                'task': task,
                'unit': f'rc-eyes-only-{cohort}-{task}.service',
                'epochs_saved': len(read_json(history)) if history.is_file() else 0,
                'scored': report.is_file(),
                'report': str(report),
            })
    return rows


def summarize_results(output):
    evaluations = output/'evaluations'
    summarize(faceolat_lighting.EXPERIMENT, faceolat_lighting.ROOT,
              output=evaluations/'first-direction.json')
    summarize(faceolat_full.RUN, faceolat_full.DATA,
              output=evaluations/'expanded-direction.json')
    faceolat_hdr.compare(faceolat_hdr.RUN, faceolat_hdr.ARMS_TO_RUN,
                         output=evaluations/'matched-direction-and-hdr.json')


def export_gallery(output, raw, hdr):
    gallery = output/'demos'
    subprocess.run([
        sys.executable, str(PROJECT/'project-results/tools/demo_assets.py'),
        '--destination', str(gallery), '--directions', str(raw), '--hdr', str(hdr),
        '--scene', str(FILM/'faceolat-demo'/'scene'), '--film', str(FILM),
    ], check=True)
    return read_json(gallery/'predictions.json')


def export_supplement(output):
    subprocess.run([
        sys.executable, str(PROJECT/'project-results/tools/export_eyes_only.py'),
        '--workspace', str(Path.cwd()), '--evaluated', str(output), '--output', str(output/'shareable'),
    ], check=True)


def refresh(output, scored):
    raw = output/'local-film'
    hdr = raw/'hdr'
    with gpu_lane():
        shots = faceolat_film_demo.selected_shots()
        images, records = faceolat_film_demo.prepare(shots, raw)
        models = faceolat_film_demo.predict(images, records,
                                           [faceolat_lighting.EXPERIMENT, faceolat_full.RUN],
                                           faceolat_hdr.RUN)
        write_json(raw/'predictions.json', {'models': models, 'stills': records})
        faceolat_film_demo.html_report(raw, records, models)
        film_hdr_demo.run(faceolat_hdr.RUN, hdr)

    transfer = output/'evaluations'/'becominglit'
    becominglit_transfer.evaluate(becominglit_transfer.ROOT, output=transfer)
    portable = export_gallery(output, raw, hdr)
    hdr_index = read_json(hdr/'predictions.json')['models']
    external = read_json(transfer/'paired-transfer.json')['summary']
    for cohort, task in scored:
        experiment = TASKS[cohort][0].name
        if task == 'hdr':
            if hdr_index.get('scratch/eyes', 0) <= 0:
                raise ValueError('The scored standalone HDR eyes-only model produced no film demo.')
        elif portable['models'].get(f'{experiment}/{task}/scratch/eyes', {}).get('stills', 0) <= 0:
            raise ValueError(f'The scored {experiment}/{task} eyes-only model produced no film predictions.')
        if task == 'direct' and 'eyes' not in external[f'{experiment}/scratch']['subject_weighted_mean_deg']:
            raise ValueError(f'The scored {experiment} eyes-only transfer evaluation is missing.')
    export_supplement(output)


def trainer_active(unit):
    return subprocess.run(['systemctl', '--user', 'is-active', '--quiet', unit],
                          check=False).returncode == 0


def run(output, wait):
    output.mkdir(parents=True, exist_ok=True)
    with atomic_file(output/'README.md') as path:
        path.write_text(
            '# FaceOLAT eyes-only follow-up\n\n'
            '- [Training status](status.json)\n'
            '- [Held-out comparisons](evaluations/)\n'
            '- [Film gallery](demos/index.html)\n\n'
            'Use the lighting-input selector to compare reconstructed eyes only, portrait only, '
            'and their combination. Film estimates are qualitative. The portable gallery includes '
            'credited links and generated predictions. Original stills and the tracked transfer '
            'records remain in the workstation-only materials.\n'
        )
    if not (output/'demos'/'predictions.json').is_file():
        prior = FILM/'faceolat-demo'
        export_gallery(output, prior, prior/'hdr')
    rendered = None
    while True:
        rows = status()
        write_json(output/'status.json', rows)
        scored = {(row['cohort'], row['task']) for row in rows if row['scored']}
        if scored != rendered:
            summarize_results(output)
            if rendered is None:
                export_supplement(output)
            refresh(output, scored)
            rendered = scored
            print(f'Evaluations and film demos refreshed with {len(scored)} of {len(rows)} standalone eyes-only fits.', flush=True)
        pending = [row for row in status() if not row['scored']]
        if not wait or not pending:
            return
        if not any(trainer_active(row['unit']) for row in pending):
            names = ', '.join(f"{row['cohort']}/{row['task']}" for row in pending)
            raise RuntimeError(f'Training services stopped before these arms scored: {names}')
        sleep(45)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--wait-for-training', action='store_true')
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    with workspace_lock(args.output):
        run(args.output, args.wait_for_training)


if __name__ == '__main__':
    main()
