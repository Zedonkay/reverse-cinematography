"""Backfill missing raw-eye and stereo eyes-only source-estimation comparisons."""

import argparse
from pathlib import Path

import cv2
import torch

from reverse_cinematography.io import read_json, workspace_lock, write_json
from scripts import corneal_source_scale_train as trainer
from scripts.faceolat_compute import gpu_lane


SOURCE = Path('work/corneal-source-scale')
STEREO = Path('work/corneal-stereo-study')
OUTPUT = Path('work/faceolat/eyes-only-parity/legacy-source')


def jobs():
    for root in (SOURCE, STEREO):
        for path in sorted((root/'runs').glob('fold-*/seed-*/protocol.json')):
            spec = read_json(path)
            trained = spec['modes']
            history = path.with_name('history.json')
            if 'portrait' not in trained or not history.is_file() or not read_json(history):
                continue
            if root == SOURCE:
                modes = ['raw'] if 'portrait-raw' in trained and 'raw' not in trained else []
            else:
                modes = [eyes for portrait, eyes in zip(trainer.STEREO_MODES, trainer.STEREO_EYES_MODES, strict=True)
                         if portrait in trained and eyes not in trained]
            if modes:
                yield root, int(path.parent.parent.name.split('-')[-1]), spec, modes, path


def run(output):
    roster = []
    for root, fold, spec, modes, reference in jobs():
        plan = read_json(SOURCE/'trials'/f'fold-{fold}'/'provenance.json')
        if plan['signature'] != spec['staged']:
            raise ValueError(f'The trial split differs from {reference}.')
        if root == STEREO:
            cached = read_json(root/'stereo'/f'fold-{fold}'/'provenance.json')
            if cached['signature'] != spec['stereo_cache']:
                raise ValueError(f'The stereo rasters differ from {reference}.')
        roster.append((root, fold, spec, modes, reference))
    write_json(output/'roster.json', [
        {'study': root.name, 'fold': fold, 'seed': spec['seed'], 'budget_epochs': spec['epochs'], 'modes': modes,
         'reference_epochs': len(read_json(path.with_name('history.json'))),
         'reference_scored': path.with_name('test-report.json').is_file()}
        for root, fold, spec, modes, path in roster
    ])
    for root, fold, spec, modes, reference in roster:
        destination = output/root.name
        report = destination/f'fold-{fold}'/f'seed-{spec["seed"]}'/'test-report.json'
        if report.is_file():
            continue
        print(f'{root.name} fold {fold}: waiting for the local GPU to fit {", ".join(modes)}.', flush=True)
        with gpu_lane():
            trainer.run(root, fold, modes, spec['epochs'], spec['batch'], spec['seed'], 'cuda',
                        SOURCE, destination=destination)
        if not report.is_file():
            raise RuntimeError(f'Held-out report missing for {reference}.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    torch.backends.cudnn.allow_tf32 = True
    with workspace_lock(args.output):
        run(args.output)


if __name__ == '__main__':
    main()
