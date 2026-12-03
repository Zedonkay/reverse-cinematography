"""Keep free GPU slots filled from the staged full-cohort FaceOLAT runs."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path
import shutil

import cv2
import torch

from reverse_cinematography.io import read_json, workspace_lock, write_json
from scripts import faceolat_full as full
from scripts import faceolat_lighting as lighting
from scripts.faceolat_compute import LANES, gpu_lane

SCRATCH = ('portrait', 'combined')


def build_examples(root, experiment, task):
    snapshot = read_json(root/'first-cohort.json')
    roles = read_json(root/'identity-plan.json')
    return full.Examples(root, experiment, task, snapshot, roles['split'],
                         roles['confirmation_people'], root/'verified-ambient')


def report_path(experiment, task, regime, arm):
    return experiment/task/'runs'/regime/arm/'test-report.json'


def pending_runs(experiment, task, regime, arms):
    return [(task, regime, arm) for arm in arms if not report_path(experiment, task, regime, arm).is_file()]


def run_cell(root, experiment, task, regime, arm):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    with gpu_lane():
        print(f'{task} {regime}/{arm} acquired a GPU slot', flush=True)
        data = build_examples(root, experiment, task)
        lighting.train(data, regime, arm, 64 if regime == 'frozen' else 48)


def prepare(root, experiment, task):
    if task == 'mixed':
        full.wait_for_catalog()
        with workspace_lock(root/'ambient-stage-lock'):
            full.exact_ambient(root/'verified-ambient')
    with gpu_lane():
        full.frozen_cache(build_examples(root, experiment, task))


def submit(pool, root, experiment, jobs):
    return {pool.submit(run_cell, root, experiment, *cell): cell for cell in jobs}


def collect(jobs, root, experiment):
    failures = []
    for job in as_completed(jobs):
        try:
            job.result()
        except Exception as exc:
            failures.append(f'{" ".join(jobs[job])}: {exc}')
            print(failures[-1], flush=True)
        else:
            full.summarize(experiment, root)
    if failures:
        raise RuntimeError('\n'.join(failures))


def run(root, experiment):
    roles = read_json(root/'identity-plan.json')
    if not (root/'basis-errors.json').is_file():
        raise ValueError('The finalized calibrated bases are still being staged.')

    direct_frozen = pending_runs(experiment, 'direct', 'frozen', lighting.ARMS)
    direct_scratch = pending_runs(experiment, 'direct', 'scratch', SCRATCH)
    mixed = (pending_runs(experiment, 'mixed', 'frozen', lighting.ARMS) +
             pending_runs(experiment, 'mixed', 'scratch', SCRATCH))
    print(f'Queue has {len(direct_frozen)} direct frozen, {len(direct_scratch)} direct scratch, '
          f'and {len(mixed)} mixed runs pending', flush=True)

    if direct_frozen:
        prepare(root, experiment, 'direct')
    with ProcessPoolExecutor(max_workers=LANES, mp_context=get_context('spawn')) as pool:
        collect(submit(pool, root, experiment, direct_frozen), root, experiment)
        # Free the finished direct-feature cache before materializing mixed features.
        cache = experiment/'direct/features'
        if cache.is_dir():
            shutil.rmtree(cache)
        jobs = submit(pool, root, experiment, direct_scratch)
        if mixed:
            prepare(root, experiment, 'mixed')
            jobs.update(submit(pool, root, experiment, mixed))
        collect(jobs, root, experiment)
    write_json(experiment/'complete.json', {
        'complete': True,
        'planned_people': len(roles['split']),
        'confirmation_people': len(roles['confirmation_people']),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=full.DATA)
    parser.add_argument('--experiment', type=Path, default=full.RUN)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    with workspace_lock(args.experiment/'lock'):
        run(args.root, args.experiment)


if __name__ == '__main__':
    main()
