"""Complete the standalone eyes-only ablation using the published FaceOLAT splits."""

import argparse

import torch

from reverse_cinematography.io import read_json, workspace_lock
from scripts import faceolat_lighting as lighting
from scripts.faceolat_compute import gpu_lane


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cohort', choices=('first', 'expanded', 'matched'))
    parser.add_argument('task', choices=('direct', 'mixed', 'direction', 'hdr'))
    args = parser.parse_args()
    task = args.task
    if (args.cohort == 'matched') != (task in ('direction', 'hdr')):
        parser.error('Use direction or hdr for matched composites and direct or mixed for the other cohorts.')

    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    if args.cohort == 'matched':
        from scripts import faceolat_hdr as hdr

        runs = hdr.RUN/'runs'/task/'scratch'
    else:
        if args.cohort == 'expanded':
            from scripts import faceolat_full as full

            experiment = full.RUN
        else:
            experiment = lighting.EXPERIMENT
        runs = experiment/task/'runs'/'scratch'

    portrait, fusion = (
        read_json(runs/mode/'protocol.json') for mode in ('portrait', 'combined')
    )
    if args.cohort == 'matched':
        fields = ('examples', 'features', 'task', 'regime', 'epochs', 'effective_batch', 'microbatch', 'seed')
    else:
        fields = ('task', 'regime', 'batch', 'phases', 'plan')
    if any(portrait[key] != fusion[key] for key in fields):
        raise ValueError(f'Portrait and fusion protocols disagree for {args.cohort}/{task}.')
    if any(not (runs/mode/'test-report.json').is_file() for mode in ('portrait', 'combined')):
        raise ValueError(f'The reference results are incomplete for {args.cohort}/{task}.')

    output = runs/'eyes'
    with workspace_lock(output):
        if (output/'test-report.json').is_file():
            print(f'{args.cohort}/{task}: standalone eyes-only evaluation is already scored.', flush=True)
            return
        print(f'{args.cohort}/{task}: waiting for a GPU slot for standalone eyes-only.', flush=True)
        with gpu_lane():
            print(f'{args.cohort}/{task}: acquired a GPU slot for standalone eyes-only.', flush=True)
            if args.cohort == 'matched':
                for field, folder in (('examples', 'examples'), ('features', 'features')):
                    if read_json(hdr.RUN/folder/'provenance.json')['signature'] != portrait[field]:
                        raise ValueError(f'The saved matched {field} differ from the reference runs.')
                hdr.train(hdr.RUN, task, 'scratch', 'eyes', portrait['epochs'], portrait['microbatch'])
            else:
                plan = experiment/task/'plan'/'provenance.json'
                if read_json(plan)['signature'] != portrait['plan']:
                    raise ValueError(f'The saved {args.cohort}/{task} plan differs from the reference runs.')
                if args.cohort == 'expanded':
                    from scripts.faceolat_full_queue import build_examples

                    examples = build_examples(full.DATA, experiment, task)
                else:
                    snapshot = read_json(lighting.ROOT/'first-cohort.json')
                    examples = lighting.Examples(lighting.ROOT/'bases', experiment, task, snapshot, reuse_plan=True)
                lighting.train(examples, 'scratch', 'eyes', portrait['micro'])
        if not (output/'test-report.json').is_file():
            raise RuntimeError(f'{args.cohort}/{task} ended before writing held-out scores.')


if __name__ == '__main__':
    main()
