"""Repeat the matched FaceOLAT representation comparison with fixed new seeds."""

import argparse
from pathlib import Path
from time import sleep

import torch

from reverse_cinematography.io import file_hash, product, read_json, workspace_lock
from scripts import faceolat_full, faceolat_lighting as lighting
from scripts.faceolat_compute import gpu_lane
from scripts.faceolat_raw_control import encode, read_plan


def link(path, source):
    if not source.exists():
        raise FileNotFoundError(source)
    if path.resolve() == source.resolve():
        return
    if path.exists() or path.is_symlink():
        raise ValueError(f'Existing feature path points elsewhere: {path}')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.symlink_to(source.resolve(), target_is_directory=source.is_dir())


@torch.inference_mode()
def angular_cache(root, raw, reference):
    data = read_plan(reference, root)
    plan = read_json(data.plan / 'provenance.json')
    old = lighting.EXPERIMENT / 'direct' / 'features'
    bases = faceolat_full.DATA / 'bases'
    features = root / 'direct' / 'features'
    with gpu_lane():
        network = None
        for i, (name, indices) in enumerate(data.groups.items(), 1):
            take = bases / name
            basis_signature = read_json(take / 'provenance.json')['signature']
            if basis_signature != plan['inputs']['takes'][name]:
                raise ValueError(f'Basis does not match the direct study for {name}')
            spec = {'topology': 'independent angular eyes', 'basis': basis_signature, 'plan': plan['signature'],
                    'checkpoint': lighting.REVISION, 'code': file_hash(__file__)}
            with product(features / name, spec) as out:
                if out is None:
                    continue
                link(out / '0.npy', raw / 'direct' / 'features' / name / '0.npy')
                metadata = old / name / 'provenance.json'
                earlier = read_json(metadata)['inputs'] if metadata.is_file() else {}
                reuse = (earlier.get('basis') == basis_signature and earlier.get('checkpoint') == lighting.REVISION
                         and earlier.get('entries') == len(indices))
                if reuse:
                    for view in (1, 2):
                        link(out / f'{view}.npy', old / name / f'{view}.npy')
                else:
                    if network is None:
                        network = lighting.backbone()
                    basis = faceolat_full.Basis(take)
                    exposure = data.exposure[indices]
                    for view in (1, 2):
                        encode(out / f'{view}.npy', len(indices), network,
                               lambda ids: lighting.display_rgb(basis.render(view, ids), exposure[ids]))
            if i % 10 == 0 or i == len(data.groups):
                print(f'Angular features ready for {i}/{len(data.groups)} takes', flush=True)


def repeat(output, raw, angular, reference, seeds):
    original = read_json(reference / 'direct' / 'runs' / 'frozen' / 'combined' / 'protocol.json')
    for seed in seeds:
        for label, source, mode in (('portrait', raw, 'portrait'), ('raw', raw, 'combined'),
                                    ('corneal', angular, 'combined')):
            root = output / f'seed-{seed}' / label
            link(root / 'direct' / 'features', source / 'direct' / 'features')
            data = read_plan(reference, root)
            print(f'Starting seed {seed}, {label}', flush=True)
            with gpu_lane():
                lighting.train(data, 'frozen', mode, original['micro'], seed=seed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw', required=True, type=Path)
    parser.add_argument('--angular-cache', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--seeds', nargs='+', type=int, default=[608, 609])
    args = parser.parse_args()
    if 607 in args.seeds or len(args.seeds) != len(set(args.seeds)):
        parser.error('Repeat seeds must be unique and differ from the published seed 607')
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('high')
    with workspace_lock(args.output):
        angular_cache(args.angular_cache, args.raw, faceolat_full.RUN)
        while not (args.raw / 'paired-control.json').is_file():
            sleep(20)
        repeat(args.output, args.raw, args.angular_cache, faceolat_full.RUN, args.seeds)


if __name__ == '__main__':
    main()
