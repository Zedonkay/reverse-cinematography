"""Test whether angular RGB organization helps with the same calibrated aperture."""

import argparse
from hashlib import sha256
from pathlib import Path
from time import sleep

import numpy as np
import torch

from reverse_cinematography import corneal_stereo as stereo
from reverse_cinematography.io import file_hash, product, read_json, workspace_lock
from reverse_cinematography.sphere import AXES
from scripts import faceolat_full, faceolat_lighting as lighting
from scripts.faceolat_basis import SIZE
from scripts.faceolat_compute import gpu_lane
from scripts.faceolat_control_repeats import link
from scripts.faceolat_raw_control import encode, read_plan


def chart_values(basis, take, view):
    pixels, support = basis.read(view)
    if support is not None:
        return pixels, support, False
    with np.load(take / f'eye-{view - 1}-native.npz') as eye:
        coords = stereo.spherical_coordinates(eye['rays'] * AXES)
    _, mask = stereo.raster_weights(coords, (SIZE, SIZE), (np.pi, np.pi / 2), wrap=True)
    return pixels, np.flatnonzero(mask), True


@torch.inference_mode()
def cache_primary(data, raw):
    reference = read_json(data.plan / 'provenance.json')
    cache = data.experiment / 'direct' / 'features'
    with gpu_lane():
        network = None
        for i, (name, indices) in enumerate(data.groups.items(), 1):
            take = faceolat_full.DATA / 'bases' / name
            provenance = read_json(take / 'provenance.json')['signature']
            if provenance != reference['inputs']['takes'][name]:
                raise ValueError(f'The basis in {name} differs from the published comparison')
            spec = {'basis': provenance, 'plan': reference['signature'], 'checkpoint': lighting.REVISION,
                    'code': file_hash(__file__), 'shuffle': 'one fixed random permutation per eye and take'}
            with product(cache / name, spec) as stage:
                if stage is None:
                    continue
                link(stage / '0.npy', raw / 'direct' / 'features' / name / '0.npy')
                if network is None:
                    network = lighting.backbone()
                basis = faceolat_full.Basis(take)
                exposure = data.exposure[indices]
                for view in (1, 2):
                    values, support, dense = chart_values(basis, take, view)
                    if not len(support):
                        raise ValueError(f'Empty independent eye chart for {name}, view {view}')
                    seed = int.from_bytes(sha256(f'angular-control-v1/{name}/{view}'.encode()).digest()[:8], 'little')
                    permute = np.random.default_rng(seed).permutation(len(support))
                    columns = support[permute] if dense else permute

                    def display(ids):
                        stored = values[ids[:, None], columns]
                        linear = torch.zeros(len(ids), SIZE * SIZE, 3, device='cuda')
                        linear[:, support] = torch.from_numpy(stored).cuda().float()
                        return lighting.display_rgb(linear.reshape(-1, 1, SIZE, SIZE, 3), exposure[ids])

                    encode(stage / f'{view}.npy', len(indices), network, display)
            if i % 10 == 0 or i == len(data.groups):
                print(f'Angular shuffle features ready for {i}/{len(data.groups)} primary takes', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--start-after', type=Path)
    parser.add_argument('--reuse-features', type=Path, help='Use an existing primary-camera shuffle feature directory')
    parser.add_argument('--seed', type=int, default=607)
    args = parser.parse_args()
    reference = faceolat_full.RUN
    original = read_json(reference / 'direct' / 'runs' / 'frozen' / 'combined' / 'protocol.json')
    data = read_plan(reference, args.output)
    data.groups = {name: ids for name, ids in data.groups.items() if data.rows[ids[0]]['primary']}
    primary = np.asarray([row['primary'] for row in data.rows])
    data.indices['test'] = data.indices['test'][primary[data.indices['test']]]
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('high')
    with workspace_lock(args.output):
        if (args.output / 'direct' / 'runs' / 'frozen' / 'combined' / 'test-report.json').is_file():
            return
        if args.reuse_features is None:
            cache_primary(data, args.raw)
        else:
            link(args.output / 'direct' / 'features', args.reuse_features)
        while args.start_after is not None and not args.start_after.is_file():
            sleep(20)
        with gpu_lane():
            lighting.train(data, 'frozen', 'combined', original['micro'], seed=args.seed)


if __name__ == '__main__':
    main()
