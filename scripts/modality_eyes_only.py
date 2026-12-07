"""Complete eye-input parity for the earlier full-scale Yale and POLAR transfer fits."""

import argparse
from pathlib import Path

import numpy as np
import torch

from reverse_cinematography.io import file_hash, read_json, workspace_lock, write_json
from reverse_cinematography.model import checkpoint, lock
from scripts import lighting_modalities as lighting
from scripts.faceolat_compute import gpu_lane

WORKSPACE = Path('work/semester-project')
OUTPUT = Path('work/faceolat/eyes-only-parity/legacy-modalities')


def backfill(workspace, output):
    full_scale = workspace/'full-scale'
    initial = full_scale/'100-percent'/'synthetic-source-holdout'
    for reference in sorted(full_scale.glob('*/protocol.json')):
        spec = read_json(reference)
        results = sorted(reference.parent.glob('*/test.json'))
        if 'combined' not in spec.get('modalities', ()) or not results:
            continue
        name = reference.parent.name
        split_data = workspace/f'{name.split("-")[0]}-ray-training'
        labels_file = split_data/'labels.json'
        eye_file = split_data/f'{spec["eye_map"]}.npy'
        if file_hash(labels_file) != spec['rows'] or file_hash(eye_file) != spec['inputs']['cornea']:
            raise ValueError(f'Measured inputs differ from {name}.')
        labels = read_json(labels_file)
        raw = {'cornea': np.load(eye_file, mmap_mode='r')}
        cached = {}
        if 'frozen-dinov3' in spec['regimes']:
            features = reference.parent/'features'
            provenance = read_json(features/'provenance.json')['inputs']
            if provenance['inputs']['cornea'] != spec['inputs']['cornea']:
                raise ValueError(f'Cached eye features differ from {name}.')
            cached = {'cornea': np.load(features/'cornea.npy', mmap_mode='r')}
        starts = {}
        for regime in spec['regimes']:
            for seed in spec['seeds']:
                key = f'{regime}-{seed}'
                if key in spec.get('synthetic_initialization', {}):
                    path = initial/f'{regime}-full-{seed}.pt'
                    if file_hash(path) != spec['synthetic_initialization'][key]:
                        raise ValueError(f'Initialization differs from {name}/{key}.')
                    starts[regime, seed] = path
        for result in results:
            setting = result.parent.name
            out = output/name/setting
            test_file = out/'test.json'
            if test_file.is_file():
                continue
            test = read_json(result)
            split = read_json(result.with_name('split.json'))
            if [labels[i] for i in split['test']] != test['labels']:
                raise ValueError(f'Held-out rows differ from {name}/{setting}.')
            lock(out/'protocol.json', {'reference': file_hash(reference), 'rows': file_hash(result),
                                       'code': file_hash(__file__), 'eyes_only': 'cornea'})
            indices = {phase: np.asarray(ids) for phase, ids in split.items()}
            for regime, conditions in test['scores'].items():
                if 'combined' not in conditions or 'cornea' in conditions:
                    continue
                scratch = regime == 'scratch'
                data = raw if scratch else cached
                values = []
                for seed in spec['seeds']:
                    with gpu_lane():
                        anchors = lighting.directions().cuda()
                        target = torch.tensor([row['direction'] for row in labels], dtype=torch.float32, device='cuda')
                        torch.manual_seed(seed)
                        model = lighting.SphericalEstimator(scratch, len(anchors), spec['backbone']).cuda()
                        path = out/f'{regime}-cornea-{seed}.pt'
                        if not path.is_file():
                            if (regime, seed) in starts:
                                initial_state = torch.load(starts[regime, seed], map_location='cpu', weights_only=True)
                                model.load_state_dict(initial_state['weights'])
                            state = lighting.fit(model, data, target, indices, ('cornea',), anchors,
                                                 spec['epochs'], spec['batch_size'], 'cuda', seed,
                                                 spec['microbatch_size'], path.with_suffix('.resume'))
                            checkpoint(path, state)
                            path.with_suffix('.resume').unlink(missing_ok=True)
                        model.load_state_dict(torch.load(path, weights_only=True, map_location='cpu')['weights'])
                        error = lighting.score(model, data, target, indices['test'], ('cornea',), anchors,
                                               spec['microbatch_size'], 'cuda')
                        values.append(error.tolist())
                        del model, anchors, target
                conditions['cornea'] = values
            write_json(test_file, test)
            print(f'{name}/{setting}: saved eyes-only scores on the original held-out rows.', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace', type=Path, default=WORKSPACE)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    with workspace_lock(args.output):
        backfill(args.workspace, args.output)


if __name__ == '__main__':
    main()
