"""Backfill eyes-only fits on previously scored Yale and POLAR ray-probe splits."""

import argparse
from functools import lru_cache
import os
from pathlib import Path

import numpy as np
import torch

from reverse_cinematography.io import file_hash, read_json, signature, workspace_lock, write_json
from reverse_cinematography.model import checkpoint, lock
from reverse_cinematography.ray_learning import CONDITIONS, DirectionNet
from scripts import ray_training_probe as probe
from scripts.faceolat_compute import gpu_lane


@lru_cache(maxsize=None)
def digest(path):
    return file_hash(path)


def entries(workspace):
    datasets = {digest(path): path.parent for path in workspace.glob('*/labels.json')
                if (path.parent/'corneal-rays.npy').is_file()}
    for protocol in sorted(workspace.glob('*/protocol.json')):
        reference = protocol.parent
        spec = read_json(protocol)
        artifacts = spec.get('data', {})
        if not isinstance(artifacts, dict) or 'corneal-rays.npy' not in artifacts:
            continue
        scored = sorted(reference.glob('*/test.json'))
        if not scored:
            continue
        root = datasets.get(artifacts['labels.json'])
        if root is None:
            raise FileNotFoundError(f'The reference labels are unavailable for {reference.name}')
        for path in scored:
            rows = read_json(path)
            modes = tuple(mode for mode in CONDITIONS[1:]
                          if any(mode in conditions for conditions in rows['scores'].values()))
            if modes:
                yield root, reference.name, spec, path, modes


def backfill(output, root, name, spec, reference, modes):
    labels = read_json(root/'labels.json')
    split = read_json(reference.with_name('split.json'))['indices']
    splits = {part: np.asarray(indices) for part, indices in split.items()}
    scored = read_json(reference)
    if scored['labels'] != [labels[i] for i in splits['test']]:
        raise ValueError(f'The scored test examples do not match the saved split for {name}/{reference.parent.name}')
    target = np.asarray([row['direction'] for row in labels], dtype=np.float32)
    epochs = spec['epochs'] if 'epochs' in spec else spec['epoch_limit']
    batch = spec['batch_size']
    combined = {regime: dict(conditions) for regime, conditions in scored['scores'].items()}
    for mode in modes:
        paths = {resolution: root/f'{mode}{suffix}.npy'
                 for resolution, suffix in (('native', ''), ('half', '-half'))}
        for path in paths.values():
            if digest(path) != spec['data'][path.name]:
                raise ValueError(f'The {path.name} cache changed since {name} was scored.')
        tensors = {resolution: np.load(path, mmap_mode='r') for resolution, path in paths.items()}
        policy = {'data': digest(paths['native']), 'labels': spec['data']['labels.json'],
                  'split': split, 'budget': epochs, 'batch': batch, 'mode': mode,
                  'code': digest(Path(__file__)), 'trainer': digest(Path(probe.__file__))}
        shared = output/'fits'/signature(policy)
        with workspace_lock(shared):
            lock(shared/'protocol.json', policy)
            scores = {key: [] for key in paths}
            for seed in spec['seeds']:
                weights = shared/f'seed-{seed}.pt'
                with gpu_lane():
                    torch.manual_seed(seed)
                    model = DirectionNet('scratch').cuda()
                    if not weights.is_file():
                        result = probe.train_model(model, None, tensors['native'], target, splits,
                                                   epochs, batch, seed, 'cuda')
                        checkpoint(weights, result)
                        print(f'{name}/{reference.parent.name}/{mode}/seed-{seed}: trained {epochs} eyes-only epochs.',
                              flush=True)
                    model.load_state_dict(torch.load(weights, weights_only=True, map_location='cpu')['weights'])
                    for resolution, eyes in tensors.items():
                        errors = probe.predict(model, None, eyes, target, splits['test'], batch, 'cuda')
                        scores[resolution].append(errors.tolist())
                    del model
        for regime, conditions in combined.items():
            if mode in conditions:
                conditions[f'eyes-only-{mode}'] = scores
    out = output/'scores'/name/reference.parent.name/'test.json'
    write_json(out, {**scored, 'scores': combined})
    print(f'Evaluated {name}/{reference.parent.name} on the original held-out rows.', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace', type=Path, default=Path('work/semester-project'))
    parser.add_argument('--output', type=Path, default=Path('work/faceolat/eyes-only-parity/legacy-rays'))
    parser.add_argument('--list', action='store_true', help='List scored settings that can be backfilled.')
    args = parser.parse_args()
    roster = list(entries(args.workspace))
    print(f'{len(roster)} scored Yale and POLAR settings with matching staged eye maps.', flush=True)
    if args.list:
        for _, name, protocol, path, modes in roster:
            print(f'{name}/{path.parent.name}: {len(protocol["seeds"])} seeds · {", ".join(modes)}')
        return

    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(2)
    with workspace_lock(args.output):
        for example in roster:
            backfill(args.output, *example)


if __name__ == '__main__':
    main()
