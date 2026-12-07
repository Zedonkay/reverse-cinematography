"""Check the longer validation trajectory on the two primary imaging inputs."""

import numpy as np
import torch

from reverse_cinematography.io import file_hash, read_json, write_json
from reverse_cinematography.model import lock
from scripts import lightmatch_paired_audit as paired


def main():
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('high')
    rows = read_json(paired.ROOT / 'data' / 'labels.json')
    for name in ('portrait', 'registered'):
        tokens = np.load(paired.ROOT / f'features-{name}' / 'pairs.npy', mmap_mode='r')
        for fold in ('fold-0', 'fold-1'):
            reference = paired.ROOT / 'runs' / name / fold
            directory = paired.ROOT / 'long-fit' / name / fold
            splits = read_json(reference / 'split.json')
            settings = {**read_json(reference / 'settings.json'), 'epochs': 60, 'extension_code': file_hash(__file__)}
            lock(directory / 'split.json', splits)
            lock(directory / 'settings.json', settings)
            record = directory / 'results.json'
            if not record.is_file():
                groups = {split: np.array(indices) for split, indices in splits.items()}
                write_json(record, paired.fit_head(tokens, rows, groups, settings['epochs'], directory))


if __name__ == '__main__':
    main()
