"""Train the same LightMatch head on portrait and corneal tokens together."""

import numpy as np
import torch

from reverse_cinematography.io import file_hash, read_json, write_json
from reverse_cinematography.model import lock
from scripts import lightmatch_paired_audit as paired


class PairedTokenInputs:
    def __init__(self, portrait, eye):
        self.portrait = portrait
        self.eye = eye

    def __getitem__(self, indices):
        return np.concatenate((self.portrait[indices], self.eye[indices]), axis=2)


def main():
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('high')
    root = paired.ROOT
    rows = read_json(root / 'data' / 'labels.json')
    portrait = np.load(root / 'features-portrait' / 'pairs.npy', mmap_mode='r')
    results = {}
    for channel in ('registered', 'shuffled'):
        eye = np.load(root / f'features-{channel}' / 'pairs.npy', mmap_mode='r')
        images = PairedTokenInputs(portrait, eye)
        results[channel] = {}
        for fold in ('fold-0', 'fold-1'):
            reference = root / 'runs' / 'portrait' / fold
            settings = read_json(reference / 'settings.json')
            settings['fusion_code'] = file_hash(__file__)
            settings['input'] = ('portrait', channel)
            splits = read_json(reference / 'split.json')
            groups = {name: np.array(indices) for name, indices in splits.items()}
            directory = root / 'runs' / f'portrait-plus-{channel}' / fold
            lock(directory / 'settings.json', settings)
            lock(directory / 'split.json', splits)
            record = directory / 'results.json'
            if not record.is_file():
                write_json(record, paired.fit_head(images, rows, groups, settings['epochs'], directory))
            results[channel][fold] = read_json(record)
        write_json(root / 'fusion.json', results)


if __name__ == '__main__':
    main()
