"""Measure whether the calibrated aperture alone improves measured-lamp prediction."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from reverse_cinematography.io import file_hash, product, read_json, workspace_lock
from scripts import faceolat_full, faceolat_lighting as lighting
from scripts.corneal_hires_lightmatch import patch_features
from scripts.faceolat_angular_shuffle import chart_values
from scripts.faceolat_basis import SIZE
from scripts.faceolat_compute import gpu_lane
from scripts.faceolat_control_repeats import link
from scripts.faceolat_raw_control import read_plan


class StaticMaskBatches(lighting.Batches):
    """Share each eye-mask embedding across every exposure in its take."""

    def __init__(self, data, mode, frozen):
        super().__init__(data, mode, frozen)
        for name, views in self.features.items():
            for i, view in enumerate(self.views):
                if view:
                    feature = views[i]
                    if len(feature) != 1:
                        raise ValueError(f'Expected a static eye-mask embedding for {name}')
                    views[i] = np.broadcast_to(feature, (len(data.groups[name]), *feature.shape[1:]))


@torch.inference_mode()
def cache_masks(data, raw):
    plan = read_json(data.plan / 'provenance.json')
    cache = data.experiment / 'direct' / 'features'
    network = None
    for i, name in enumerate(data.groups, 1):
        take = faceolat_full.DATA / 'bases' / name
        basis = read_json(take / 'provenance.json')['signature']
        if basis != plan['inputs']['takes'][name]:
            raise ValueError(f'Masked input basis differs from the archived run for {name}')
        spec = {'basis': basis, 'plan': plan['signature'], 'checkpoint': lighting.REVISION,
                'code': file_hash(__file__), 'mask_rgb': 128}
        with product(cache / name, spec) as stage:
            if stage is None:
                continue
            link(stage / '0.npy', raw / 'direct' / 'features' / name / '0.npy')
            if network is None:
                network = lighting.backbone()
            source = faceolat_full.Basis(take)
            image = torch.zeros(2, SIZE * SIZE, 3, dtype=torch.uint8, device='cuda')
            for side in (0, 1):
                _, support, _ = chart_values(source, take, side + 1)
                image[side, support] = 128
            image = image.reshape(2, 1, SIZE, SIZE, 3).permute(0, 1, 4, 2, 3).contiguous()
            with torch.autocast('cuda', dtype=torch.bfloat16):
                tokens = patch_features(network, lighting.normalize(image).flatten(0, 1)).cpu().half().numpy()
            for side in (0, 1):
                np.save(stage / f'{side + 1}.npy', tokens[None, side:side+1])
        if i % 20 == 0 or i == len(data.groups):
            print(f'Mask features ready for {i}/{len(data.groups)} primary takes', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    reference = faceolat_full.RUN
    original = read_json(reference / 'direct' / 'runs' / 'frozen' / 'combined' / 'protocol.json')
    data = read_plan(reference, args.output)
    data.groups = {name: ids for name, ids in data.groups.items() if data.rows[ids[0]]['primary']}
    primary = np.asarray([row['primary'] for row in data.rows])
    data.indices['test'] = data.indices['test'][primary[data.indices['test']]]
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('high')
    with workspace_lock(args.output), gpu_lane():
        cache_masks(data, args.raw)
        # The standard training loop is unchanged. Only the loader broadcasts the fixed masks.
        with patch.object(lighting, 'Batches', StaticMaskBatches):
            lighting.train(data, 'frozen', 'combined', original['micro'])


if __name__ == '__main__':
    main()
