"""Evaluate the camera-space fusion arm on the existing BecomingLit exposure panel."""

import argparse
from pathlib import Path
from time import sleep

import cv2
import numpy as np
import torch

from reverse_cinematography.becominglit import camera_geometry
from reverse_cinematography.io import file_hash, read_json, write_json
from reverse_cinematography.sphere import angular
from scripts import becominglit_transfer as transfer
from scripts import faceolat_lighting as lighting
from scripts.faceolat_compute import gpu_lane


@torch.inference_mode()
def evaluate(root, checkpoint, reference):
    manifest = read_json(root / 'qualification.json')
    baseline = read_json(reference)
    if file_hash(root / 'qualification.json') != baseline['qualification_sha256']:
        raise ValueError('The BecomingLit qualification has changed')
    indexed = {(r['person'], r['frame']): r for r in baseline['exposures']}
    prepared = {}
    for person, take in manifest['included'].items():
        folder = root / person / 'calibration'
        matrix, _ = camera_geometry(read_json(folder / 'camera_calibration.json'), take['camera'])
        ccm = np.asarray(read_json(folder / 'color_calibration.json')[take['camera']], dtype=np.float32)
        for row in take['exposures']:
            key = (person, row['frame'])
            if key not in indexed:
                continue
            path = transfer.capture_path(root, take, row['frame'])
            if file_hash(path) != indexed[key]['capture_sha256']:
                raise ValueError('A released transfer exposure no longer matches its recorded hash')
            image = transfer.native(path, take['size'])
            features, _, counts = transfer.model_inputs(image, row, matrix, ccm, camera_space=True)
            if counts != indexed[key]['native_samples']:
                raise ValueError('Raw and corneal inputs use different native samples')
            prepared[key] = features
    if prepared.keys() != indexed.keys():
        raise ValueError('Raw and corneal transfer exposures differ')

    model = lighting.Estimator(False).cuda().eval()
    model.load_state_dict(torch.load(checkpoint, weights_only=True, map_location='cpu'))
    encoder = lighting.backbone()
    images = torch.stack(list(prepared.values()))
    with torch.autocast('cuda', dtype=torch.bfloat16):
        tokens = lighting.patch_features(encoder, images.flatten(0, 1)).unflatten(0, images.shape[:2])
        predictions = torch.cat([model([tokens[i:i+8, view, None] for view in range(3)])[:,0,1:4]
                                 for i in range(0, len(images), 8)]).cpu().numpy()
    label = 'training-full/frozen'
    rows = []
    for key, prediction in zip(prepared, predictions, strict=True):
        row = indexed[key]
        raw = float(angular(prediction, row['truth_vector']))
        models = dict(row['models'][label], raw={'error_deg': raw})
        rows.append(dict(row, models={label: models}))
    return {'matched_exposures': len(rows), 'summary': transfer.summary(rows, [label])[label],
            'reference_sha256': file_hash(reference), 'rows': rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    while not (args.checkpoint.parent / 'test-report.json').is_file():
        sleep(20)
    with gpu_lane():
        write_json(args.output, evaluate(transfer.ROOT, args.checkpoint, args.reference))


if __name__ == '__main__':
    main()
