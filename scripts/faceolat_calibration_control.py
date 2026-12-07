"""Evaluate the frozen measured-lamp head with the limbus prior instead of reserved lamps."""

import argparse
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree
import torch

from reverse_cinematography import corneal_stereo as stereo
from reverse_cinematography.glints import strongest_glint
from reverse_cinematography.io import read_json, workspace_lock, write_json
from reverse_cinematography.sphere import AXES, angular
from scripts import faceolat_full, faceolat_lighting as lighting
from scripts.corneal_hires_lightmatch import patch_features
from scripts.faceolat_basis import GAMMA, OFFICIAL, SIZE, load_frame
from scripts.faceolat_compute import gpu_lane
from scripts.faceolat_lighting_report import identity, person_effect
from scripts.faceolat_raw_control import read_plan
from scripts.faceolat_recover import EYES, fit_eye, intrinsics, lamps_in_camera, undistort


class PriorFailure(ValueError):
    pass


def limbus_geometry(take, mesh, segment):
    record = read_json(take / 'take.json')
    xml = OFFICIAL / 'calibration' / 'cameras' / f"{record['subject']}.xml"
    matrix, distortion, size = intrinsics(xml, record['camera'])
    reference = load_frame(Path(record['source']), record['capture'], 0, size)
    proxy = cv2.resize(reference, tuple(round(value * 1024 / max(size)) for value in size),
                       interpolation=cv2.INTER_AREA)
    faces = mesh.process(proxy).multi_face_landmarks
    if not faces:
        raise PriorFailure('no all-light reference landmarks')
    landmarks = np.asarray([(p.x * size[0], p.y * size[1]) for p in faces[0].landmark])
    try:
        eyes = sorted((fit_eye(reference, landmarks, *eye, matrix, distortion, segment, True) for eye in EYES),
                      key=lambda eye: eye[0].center[0])
    except ValueError as exc:
        raise PriorFailure(str(exc)) from exc
    return record, xml, matrix, distortion, eyes


def prior_views(take, mesh, segment):
    _, _, matrix, distortion, eyes = limbus_geometry(take, mesh, segment)
    inputs = []
    for side, (prior, _, _) in enumerate(eyes):
        with np.load(take / f'eye-{side}-native.npz') as eye:
            pixels, rgb, center = eye['pixels'], eye['rgb'], eye['center_mm']
        if np.linalg.norm(prior.center - center) > .1:
            raise ValueError(f'Could not reproduce the original limbus center for {take.name}, eye {side}')
        rays = stereo.trace(undistort(pixels, matrix, distortion), matrix, prior.center, prior.outward)
        if not len(rays.indices):
            raise PriorFailure(f'no traceable prior support for eye {side}')
        coords = stereo.spherical_coordinates(rays.directions * AXES)
        projection, support = stereo.raster_weights(coords, (SIZE, SIZE), (np.pi, np.pi / 2), wrap=True)
        if not support.any():
            raise PriorFailure(f'no prior chart support for eye {side}')
        inputs.append((projection, rgb[:, rays.indices], len(rays.indices), len(pixels)))
    return inputs


@torch.inference_mode()
def optical_errors(data, bases):
    faceolat_full.init_basis_worker()
    lamps_metadata = read_json(OFFICIAL / 'relighting' / 'lights' / 'light_pattern_metadata.json')
    lookup = (np.arange(256, dtype=np.float32) / 255) ** GAMMA
    scores = []
    attempted = 0
    for name, group in data.groups.items():
        first = data.rows[group[0]]
        if not (first['primary'] and first['phase'] == 'test'):
            continue
        attempted += 2 * len(group)
        take = bases / name
        try:
            record, xml, matrix, distortion, eyes = limbus_geometry(
                take, faceolat_full.basis_mesh, faceolat_full.basis_segment)
        except PriorFailure:
            continue
        positions = lamps_in_camera(xml, record['camera'], lamps_metadata)
        targets = np.stack([positions[data.rows[i]['lamp'] - 1] for i in group])
        for side, (prior, _, _) in enumerate(eyes):
            with np.load(take / f'eye-{side}-native.npz') as stored:
                pixels, rgb = stored['pixels'], stored['rgb']
                calibrated, surface, center = stored['rays'], stored['surface_mm'], stored['center_mm']
            if np.linalg.norm(prior.center - center) > .1:
                raise ValueError(f'Could not reproduce original limbus center for {name}, eye {side}')
            prior_rays = stereo.trace(undistort(pixels, matrix, distortion), matrix, prior.center, prior.outward)
            relative = pixels - pixels.min(axis=0)
            x, y = relative.T
            mask = np.zeros((y.max() + 1, x.max() + 1), bool)
            mask[y, x] = True
            image = np.zeros((*mask.shape, 3), np.float32)
            common = np.full(len(pixels), -1, int)
            common[prior_rays.indices] = np.arange(len(prior_rays.indices))
            tree = cKDTree(relative)
            for i, target, sample in zip(group, targets, rgb, strict=True):
                image[y, x] = lookup[sample]
                candidate = strongest_glint(image, mask)
                if candidate is None:
                    continue
                _, pixel = tree.query(candidate[0])
                corresponding = common[pixel]
                if corresponding < 0:
                    continue
                scores.append(dict(data.rows[i], side=side,
                                   limbus_prior_deg=float(angular(prior_rays.directions[corresponding],
                                                                  target - prior_rays.points[corresponding])),
                                   calibrated_deg=float(angular(calibrated[pixel], target - surface[pixel]))))
        print(f'Optical prior check: {len(scores)} matched eye glints scored', flush=True)
    cal = np.asarray([row['calibrated_deg'] for row in scores])
    prior = np.asarray([row['limbus_prior_deg'] for row in scores])
    return {'attempted_eye_exposures': attempted, 'scored_eye_glints': len(scores),
            'calibrated_median_deg': float(np.median(cal)), 'limbus_prior_median_deg': float(np.median(prior)),
            'paired_gain_deg': person_effect(scores, prior - cal, np.ones(len(scores), bool)), 'scores': scores}


@torch.inference_mode()
def evaluate(data, reference, features, bases):
    run = reference / 'direct' / 'runs' / 'frozen'
    portrait = {identity(row): row for row in read_json(run / 'portrait' / 'scores.json')}
    calibrated = {identity(row): row for row in read_json(run / 'combined' / 'scores.json')}
    faceolat_full.init_basis_worker()
    network = lighting.backbone()
    model = lighting.Estimator(False).cuda().eval()
    model.load_state_dict(torch.load(run / 'combined' / 'best-base.pt', weights_only=True))
    lookup = (np.arange(256, dtype=np.float32) / 255) ** GAMMA
    results = {}
    support = {}
    for name, group in data.groups.items():
        if not (data.rows[group[0]]['primary'] and data.rows[group[0]]['phase'] == 'test'):
            continue
        try:
            views = prior_views(bases / name, faceolat_full.basis_mesh, faceolat_full.basis_segment)
        except PriorFailure as exc:
            support[name] = {'failure': str(exc)}
            continue
        support[name] = {'samples': [[valid, total] for _, _, valid, total in views]}
        tokens = np.load(features / name / '0.npy', mmap_mode='r')
        for start in range(0, len(group), 32):
            ids = group[start:start + 32]
            local = np.asarray([data.rows[i]['local'] for i in ids])
            views_tokens = [torch.from_numpy(tokens[local].copy()).cuda()]
            with torch.autocast('cuda', dtype=torch.bfloat16):
                for projection, rgb, _, _ in views:
                    rasters = np.stack([projection @ lookup[samples] for samples in rgb[local]])
                    linear = torch.from_numpy(rasters.astype(np.float16)).cuda().float()
                    images = lighting.display_rgb(linear.reshape(-1, 1, SIZE, SIZE, 3), data.exposure[ids])
                    encoded = patch_features(network, lighting.normalize(images).flatten(0, 1)).half()
                    views_tokens.append(encoded[:, None])
                predicted = model(views_tokens)[:, 0, 1:4].cpu().numpy()
            predicted[np.linalg.norm(predicted, axis=1) < 1e-8] = [0., 0., 1.]
            actual = np.asarray([data.rows[i]['actual'] for i in ids])
            results.update(zip(ids, angular(predicted, actual).tolist(), strict=True))
        print(f'Limbus prior scored on {len(support)} primary-camera takes', flush=True)
    ids = [i for i in data.indices['test'] if data.rows[i]['primary']]
    rows = [data.rows[i] for i in ids]
    portraits = np.asarray([portrait[identity(row)]['error_deg'] for row in rows])
    trusted = np.asarray([calibrated[identity(row)]['error_deg'] for row in rows])
    usable = np.asarray([i in results for i in ids])
    fallback = np.asarray([results.get(i, p) for i, p in zip(ids, portraits, strict=True)])
    return {
        'method': 'same reserved-lamp-trained frozen head, replace both calibrated eye charts with limbus-prior charts; portrait fallback on fit failure',
        'scope': 'primary-camera measured single lamps, conditional on entry into the released calibrated cohort',
        'scored': int(usable.sum()), 'attempted': len(ids), 'support': support,
        'median_deg': {'portrait': float(np.median(portraits)), 'calibrated': float(np.median(trusted)),
                       'limbus_prior_with_fallback': float(np.median(fallback))},
        'paired_calibration_gain_deg': person_effect(rows, fallback - trusted, usable),
        'paired_prior_gain_with_fallback_deg': person_effect(rows, portraits - fallback, np.ones(len(ids), bool)),
        'limbus_prior_error_deg': [float(results[i]) if i in results else None for i in ids],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--portrait-cache', type=Path)
    parser.add_argument('--optical-only', action='store_true')
    args = parser.parse_args()
    if not args.optical_only and args.portrait_cache is None:
        parser.error('--portrait-cache is required for frozen head evaluation')
    cv2.setNumThreads(1)
    torch.set_float32_matmul_precision('high')
    with workspace_lock(args.output), gpu_lane():
        data = read_plan(faceolat_full.RUN, args.output)
        bases = faceolat_full.DATA / 'bases'
        if args.optical_only:
            write_json(args.output / 'optical-limbus-prior.json', optical_errors(data, bases))
        else:
            report = evaluate(data, faceolat_full.RUN, args.portrait_cache, bases)
            write_json(args.output / 'limbus-prior.json', report)


if __name__ == '__main__':
    main()
