"""Fit a camera-space eye control on the archived FaceOLAT single-lamp split."""

import argparse
from pathlib import Path
from shutil import disk_usage
from types import SimpleNamespace

import cv2
import numpy as np
import torch

from reverse_cinematography.io import file_hash, product, read_json, workspace_lock, write_json
from scripts import faceolat_full, faceolat_lighting as lighting
from scripts.corneal_hires_lightmatch import patch_features
from scripts.corneal_hires_lightmatch_data import letterbox
from scripts.faceolat_basis import GAMMA, SIZE
from scripts.faceolat_compute import gpu_lane
from scripts.faceolat_lighting_report import identity, person_effect


def read_plan(reference, output):
    plan = reference / 'direct' / 'plan'
    rows = read_json(plan / 'rows.json')
    phases = np.asarray([row['phase'] for row in rows])
    primary = np.asarray([row['primary'] for row in rows])
    return SimpleNamespace(
        experiment=output, task='direct', exposures=1, plan=plan, rows=rows,
        groups=lighting.groups_for(rows), phases=phases,
        exposure=np.load(plan / 'exposure.npy'), targets=np.load(plan / 'targets.npy'),
        indices={phase: np.flatnonzero((phases == phase) & (primary if phase != 'test' else True))
                 for phase in ('base', 'adaptation', 'val', 'test')},
    )


def camera_space_images(pixels, rgb):
    """Place only the accepted native samples back in their original pixel layout."""
    if not len(pixels) or len(np.unique(pixels, axis=0)) != len(pixels):
        raise ValueError('The native eye archive must contain distinct camera pixels')
    xy = pixels - pixels.min(axis=0)
    x, y = xy.T
    crop = np.zeros((int(y.max()) + 1, int(x.max()) + 1, 3), dtype=np.float32)
    lookup = (np.arange(256, dtype=np.float32) / 255) ** GAMMA
    for samples in rgb:
        crop[y, x] = lookup[samples]
        yield letterbox(crop).astype(np.float16)


def encode(target, count, network, render):
    table = np.lib.format.open_memmap(target, mode='w+', dtype=np.float16,
                                      shape=(count, 1, (SIZE // 16) ** 2, 768))
    for start in range(0, count, 48):
        ids = np.arange(start, min(start + 48, count))
        images = render(ids)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            tokens = patch_features(network, lighting.normalize(images).flatten(0, 1))
        table[ids, 0] = tokens.cpu().half().numpy()
    table.flush()


@torch.inference_mode()
def cache_take(folder, data, name, indices, bases, earlier, network, plan):
    take = bases / name
    count = len(indices)
    if any(data.rows[i]['local'] != local for local, i in enumerate(indices)):
        raise ValueError(f'Unexpected basis order in {name}')
    provenance = read_json(take / 'provenance.json')['signature']
    if provenance != plan['inputs']['takes'][name]:
        raise ValueError(f'The basis for {name} has changed since the published experiment')
    spec = {'checkpoint': lighting.REVISION, 'basis': provenance, 'entries': count, 'task': 'direct'}
    old_dir = earlier / 'direct' / 'features' / name
    old_metadata = old_dir / 'provenance.json'
    old_portrait = old_dir / '0.npy'
    reuse = (old_portrait.is_file() and old_metadata.is_file()
             and all(read_json(old_metadata)['inputs'].get(k) == v for k, v in spec.items()))
    feature_spec = dict(spec, code=file_hash(__file__), plan=plan['signature'], reused_portrait=reuse)
    with product(folder, feature_spec) as stage:
        if stage is None:
            return
        exposure = data.exposure[indices]
        if reuse:
            (stage / '0.npy').symlink_to(old_portrait.resolve())
        else:
            basis = faceolat_full.Basis(take)
            encode(stage / '0.npy', count, network,
                   lambda ids: lighting.display_rgb(basis.render(0, ids), exposure[ids]))

        for side in (0, 1):
            with np.load(take / f'eye-{side}-native.npz') as native:
                pixels, rgb = native['pixels'], native['rgb']
            if rgb.shape != (count, len(pixels), 3):
                raise ValueError(f'Native eye data and measured exposure rows differ for {name}')

            def raw_display(ids):
                linear = np.stack(list(camera_space_images(pixels, rgb[ids])))
                return lighting.display_rgb(torch.from_numpy(linear).cuda().float()[:, None], exposure[ids])

            encode(stage / f'{side + 1}.npy', count, network, raw_display)


def paired_summary(data, reference):
    raw_dir = data.experiment / 'direct' / 'runs' / 'frozen' / 'combined'
    rows = read_json(raw_dir / 'scores.json')
    matches = [identity(row) for row in rows]
    if matches != [identity(data.rows[i]) for i in data.indices['test']]:
        raise ValueError('Control scores differ from the fixed test plan')
    errors = {'raw_fusion': np.asarray([row['error_deg'] for row in rows])}
    for label, arm in (('portrait', 'portrait'), ('corneal_fusion', 'combined')):
        scored = read_json(reference / 'direct' / 'runs' / 'frozen' / arm / 'scores.json')
        if [identity(row) for row in scored] != matches:
            raise ValueError(f'Measured rows differ from the published {arm} baseline')
        errors[label] = np.asarray([row['error_deg'] for row in scored])

    primary = np.asarray([row['primary'] for row in rows])
    confirmation = np.asarray([row['confirmation'] for row in rows])
    comparisons = (('portrait', 'raw_fusion'), ('raw_fusion', 'corneal_fusion'),
                   ('portrait', 'corneal_fusion'))
    results = {}
    for name, mask in (('primary', primary), ('alternate', ~primary),
                       ('primary_confirmation', primary & confirmation)):
        effects = {}
        for base, alternative in comparisons:
            effect = person_effect(rows, errors[base] - errors[alternative], mask)
            effect['people_improved'] = sum(gain > 0 for gain in effect['person_median_gain_deg'].values())
            effects[f'{alternative}_vs_{base}'] = effect
        results[name] = {
            'median_error_deg': {label: float(np.median(error[mask])) for label, error in errors.items()},
            'paired_gain_deg': effects,
        }
    return results


def run(output, reference, earlier, bases):
    data = read_plan(reference, output)
    plan = read_json(data.plan / 'provenance.json')
    original = read_json(reference / 'direct' / 'runs' / 'frozen' / 'combined' / 'protocol.json')
    if original['plan'] != plan['signature'] or original['checkpoint'] != lighting.REVISION:
        raise ValueError('The head or row plan does not match the published corneal fusion fit')
    if original['phases'] != [['base', 20, .0003]] or original['batch'] != lighting.BATCH:
        raise ValueError('The frozen head training schedule differs from the published run')
    control = dict(original, raw_control_code=file_hash(__file__), trainer_code=file_hash(lighting.__file__),
                   eye_input='identical retained RGB samples in native camera coordinates, '
                             'tight per-take boxes letterboxed to 336 x 336, zero fill outside support')
    previous = output / 'control-protocol.json'
    if previous.exists() and read_json(previous) != control:
        raise ValueError('Control protocol changed. Use a fresh output directory.')
    for name in data.groups:
        for side in (0, 1):
            if not (bases / name / f'eye-{side}-native.npz').is_file():
                raise FileNotFoundError(f'Missing native data for {name}, eye {side}')
    # Allocate for all three views even if a compatible portrait cache is available.
    cache = output / 'direct' / 'features'
    missing = sum(len(indices) for name, indices in data.groups.items() if not (cache / name).is_dir())
    if missing * 3 * (SIZE // 16) ** 2 * 768 * 2 > disk_usage(output).free:
        raise ValueError('Insufficient space for the remaining frozen feature caches')
    write_json(previous, control)

    with gpu_lane():
        network = lighting.backbone() if missing else None
        for index, (name, indices) in enumerate(data.groups.items(), 1):
            cache_take(cache / name, data, name, indices, bases, earlier, network, plan)
            if index % 10 == 0 or index == len(data.groups):
                print(f'Raw-eye features ready for {index}/{len(data.groups)} takes', flush=True)
        del network
        torch.cuda.empty_cache()
        lighting.train(data, 'frozen', 'combined', original['micro'])
    write_json(output / 'paired-control.json', {'protocol': control, 'results': paired_summary(data, reference)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('work/faceolat-raw-control'))
    parser.add_argument('--reference', type=Path, default=faceolat_full.RUN)
    parser.add_argument('--earlier', type=Path, default=lighting.EXPERIMENT)
    parser.add_argument('--bases', type=Path, default=faceolat_full.DATA / 'bases')
    args = parser.parse_args()
    if args.output.resolve() in (args.reference.resolve(), args.earlier.resolve()):
        parser.error('Choose a separate output directory for the raw-eye control')
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('high')
    with workspace_lock(args.output):
        run(args.output, args.reference, args.earlier, args.bases)


if __name__ == '__main__':
    main()
