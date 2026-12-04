"""Rerun the FaceOLAT lighting matrix on the full released cohort and verified Laval HDR."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from pathlib import Path
import shutil
import sys
from time import sleep

import cv2
import mediapipe as mp
import numpy as np
from scipy.spatial.transform import Rotation
import torch

from reverse_cinematography.io import file_hash, product, read_json, workspace_lock, write_json
from reverse_cinematography.sphere import RGB, xyz
from scripts import faceolat_lighting as lighting
from scripts.faceolat_basis import EXTRA, ROOT as FIRST, SIZE, VIEWS, cohort, key, stage_take
from scripts.faceolat_compute import gpu_lane
from scripts.faceolat_lighting_report import summarize
from scripts.paper_scale_lightmatch_data import sh_basis


DATA = Path('/data/ishayu/datasets/faceolat-lighting-full')
RUN = Path('work/faceolat/training-full')
HDR = Path('/data/ishayu/datasets/faceolat-laval-hdr-cache')
RESTORED = Path('/data/ishayu/datasets/faceolat-native/recovered-primary.json')


def exact_ambient(output):
    catalogs = ('indoor', 'outdoor')
    prior = read_json(lighting.AMBIENT/'environments.json')
    expected = {(r['catalog'], r['member']): r for r in prior}
    manifests = {c: read_json(HDR/c/'provenance.json')['signature'] for c in catalogs}
    spec = {'code': file_hash(__file__), 'verified_hdr': manifests, 'previous_split_catalog': file_hash(lighting.AMBIENT/'environments.json'),
            'lighting': 'normalized first-order luminance SH integrated at the full verified 1024×512 HDR grid'}
    with product(output, spec) as stage:
        if stage is None:
            return
        width, height = 1024, 512
        az = ((np.arange(width)+.5)/width-.5)*2*np.pi
        el = (.5-(np.arange(height)+.5)/height)*np.pi
        directions = xyz(az[None, :], el[:, None]).reshape(-1, 3)
        area = np.broadcast_to(np.cos(el)[:, None], (height, width)).ravel()
        rows, vectors = [], []
        for catalog in catalogs:
            for source in read_json(HDR/catalog/'environments.json'):
                reference = expected.pop((catalog, source['member']))
                file = Path(source['path'])
                if reference['source_sha256'] != source['source_sha256'] or file_hash(file) != source['sha256']:
                    raise ValueError(f'Laval integrity mismatch for {source["member"]}')
                pixels = cv2.imread(str(file), cv2.IMREAD_UNCHANGED)
                if pixels is None or pixels.shape != (height, width, 3) or not np.isfinite(pixels).all():
                    raise ValueError(f'Invalid verified HDR image: {file}')
                energy = (np.maximum(pixels[..., ::-1], 0) @ RGB).ravel() * area
                if energy.sum() <= 0:
                    raise ValueError(f'No positive luminance: {file}')
                vector = np.sqrt(3.) * (energy @ directions) / energy.sum()
                yaw = np.deg2rad(reference['yaw_degrees'])
                vectors.append(Rotation.from_rotvec([0., yaw, 0.]).apply(vector))
                rows.append(dict(reference, verified_hdr_sha256=source['sha256']))
        if expected:
            raise ValueError(f'{len(expected)} Laval environments were missing')
        write_json(stage/'environments.json', rows)
        np.save(stage/'vectors.npy', np.asarray(vectors, dtype=np.float32))
    print(f'Integrated all {len(prior):,} verified Laval HDR environments', flush=True)


def full_snapshot(previous):
    rows = {key(row): row for row in cohort()}
    if RESTORED.is_file():
        for row in read_json(RESTORED).values():
            if row['status'] == 'complete':
                rows[key(row)] = row
    seen = {row['subject'] for row in rows.values() if row['primary']}
    for row in sorted(rows.values(), key=lambda r: (r['camera'] != 'Cam38', key(r))):
        if row['subject'] not in seen:
            row['primary'] = True
            seen.add(row['subject'])
    split = {p: role for p, role in previous.items() if p in seen}
    fresh = sorted(seen-set(split)-{'060'})
    rng = np.random.default_rng(231007)
    complete_pose = {row['subject'] for row in rows.values() if not row['primary']}
    with_pose = rng.permutation(sorted(complete_pose & set(fresh))).tolist()
    test = set(with_pose[:min(12, len(with_pose))])
    others = rng.permutation(sorted(set(fresh)-test)).tolist()
    test.update(others[:max(0, 16-len(test))])
    validation = set([p for p in others if p not in test][:9])
    for p in seen-set(split):
        split[p] = 'test' if p in test else 'val' if p in validation else 'train'
    return sorted(rows.values(), key=lambda r: (not r['primary'], key(r))), split, sorted(test)


class Basis:
    def __init__(self, folder):
        full = folder/'basis.npy'
        self.dense = np.load(full, mmap_mode='r') if full.is_file() else None
        self.values = []
        if self.dense is None:
            with np.load(folder/'support.npz') as packed:
                self.support = [packed[str(i)] for i in range(len(VIEWS))]
            self.values = [np.load(folder/f'view-{v}.npy', mmap_mode='r') for v in range(len(VIEWS))]

    def read(self, view):
        if self.dense is not None:
            return self.dense[:, view].reshape(-1, SIZE**2, 3), None
        indices = self.support[view]
        return self.values[view], indices if len(indices) < SIZE**2 else None

    def render(self, view, ids, weights=None):
        pixels, support = self.read(view)
        if weights is None:
            linear = torch.from_numpy(pixels[ids].copy()).cuda().float()[:, None]
        else:
            source = torch.from_numpy(pixels.copy()).cuda().flatten(1)
            linear = (torch.from_numpy(weights).cuda().half() @ source).reshape(len(weights), 2, -1, 3).float()
        if support is not None:
            filled = torch.zeros(*linear.shape[:2], SIZE**2, 3, device='cuda')
            filled[:, :, support] = linear
            linear = filled
        return linear.reshape(*linear.shape[:2], SIZE, SIZE, 3)

    def preview(self):
        return self.read(0)[0].reshape(-1, SIZE, SIZE, 3)[:, ::4, ::4].copy()


class Examples:
    def __init__(self, root, experiment, task, snapshot, split, fresh, ambient):
        self.bases, self.experiment, self.task = root/'bases', experiment, task
        self.exposures = 1 if task == 'direct' else 2
        self.plan = experiment/task/'plan'
        takes = {}
        for row in lighting.included(snapshot, split):
            folder = self.bases/key(row)
            if (folder/'provenance.json').is_file():
                saved = read_json(folder/'take.json')
                takes[key(row)] = dict(saved, primary=row['primary']), np.load(folder/'directions.npy')
        names = {split[r['subject']] for r, _ in takes.values() if r['primary']}
        if names != {'train', 'val', 'test'}:
            raise ValueError(f'Incomplete identity split: {names}')
        self.basis = {name: Basis(self.bases/name) for name in takes}
        spec = {'code': file_hash(__file__), 'task': task, 'split': split, 'confirmation_people': fresh,
                'takes': {name: read_json(self.bases/name/'provenance.json')['signature'] for name in takes}}
        if task == 'mixed':
            spec['ambient'] = read_json(ambient/'provenance.json')['signature']
        with product(self.plan, spec) as stage:
            if stage is not None:
                self.build(stage, takes, split, fresh, ambient)
        self.rows = read_json(self.plan/'rows.json')
        self.groups = lighting.groups_for(self.rows)
        self.targets = np.load(self.plan/'targets.npy')
        self.exposure = np.load(self.plan/'exposure.npy')
        self.weights = np.load(self.plan/'weights.npy') if task == 'mixed' else None
        self.phases = np.asarray([r['phase'] for r in self.rows])
        primary = np.asarray([r['primary'] for r in self.rows])
        self.indices = {name: np.flatnonzero((self.phases == name) & (primary if name != 'test' else True))
                        for name in ('base', 'adaptation', 'val', 'test')}

    def build(self, stage, takes, split, fresh, ambient):
        rows, targets, weights = (lighting.direct_plan(takes, split) if self.task == 'direct'
                                  else lighting.mixed_plan(takes, split, ambient))
        for row in rows:
            row['confirmation'] = row['person'] in fresh
        exposure = np.empty(len(rows), np.float32)
        if targets is None:
            targets = np.empty((len(rows), 2, 9), np.float32)
        with torch.inference_mode():
            for name, indices in lighting.groups_for(rows).items():
                rgb = torch.from_numpy(self.basis[name].preview()).cuda().float().flatten(1)
                if weights is not None:
                    rgb = torch.from_numpy(weights[indices, 1]).cuda() @ rgb
                exposure[indices] = (.78 / torch.quantile(rgb, .995, dim=1).clamp_min(.05)).cpu().numpy()
                if weights is not None:
                    targets[indices] = (weights[indices] @ sh_basis(takes[name][1])) * exposure[indices, None, None]
        write_json(stage/'rows.json', rows)
        write_json(stage/'split.json', split)
        np.save(stage/'targets.npy', targets)
        np.save(stage/'exposure.npy', exposure)
        if weights is not None:
            np.save(stage/'weights.npy', weights)
        print(f'{self.task}: prepared {len(rows)} examples across {len(takes)} takes', flush=True)

    def render(self, name, indices, view):
        local = [self.rows[i]['local'] for i in indices]
        weights = None if self.weights is None else self.weights[indices]
        return lighting.display_rgb(self.basis[name].render(view, local, weights), self.exposure[indices])


def init_basis_worker():
    global basis_mesh, basis_segment
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    sys.path.insert(0, str(Path('work/real-data-pilot').resolve()))
    from split_limbus_models import load_ellseg

    basis_mesh = mp.solutions.face_mesh.FaceMesh(static_image_mode=True, refine_landmarks=True, max_num_faces=1)
    basis_segment = load_ellseg()


@torch.inference_mode()
def build_basis(job):
    row, output, decoders = job
    name = key(row)
    try:
        stage_take(row, output, basis_mesh, basis_segment, decoders, compact=True)
    except (OSError, ValueError, RuntimeError) as exc:
        print(f'{name}: {exc}', flush=True)
        return name, str(exc)
    print(f'{name}: full-cohort basis ready', flush=True)
    return name, None


def prepare_bases(snapshot, split, root, *, workers=2, decoders=4, finalized=True):
    with workspace_lock(root/'basis-stage-lock', sections=('../bases',)):
        (root/'bases').mkdir(exist_ok=True)
        pending = []
        for row in lighting.included(snapshot, split):
            name = key(row)
            output = root/'bases'/name
            old = FIRST/'bases'/name
            if not output.exists() and (old/'take.json').is_file():
                if read_json(old/'take.json')['source'] == row['source']:
                    output.symlink_to(old.resolve(), target_is_directory=True)
            if (output/'take.json').is_file() and read_json(output/'take.json')['source'] == row['source']:
                continue
            pending.append((row, output, decoders))
        print(f'Full-cohort basis staging: {len(pending)} new takes, {workers} parallel take workers', flush=True)
        errors = {}
        if pending:
            with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn'),
                                     initializer=init_basis_worker) as pool:
                for name, error in pool.map(build_basis, pending):
                    if error is not None:
                        errors[name] = error
        write_json(root/('basis-errors.json' if finalized else 'basis-warm-errors.json'), errors)


def direct_feature(root, experiment, name, network):
    take = root/'bases'/name
    target = experiment/'direct/features'/name
    old = lighting.EXPERIMENT/'direct/features'/name
    basis = read_json(take/'provenance.json')['signature']
    with workspace_lock(experiment/'direct/cache-locks'/name):
        if (target/'provenance.json').is_file():
            return
        samples = Basis(take)
        count = len(samples.preview())
        if (old/'provenance.json').is_file():
            spec = read_json(old/'provenance.json')['inputs']
            if spec['basis'] == basis and spec['checkpoint'] == lighting.REVISION and spec['entries'] == count:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.symlink_to(old.resolve(), target_is_directory=True)
                return
        with torch.inference_mode():
            rgb = torch.from_numpy(samples.preview()).cuda().float().flatten(1)
            exposure = (.78 / torch.quantile(rgb, .995, dim=1).clamp_min(.05)).cpu().numpy()
        spec = {'checkpoint': lighting.REVISION, 'basis': basis, 'entries': count, 'task': 'direct'}
        lighting.cache_views(target, count, 1, network,
                             lambda ids, view: lighting.display_rgb(samples.render(view, ids), exposure[ids]), spec)


def warm_direct_features(root, experiment, newest_first=False):
    network = lighting.backbone()
    cached = set()
    while True:
        ready = (root/'basis-errors.json').is_file()
        candidates = sorted((root/'bases').glob('*/provenance.json'))
        if newest_first:
            candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        for take in candidates:
            name = take.parent.name
            if name not in cached:
                direct_feature(root, experiment, name, network)
                cached.add(name)
        if ready:
            print(f'Direct features ready for {len(cached)} calibrated takes', flush=True)
            return
        sleep(10)


def frozen_cache(data):
    network = lighting.backbone()
    for name, indices in data.groups.items():
        target = data.experiment/data.task/'features'/name
        if data.task == 'direct':
            direct_feature(data.bases.parent, data.experiment, name, network)
            continue
        spec = {'checkpoint': lighting.REVISION, 'plan': read_json(data.plan/'provenance.json')['signature'], 'take': name}
        lighting.cache_views(target, len(indices), data.exposures, network,
                             lambda ids, view: data.render(name, indices[ids], view), spec, keep_pixels=data.task == 'mixed')


def camera_roster_ready(people):
    views = read_json(EXTRA/'view-cohort.json')
    terminal = {'complete', 'no complete take', 'no released calibration'}
    return all(views.get(p, {}).get(c, {}).get('status') in terminal
               for p in people for c in ('Cam39', 'Cam08', 'Cam38'))


def wait_for_catalog():
    while not all((HDR/catalog/'provenance.json').is_file() for catalog in ('indoor', 'outdoor')):
        sleep(15)


def run(root, experiment, workers=4, decoders=3):
    old = lighting.EXPERIMENT
    ambient = root/'verified-ambient'
    snapshot_file = root/'first-cohort.json'
    if not snapshot_file.is_file():
        rows, split, fresh = full_snapshot(read_json(old/'direct/plan/split.json'))
        priority = root/'priority-identity-plan.json'
        if priority.is_file():
            provisional = read_json(priority)
            split.update(provisional['split'])
            fresh = provisional['confirmation_people']
        write_json(root/'identity-plan.json', {'split': split, 'confirmation_people': fresh})
        write_json(snapshot_file, rows)
    snapshot = read_json(snapshot_file)
    roles = read_json(root/'identity-plan.json')
    split, fresh = roles['split'], roles['confirmation_people']
    (root/'bases').mkdir(parents=True, exist_ok=True)
    if not (root/'basis-errors.json').is_file():
        prepare_bases(snapshot, split, root, workers=workers, decoders=decoders)
    # The verified Laval catalog only gates the mixed lighting task.
    for task in ('direct', 'mixed'):
        if task == 'mixed':
            wait_for_catalog()
            with workspace_lock(root/'ambient-stage-lock'):
                exact_ambient(ambient)
        with gpu_lane():
            data = Examples(root, experiment, task, snapshot, split, fresh, ambient)
            if any(not (experiment/task/'runs/frozen'/arm/'test-report.json').is_file() for arm in lighting.ARMS):
                frozen_cache(data)
        for arm in lighting.ARMS:
            with gpu_lane():
                lighting.train(data, 'frozen', arm, 64)
            summarize(experiment, root)
        if task == 'direct':
            # These tokens are regenerated from the retained bases. The first-run source links are preserved.
            cache = experiment/task/'features'
            if cache.is_dir():
                shutil.rmtree(cache)
        for arm in lighting.STANDALONE_ARMS:
            with gpu_lane():
                lighting.train(data, 'scratch', arm, 48)
            summarize(experiment, root)
    write_json(experiment/'complete.json', {'complete': True, 'planned_people': len(split), 'confirmation_people': len(fresh)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=DATA)
    parser.add_argument('--experiment', type=Path, default=RUN)
    parser.add_argument('--warm-bases', action='store_true', help='Stage available takes before finalizing the cohort.')
    parser.add_argument('--warm-direct-features', action='store_true')
    parser.add_argument('--newest-first', action='store_true', help='Start with the latest bases when encoding features.')
    parser.add_argument('--ambient-only', action='store_true')
    parser.add_argument('--basis-workers', type=int, default=4)
    parser.add_argument('--decode-workers', type=int, default=3)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('high')
    if args.warm_bases:
        snapshot, split, _ = full_snapshot(read_json(lighting.EXPERIMENT/'direct/plan/split.json'))
        prepare_bases(snapshot, split, args.root, workers=args.basis_workers, decoders=args.decode_workers,
                      finalized=False)
        return
    if args.warm_direct_features:
        warm_direct_features(args.root, args.experiment, args.newest_first)
        return
    if args.ambient_only:
        wait_for_catalog()
        with workspace_lock(args.root/'ambient-stage-lock'):
            exact_ambient(args.root/'verified-ambient')
        return
    with workspace_lock(args.experiment/'lock'):
        priority = args.root/'priority-subjects.json'
        if priority.is_file() and not (args.root/'first-cohort.json').is_file():
            print('Waiting for the planned held-out camera takes; basis and feature prefetch run independently', flush=True)
            while not camera_roster_ready(read_json(priority)):
                sleep(15)
        run(args.root, args.experiment, args.basis_workers, args.decode_workers)


if __name__ == '__main__':
    main()
