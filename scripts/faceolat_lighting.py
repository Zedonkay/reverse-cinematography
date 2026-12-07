"""Train matched light estimators on native FaceOLAT and Laval composites."""

import argparse
from collections import defaultdict
from pathlib import Path
from time import monotonic, sleep

import numpy as np
from scipy.spatial import SphericalVoronoi
import torch
from torch import nn

from reverse_cinematography.io import file_hash, product, read_json, workspace_lock, write_json
from reverse_cinematography.model import checkpoint, lock
from reverse_cinematography.sphere import angular
from scripts.corneal_hires_lightmatch import BATCH, Model, frozen_backbone, patch_features
from scripts.faceolat_basis import ROOT, SIZE, VIEWS, key
from scripts.lightmatch_paired_audit import MODEL, REVISION, light_weights, snapshot_download
from scripts.paper_scale_lightmatch_data import partition, sh_basis


EXPERIMENT = Path('work/faceolat/training-v1')
AMBIENT = Path('/data/ishayu/datasets/faceolat-laval-first-order')
ARMS = {'portrait': (0,), 'eyes': (1, 2), 'combined': (0, 1, 2),
        'simple-eyes': (3, 4), 'simple-combined': (0, 3, 4),
        'epipolar-eyes': (5, 6), 'epipolar-combined': (0, 5, 6),
        'matched-eyes': (5, 7), 'matched-combined': (0, 5, 7)}
STANDALONE_ARMS = ('portrait', 'eyes', 'combined')


def people_split(snapshot):
    rng = np.random.default_rng(817405)
    subjects = sorted({row['subject'] for row in snapshot if row['primary']})
    eligible = [s for s in subjects if s != '060']
    extra = sorted({row['subject'] for row in snapshot if not row['primary']} & set(eligible))
    if len(eligible) < 15:
        raise ValueError('The study requires a multi-person train, validation and test cohort')
    n = max(3, round(len(eligible)/10))
    pose = rng.permutation(extra)[:min(len(extra), (n+1)//2)].tolist()
    others = rng.permutation(sorted(set(eligible)-set(pose))).tolist()
    test = pose + others[:n-len(pose)]
    validation = others[n-len(pose):2*n-len(pose)]
    return {s: 'test' if s in test else 'val' if s in validation else 'train' for s in subjects}


def included(snapshot, split):
    return [row for row in snapshot if row['subject'] in split and (row['primary'] or split[row['subject']] == 'test')]


def groups_for(rows):
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[row['take']].append(i)
    return {take: np.asarray(indices) for take, indices in groups.items()}


def direct_plan(takes, split):
    rows, targets = [], []
    for name, (data, directions) in takes.items():
        for frame, (lamp, direction) in enumerate(zip(data['lamps'], directions, strict=True)):
            rows.append({'take': name, 'local': frame, 'person': data['subject'], 'camera': data['camera'],
                         'primary': data['primary'], 'phase': 'base' if split[data['subject']] == 'train' else split[data['subject']],
                         'lamp': lamp, 'actual': direction.tolist()})
        targets.extend(sh_basis(directions)[:, None])
    return rows, np.asarray(targets, dtype=np.float32), None


def mixed_plan(takes, split, ambient=AMBIENT):
    env_rows = read_json(ambient / 'environments.json')
    vectors = dict(zip((row['id'] for row in env_rows), np.load(ambient / 'vectors.npy'), strict=True))
    env = defaultdict(list)
    for row, phase in zip(env_rows, partition(env_rows), strict=True):
        env[phase].append(row['id'])
    people = defaultdict(list)
    extras = defaultdict(list)
    for name, (data, _) in takes.items():
        if data['primary']:
            people[split[data['subject']]].append(name)
        else:
            extras[data['subject']].append(name)
    counts = {'train': (('base', 4000), ('adaptation', 1500)), 'val': (('val', 400),), 'test': (('test', 800),)}
    rows, weights = [], []
    for phase, schedule in counts.items():
        names = people[phase]
        for idx, name in enumerate(names):
            data, directions = takes[name]
            per_person = [(part, total//len(names) + (idx < total % len(names)), env[phase])
                          for part, total in schedule]
            area = SphericalVoronoi(directions.astype(np.float64), threshold=1e-5).calculate_areas()
            desc, values = light_weights(per_person, directions, area, vectors, data['subject'])
            values = values.reshape(len(desc), 2, -1)
            peers = [name, *extras[data['subject']]] if phase == 'test' else [name]
            for peer in peers:
                other, actual = takes[peer]
                if data['lamps'] != other['lamps']:
                    raise ValueError(f'Lamp order differs for the same person: {peer}')
                for i, (d, weight) in enumerate(zip(desc, values, strict=True)):
                    truth = (weight[1] - weight[0]) @ actual
                    truth /= np.linalg.norm(truth)
                    rows.append({'take': peer, 'local': i, 'person': data['subject'], 'camera': other['camera'],
                                 'primary': other['primary'], 'phase': d['split'], 'environment': d['environment'],
                                 'draw': i, 'ratio': d['ratio'], 'actual': truth.tolist()})
                    weights.append(weight)
    return rows, None, np.asarray(weights, dtype=np.float32)


class Examples:
    def __init__(self, bases, experiment, task, snapshot, *, reuse_plan=False):
        self.bases = bases
        self.experiment = experiment
        self.task = task
        self.exposures = 1 if task == 'direct' else 2
        split = people_split(snapshot)
        takes = {}
        for row in included(snapshot, split):
            source = bases / key(row)
            if (source/'provenance.json').is_file():
                takes[key(row)] = (read_json(source/'take.json'), np.load(source/'directions.npy'))
        primary = {phase: {data['subject'] for data, _ in takes.values()
                          if data['primary'] and split[data['subject']] == phase} for phase in ('train', 'val', 'test')}
        if any(not people for people in primary.values()):
            raise ValueError(f'No views for a required split: {primary}')
        spec = {'code': file_hash(__file__), 'task': task, 'split': split,
                'takes': {name: read_json(bases/name/'provenance.json')['signature'] for name in takes}}
        if task == 'mixed':
            spec['ambient'] = read_json(AMBIENT/'provenance.json')['signature']
        self.plan = experiment/task/'plan'
        if reuse_plan:
            saved_spec = read_json(self.plan/'provenance.json')['inputs']
            if {k: v for k, v in saved_spec.items() if k != 'code'} != {k: v for k, v in spec.items() if k != 'code'}:
                raise ValueError('The inputs of the existing training plan differ')
        else:
            with product(self.plan, spec) as stage:
                if stage is not None:
                    self.write_plan(stage, takes, split)
        self.rows = read_json(self.plan/'rows.json')
        self.groups = groups_for(self.rows)
        self.targets = np.load(self.plan/'targets.npy')
        self.exposure = np.load(self.plan/'exposure.npy')
        self.weights = np.load(self.plan/'weights.npy') if task == 'mixed' else None
        self.phases = np.asarray([r['phase'] for r in self.rows])
        primary_mask = np.asarray([r['primary'] for r in self.rows])
        self.indices = {name: np.flatnonzero((self.phases == name) & (primary_mask if name != 'test' else True))
                        for name in ('base', 'adaptation', 'val', 'test')}
        self.basis = {name: np.load(bases/name/'basis.npy', mmap_mode='r') for name in self.groups}

    def write_plan(self, stage, takes, split):
        rows, targets, weights = (direct_plan if self.task == 'direct' else mixed_plan)(takes, split)
        exposure = np.empty(len(rows), np.float32)
        if targets is None:
            targets = np.empty((len(rows), 2, 9), np.float32)
        with torch.inference_mode():
            for name, indices in groups_for(rows).items():
                preview = np.load(self.bases/name/'basis.npy', mmap_mode='r')[:, 0, ::4, ::4].copy()
                rgb = torch.from_numpy(preview).cuda().float().flatten(1)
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
        print(f'{self.task}: prepared {len(rows)} samples from {len(takes)} takes', flush=True)

    def render(self, name, indices, view):
        basis = self.basis[name]
        if self.weights is None:
            local = [self.rows[i]['local'] for i in indices]
            linear = torch.from_numpy(basis[local, view].copy()).cuda().float()[:, None]
        else:
            packed = torch.from_numpy(np.ascontiguousarray(basis[:, view])).cuda().flatten(1)
            weights = torch.from_numpy(self.weights[indices]).cuda().half()
            linear = (weights @ packed).reshape(-1, 2, SIZE, SIZE, 3).float()
        return display_rgb(linear, self.exposure[indices])


def display_rgb(rgb, exposure):
    rgb = (rgb * torch.as_tensor(exposure, device='cuda')[:, None, None, None, None]).clamp_(0, 1)
    rgb = torch.where(rgb <= .0031308, 12.92*rgb, 1.055*rgb.pow(1./2.4)-.055)
    return (rgb.permute(0, 1, 4, 2, 3).contiguous()*255).round().to(torch.uint8)


def normalize(rgb):
    rgb = rgb.float()/255
    mean = rgb.new_tensor([.485, .456, .406])[None, None, :, None, None]
    std = rgb.new_tensor([.229, .224, .225])[None, None, :, None, None]
    return (rgb-mean)/std


def backbone():
    folder = Path(snapshot_download(MODEL, revision=REVISION, local_files_only=True,
                                    allow_patterns=['model.safetensors']))
    return frozen_backbone(folder/'model.safetensors')


@torch.inference_mode()
def cache_views(folder, count, exposures, network, render, spec, *, keep_pixels=False):
    with product(folder, spec) as stage:
        if stage is None:
            return
        for view in range(len(VIEWS)):
            table = np.lib.format.open_memmap(stage/f'{view}.npy', mode='w+', dtype=np.float16,
                                             shape=(count, exposures, (SIZE//16)**2, 768))
            pixels = (np.lib.format.open_memmap(stage/f'{view}-rgb.npy', mode='w+', dtype=np.uint8,
                                               shape=(count, exposures, 3, SIZE, SIZE))
                      if keep_pixels and view < 3 else None)
            for off in range(0, count, 32):
                rows = np.arange(off, min(off+32, count))
                images = render(rows, view)
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    tokens = patch_features(network, normalize(images).flatten(0, 1))
                table[rows] = tokens.reshape(len(rows), exposures, -1, 768).cpu().half().numpy()
                if pixels is not None:
                    pixels[rows] = images.cpu().numpy()
            table.flush()
            if pixels is not None:
                pixels.flush()
    print(f'{folder.parent.name}/{folder.name}: cached DINOv3 features for {count} samples', flush=True)


def cache_direct(bases, experiment, snapshot, follow):
    candidates = included(snapshot, people_split(snapshot))
    cached = set()
    network = backbone()
    while True:
        final = not follow or (bases.parent/'basis-errors.json').is_file()
        for row in candidates:
            name = key(row)
            take = bases/name
            if name in cached or not (take/'provenance.json').is_file():
                continue
            data = np.load(take/'basis.npy', mmap_mode='r')
            rgb = torch.from_numpy(data[:, 0, ::4, ::4].copy()).cuda().float().flatten(1)
            exposure = (.78 / torch.quantile(rgb, .995, dim=1).clamp_min(.05)).cpu().numpy()
            render = lambda ids, view: display_rgb(torch.from_numpy(data[ids, view].copy()).cuda().float()[:, None], exposure[ids])
            spec = {'checkpoint': REVISION, 'basis': read_json(take/'provenance.json')['signature'],
                    'code': file_hash(__file__), 'entries': len(data), 'task': 'direct'}
            cache_views(experiment/'direct/features'/name, len(data), 1, network, render, spec)
            cached.add(name)
        if final:
            break
        sleep(15)


def cache_mixed(data):
    network = backbone()
    for name, indices in data.groups.items():
        spec = {'checkpoint': REVISION, 'plan': read_json(data.plan/'provenance.json')['signature'], 'take': name}
        cache_views(data.experiment/'mixed/features'/name, len(indices), 2, network,
                    lambda ids, view: data.render(name, indices[ids], view), spec, keep_pixels=True)


class Batches:
    def __init__(self, data, mode, frozen):
        self.data, self.views, self.frozen = data, ARMS[mode], frozen
        self.keys = np.asarray([row['take'] for row in data.rows])
        self.local = np.empty(len(data.rows), np.int64)
        for indices in data.groups.values():
            self.local[indices] = np.arange(len(indices))
        self.features = {name: [np.load(data.experiment/data.task/'features'/name/f'{v}.npy', mmap_mode='r')
                                for v in self.views] for name in data.groups} if frozen else {}
        self.pixels = {name: [np.load(data.experiment/'mixed/features'/name/f'{v}-rgb.npy', mmap_mode='r')
                              for v in self.views] for name in data.groups} if not frozen and data.task == 'mixed' else {}

    def load(self, ids):
        selected = self.keys[ids]
        index = self.local[ids]
        result = []
        for j, view in enumerate(self.views):
            if self.frozen:
                value = np.empty((len(ids), self.data.exposures, (SIZE//16)**2, 768), np.float16)
                for name in np.unique(selected):
                    group = np.flatnonzero(selected == name)
                    value[group] = self.features[name][j][index[group]]
                result.append(torch.from_numpy(value).cuda())
            else:
                value = torch.empty((len(ids), self.data.exposures, 3, SIZE, SIZE), device='cuda')
                for name in np.unique(selected):
                    group = np.flatnonzero(selected == name)
                    display = (torch.from_numpy(self.pixels[name][j][index[group]].copy()).cuda()
                               if self.pixels else self.data.render(name, ids[group], view))
                    value[group] = normalize(display)
                result.append(value)
        return result


class Estimator(Model):
    def forward(self, pictures):
        exposures = pictures[0].shape[1]
        tokens = [patch_features(self.image, x.flatten(0, 1)) if self.image is not None else x.flatten(0, 1)
                  for x in pictures]
        return self.head(torch.cat(tokens, dim=1)).reshape(-1, exposures, 9)


@torch.inference_mode()
def evaluate(model, batch, indices, micro):
    model.eval()
    with torch.autocast('cuda', dtype=torch.bfloat16):
        return np.concatenate([model(batch.load(indices[i:i+micro])).cpu().numpy()
                               for i in range(0, len(indices), micro)])


def report(data, ids, estimates, directory):
    inferred = estimates[:, -1, 1:4].copy()
    if data.exposures == 2:
        inferred -= estimates[:, 0, 1:4]
    unresolved = np.linalg.norm(inferred, axis=1) < 1e-8
    inferred[unresolved] = [0., 0., 1.]
    actual = np.asarray([data.rows[i]['actual'] for i in ids])
    errors = angular(inferred, actual)
    rows = [dict(data.rows[i], error_deg=float(e)) for i, e in zip(ids, errors, strict=True)]
    primary = [r['error_deg'] for r in rows if r['primary']]
    cameras = sorted({r['camera'] for r in rows})
    write_json(directory/'scores.json', rows)
    write_json(directory/'test-report.json', {'task': data.task, 'people': len({r['person'] for r in rows}),
               'median_primary_error_deg': float(np.median(primary)), 'test_examples': len(rows),
               'median_by_camera_deg': {cam: float(np.median([r['error_deg'] for r in rows if r['camera'] == cam]))
                                        for cam in cameras}, 'unresolved': int(unresolved.sum())})


def train(data, regime, mode, micro, *, resume_at_new_micro=False, verify_resume=False, seed=607):
    directory = data.experiment/data.task/'runs'/regime/mode
    if (directory/'test-report.json').exists():
        return
    scratch = regime == 'scratch'
    phases = (('scratch', 300, .00025),) if scratch else (('base', 20, .0003),)
    if not scratch and data.task == 'mixed':
        phases += (('adaptation', 4, .0001),)
    spec = {'task': data.task, 'mode': mode, 'regime': regime, 'batch': BATCH, 'micro': micro,
            'checkpoint': None if scratch else REVISION, 'phases': [list(p) for p in phases],
            'plan': read_json(data.plan/'provenance.json')['signature'], 'code': file_hash(__file__)}
    if seed != 607:
        spec['seed'] = seed
    if resume_at_new_micro:
        protocol = read_json(directory/'protocol.json')
        ignored = {'code', 'micro'}
        if {k: v for k, v in protocol.items() if k not in ignored} != {k: v for k, v in spec.items() if k not in ignored}:
            raise ValueError('Cannot resume an incompatible training protocol')
        if not (directory/'latest.pt').is_file():
            raise ValueError('The existing run has no resumable checkpoint')
    else:
        lock(directory/'protocol.json', spec)
    torch.manual_seed(seed)
    model = Estimator(scratch).cuda()
    batch = Batches(data, mode, not scratch)
    first_eye = int(batch.views[0] == 0)
    mirrored_views = (*range(first_eye), *reversed(range(first_eye, len(batch.views))))
    targets = torch.from_numpy(data.targets).cuda()
    fresh = data.indices['adaptation']
    combined = np.r_[data.indices['base'], fresh]
    replay = np.random.default_rng(207).choice(data.indices['base'], min(2000, len(data.indices['base'])), replace=False)
    adapted = np.r_[replay, fresh]
    is_fresh = torch.from_numpy(data.phases == 'adaptation').cuda()
    latest = directory/'latest.pt'
    history, best = [], {}
    saved = None
    if latest.is_file():
        # Existing cosine-schedule checkpoints may contain a NumPy float64 learning rate.
        scalar = (np.core.multiarray.scalar, 'numpy.core.multiarray.scalar')
        with torch.serialization.safe_globals([scalar, np.dtype, type(np.dtype('float64'))]):
            saved = torch.load(latest, weights_only=True, map_location='cpu')
        model.load_state_dict(saved['model'])
        history, best = saved['history'], saved['best']
    if resume_at_new_micro:
        val = data.indices['val']
        previous_micro = history[-1].get('microbatch', protocol['micro'])
        predicted = evaluate(model, batch, val, previous_micro)
        score = float(np.mean((predicted-data.targets[val])**2))
        expected = history[-1]['val_sh_mse']
        if not np.isclose(score, expected, rtol=1e-6, atol=1e-7):
            raise ValueError(f'Checkpoint validation failed to reproduce: {score} vs {expected}')
        print(f'Verified saved validation loss at epoch {len(history)}: {score:.8f}', flush=True)
        if verify_resume:
            return
        write_json(directory/'throughput-resume.json', {'completed_epochs': len(history), 'microbatch': micro,
                                                       'effective_batch': BATCH, 'validation_mse': score})
    for phase, epochs, lr in phases:
        done = sum(row['phase'] == phase for row in history)
        if done >= epochs:
            continue
        train_ids = {'base': data.indices['base'], 'adaptation': adapted, 'scratch': combined}[phase]
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=.05 if scratch else .01, fused=True)
        if done:
            opt.load_state_dict(saved['optimizer'])
        elif phase == 'adaptation':
            model.load_state_dict(torch.load(directory/'best-base.pt', weights_only=True, map_location='cpu'))
        for epoch in range(done, epochs):
            start = monotonic()
            rng = np.random.default_rng([seed, epoch])
            order = rng.permutation(train_ids)
            if scratch:
                opt.param_groups[0]['lr'] = float(lr*((epoch+1)/5 if epoch < 5 else .01+.99*(1+np.cos(np.pi*(epoch-5)/(epochs-5)))/2))
            model.train()
            for offset in range(0, len(order), BATCH):
                block = order[offset:offset+BATCH]
                opt.zero_grad(set_to_none=True)
                for off in range(0, len(block), micro):
                    ids = block[off:off+micro]
                    images = batch.load(ids)
                    truth = targets[ids]
                    if scratch:
                        mirror = rng.random(len(ids)) < .5
                        unmirrored = [image[mirror].flip(-1) for image in images]
                        for image, source in zip(images, mirrored_views, strict=True):
                            image[mirror] = unmirrored[source]
                        truth[mirror] *= truth.new_tensor([1, -1, 1, 1, -1, 1, 1, -1, 1])
                    with torch.autocast('cuda', dtype=torch.bfloat16):
                        estimates = model(images)
                    square = (estimates-truth).square()
                    loss = torch.where(is_fresh[ids], square[..., :4].mean((1, 2)), square.mean((1, 2)))
                    (loss.sum()/len(block)).backward()
                nn.utils.clip_grad_norm_(model.parameters(), 2.)
                opt.step()
            val = data.indices['val']
            predicted = evaluate(model, batch, val, micro)
            mse = float(np.mean((predicted-data.targets[val])**2))
            if not np.isfinite(mse):
                raise ValueError('Non-finite validation loss')
            if mse < best.get(phase, np.inf):
                best[phase] = mse
                checkpoint(directory/f'best-{phase}.pt', model.state_dict())
            history.append({'phase': phase, 'epoch': epoch+1, 'val_sh_mse': mse,
                            'microbatch': micro, 'seconds': monotonic()-start})
            checkpoint(latest, {'model': model.state_dict(), 'optimizer': opt.state_dict(), 'history': history, 'best': best})
            write_json(directory/'history.json', history)
            print(f'{data.task} {regime}/{mode} {phase} {epoch+1}/{epochs}: validation SH MSE {mse:.6f}', flush=True)
    model.load_state_dict(torch.load(directory/f'best-{phases[-1][0]}.pt', weights_only=True, map_location='cpu'))
    ids = data.indices['test']
    report(data, ids, evaluate(model, batch, ids, micro), directory)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operation', choices=('cache-direct', 'run', 'resume-mixed-scratch'))
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--experiment', type=Path, default=EXPERIMENT)
    parser.add_argument('--follow', action='store_true')
    parser.add_argument('--microbatch', type=int, default=48)
    parser.add_argument('--verify-resume', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('high')
    snapshot = read_json(args.root/'first-cohort.json')
    bases = args.root/'bases'
    if args.operation == 'resume-mixed-scratch':
        if not 1 <= args.microbatch <= BATCH:
            parser.error(f'Microbatch must be between 1 and {BATCH}.')
        data = Examples(bases, args.experiment, 'mixed', snapshot, reuse_plan=True)
        if args.verify_resume:
            train(data, 'scratch', 'combined', args.microbatch, resume_at_new_micro=True, verify_resume=True)
        else:
            with workspace_lock(args.experiment/'run-lock'):
                train(data, 'scratch', 'combined', args.microbatch, resume_at_new_micro=True)
        return
    with workspace_lock(args.experiment/f'{args.operation}-lock'):
        if args.operation == 'cache-direct':
            cache_direct(bases, args.experiment, snapshot, args.follow)
            write_json(args.experiment/'direct/cache-complete.json', {'ready': True})
            return
        direct = Examples(bases, args.experiment, 'direct', snapshot,
                          reuse_plan=(args.experiment/'direct/plan/provenance.json').is_file())
        for mode in ARMS:
            train(direct, 'frozen', mode, 16)
        mixed = Examples(bases, args.experiment, 'mixed', snapshot,
                         reuse_plan=(args.experiment/'mixed/plan/provenance.json').is_file())
        cache_mixed(mixed)
        for mode in ARMS:
            train(mixed, 'frozen', mode, 16)
        for data in (direct, mixed):
            for mode in STANDALONE_ARMS:
                train(data, 'scratch', mode, 8)


if __name__ == '__main__':
    main()
