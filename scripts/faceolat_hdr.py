"""Cross lighting tasks with matched ViT and corneal imaging conditions."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path
from time import monotonic

import cv2
import numpy as np
import timm
import torch
from torch import nn
from torch.nn import functional as F

from reverse_cinematography.io import file_hash, product, read_json, workspace_lock, write_json
from reverse_cinematography.model import checkpoint, lock
from reverse_cinematography.sphere import RGB
from scripts import faceolat_hdr_data as data
from scripts.faceolat_basis import ROOT, SIZE
from scripts.faceolat_compute import gpu_lane
from scripts.faceolat_lighting import ARMS, REVISION, STANDALONE_ARMS, backbone, display_rgb, normalize, patch_features

RUN = Path('work/faceolat/training-hdr')
DEMO = Path('work/film-stills/faceolat-demo/hdr')
ARMS_TO_RUN = tuple(('frozen', mode) for mode in ARMS) + tuple(('scratch', mode) for mode in STANDALONE_ARMS)
PUBLISHED_CACHE_CODE = 'bcc9f62af3529dc647b7650ae55d9a8a73808de995ab7a3f168ada83b6a00dfe'
TASKS = ('hdr', 'direction')
PATCH, POOL, WIDTH = 8, 7, 160
COMPRESS = 8.


def pool(tokens):
    side = SIZE // 16
    grid = tokens.transpose(1, 2).reshape(len(tokens), -1, side, side)
    return F.avg_pool2d(grid, side//POOL).flatten(2).transpose(1, 2)


class PanoramaViT(nn.Module):
    def __init__(self, scratch, views, task='hdr'):
        super().__init__()
        self.views = views
        self.task = task
        self.encoder = (timm.create_model('deit_tiny_patch16_224', img_size=SIZE, pretrained=False,
                                          num_classes=0, drop_path_rate=.1) if scratch else None)
        if self.encoder is not None:
            self.encoder.set_grad_checkpointing(True)
        self.project = nn.Linear(192 if scratch else 768, WIDTH)
        self.token_position = nn.Parameter(torch.randn(POOL**2, WIDTH)*.02)
        self.view_position = nn.Parameter(torch.randn(8, WIDTH)*.02)
        self.height = data.HEIGHT//PATCH
        self.width = data.WIDTH//PATCH
        self.query = nn.Parameter(torch.randn(self.height*self.width, WIDTH)*.02)
        layer = nn.TransformerDecoderLayer(WIDTH, 5, WIDTH*4, dropout=.1, activation='gelu',
                                           batch_first=True, norm_first=True)
        self.decoder = nn.TransformerDecoder(layer, 2, norm=nn.LayerNorm(WIDTH))
        self.output = nn.Linear(WIDTH, PATCH*PATCH*3 if task == 'hdr' else 3)

    def forward(self, images):
        if self.encoder is not None:
            images = [pool(patch_features(self.encoder, x)) for x in images]
        tokens = [self.project(x) + self.token_position + self.view_position[v]
                  for v, x in zip(self.views, images, strict=True)]
        h = self.decoder(self.query.expand(len(images[0]), -1, -1), torch.cat(tokens, dim=1))
        if self.task == 'direction':
            return F.normalize(self.output(h.mean(1)).float(), dim=1)
        patches = self.output(h).reshape(-1, self.height, self.width, PATCH, PATCH, 3)
        canvas = patches.permute(0, 1, 3, 2, 4, 5).reshape(-1, data.HEIGHT, data.WIDTH, 3)
        return F.softplus(canvas.float()).clamp_max(12)


def decode(log_radiance):
    return torch.expm1(log_radiance)/COMPRESS


HDR_METRICS = ('log_map_mae', 'log_probe_mae', 'log_energy_error', 'brightest_direction_error_deg', 'native_log_map_mae')
DIRECTION_METRICS = ('brightest_direction_error_deg',)


class Objective:
    def __init__(self, device, task):
        grid, area = data.sphere_grid(data.HEIGHT, data.WIDTH)
        ray = grid.reshape(-1, 3)
        self.area = torch.from_numpy(area/area.sum()).to(device=device, dtype=torch.float32)
        az, el = np.meshgrid(np.arange(-180, 180, 45), np.array([-60, -25, 10, 45, 80]))
        normals = data.xyz(np.deg2rad(az.ravel()), np.deg2rad(el.ravel()))
        cos = normals @ ray.T
        diffuse = cos.clip(0)
        specular = np.exp((cos-1)*35)
        kernels = np.concatenate([diffuse, specular])*area.ravel()
        kernels /= kernels.sum(axis=1, keepdims=True)
        self.probes = torch.from_numpy(kernels.T).to(device=device, dtype=torch.float32)
        self.luma = torch.tensor(RGB, device=device)
        self.rays = torch.from_numpy(ray).to(device=device, dtype=torch.float32)
        self.task = task
        self.keys = HDR_METRICS if task == 'hdr' else DIRECTION_METRICS

    def brightest(self, radiance, covered):
        luminance = (radiance @ self.luma).masked_fill(~covered, -torch.inf)
        return self.rays[luminance.flatten(1).argmax(1)]

    def errors(self, pred, truth, fov):
        linear = decode(pred)
        weight = fov*self.area
        weight = weight/weight.sum((1, 2), keepdim=True)
        diff = (pred-torch.log1p(COMPRESS*truth)).abs().mean(-1)
        pixels = (diff*weight).sum((1, 2))
        probe_support = fov.flatten(1) @ self.probes
        def render(radiance):
            masked = (radiance*fov[..., None]).flatten(1, 2).transpose(1, 2)
            return torch.log1p(COMPRESS*(masked @ self.probes)/probe_support[:, None].clamp_min(1e-6))
        keep = probe_support >= .10
        probes = ((render(linear)-render(truth)).abs().mean(1)*keep).sum(1)/keep.sum(1).clamp_min(1)
        lum_pred, lum_truth = linear @ self.luma, truth @ self.luma
        energy = ((lum_pred*weight).sum((1, 2))+1e-5).log() - ((lum_truth*weight).sum((1, 2))+1e-5).log()
        return pixels, probes, energy.abs()

    def __call__(self, pred, truth, fov):
        if self.task == 'direction':
            axis = self.brightest(truth, fov > 0)
            return 1-(pred*axis).sum(1).clamp(-1, 1)
        pixels, probes, energy = self.errors(pred, truth, fov)
        return pixels + .25*probes + .08*energy

    def measure(self, pred, truth, fov, native):
        primary = self.brightest(truth, fov > 0.)
        inferred = self.brightest(decode(pred), fov > 0.) if self.task == 'hdr' else pred
        angle = torch.rad2deg((primary*inferred).sum(1).clamp(-1, 1).acos())
        if self.task == 'direction':
            return angle[:, None]
        pixels, probes, energy = self.errors(pred, truth, fov)
        weight = native*self.area
        diff = (pred-torch.log1p(COMPRESS*truth)).abs().mean(-1)
        native_error = (diff*weight).sum((1, 2))/weight.sum((1, 2))
        return torch.stack([pixels, probes, energy, angle, native_error], 1)


@torch.inference_mode()
def cache_features(plan, cache, runs):
    models = {view for _, mode in runs for view in ARMS[mode]}
    pixels = {view for regime, mode in runs if regime == 'scratch' for view in ARMS[mode]}
    spec = {'code': file_hash(__file__), 'examples': read_json(plan/'provenance.json')['signature'],
            'pool': POOL, 'views': sorted(models), 'pixels': sorted(pixels), 'backbone': REVISION}
    if cache.is_dir():
        prior = read_json(cache/'provenance.json')['inputs']
        if prior == {**spec, 'code': PUBLISHED_CACHE_CODE}:
            required = {f'{v}.npy' for v in models} | {f'{v}-rgb.npy' for v in pixels}
            if not all((cache/name).is_file() for name in required):
                raise FileNotFoundError(f'Incomplete published feature cache in {cache}')
            return
    with product(cache, spec) as stage:
        if stage is None:
            return
        folders = read_json(plan/'coverage.json')['bases']
        grouped = defaultdict(list)
        for i, r in enumerate(read_json(plan/'rows.json')):
            grouped[r['take']].append(i)
        encoder = backbone()
        count = sum(map(len, grouped.values()))
        features = {v: np.lib.format.open_memmap(stage/f'{v}.npy', mode='w+', dtype=np.float16,
                                                 shape=(count, POOL**2, 768)) for v in models}
        rgb = {v: np.lib.format.open_memmap(stage/f'{v}-rgb.npy', mode='w+', dtype=np.uint8,
                                            shape=(count, 3, SIZE, SIZE)) for v in pixels}
        for i, (name, rowids) in enumerate(grouped.items(), 1):
            basis = data.Basis(Path(folders[name]))
            views = {v: data.load_view(basis, v) for v in sorted(models)}
            weights = np.load(plan/'takes'/f'{name}.npy')
            for start in range(0, len(rowids), 32):
                ids = rowids[start:start+32]
                intensity = torch.from_numpy(weights[start:start+len(ids)]).cuda().permute(2, 0, 1).half()
                portrait = data.render_view(views[0], intensity)
                exposure = (.78 / torch.quantile(portrait[:, ::4, ::4].flatten(1), .995, dim=1)
                            .clamp_min(.05)).cpu().numpy()
                for v, source in views.items():
                    image = portrait if v == 0 else data.render_view(source, intensity)
                    display = display_rgb(image[:, None], exposure)
                    if v in rgb:
                        rgb[v][ids] = display[:, 0].cpu().numpy()
                    with torch.autocast('cuda', dtype=torch.bfloat16):
                        token = pool(patch_features(encoder, normalize(display)[:, 0]))
                    features[v][ids] = token.cpu().half().numpy()
            print(f'HDR ViT inputs {i}/{len(grouped)} · {name}', flush=True)
        for table in (*rgb.values(), *features.values()):
            table.flush()


class Batches:
    def __init__(self, plan, cache, scratch, mode):
        self.rows = read_json(plan/'rows.json')
        phase = np.asarray([row['phase'] for row in self.rows])
        self.indices = {p: np.flatnonzero(phase == p) for p in ('train', 'val', 'test')}
        self.targets = np.load(plan/'targets.npy', mmap_mode='r')
        self.fov_index = np.asarray([row['fov_index'] for row in self.rows])
        self.fov = torch.from_numpy(np.load(plan/'max-fov.npy')).cuda()
        self.native = torch.from_numpy(np.load(plan/'native-fov.npy')).cuda()
        files = [cache/f'{v}-rgb.npy' if scratch else cache/f'{v}.npy' for v in ARMS[mode]]
        self.views = [np.load(f, mmap_mode='r') for f in files]
        self.scratch = scratch

    def __call__(self, index):
        values = [torch.from_numpy(x[index]).cuda() for x in self.views]
        if self.scratch:
            values = [normalize(x[:, None])[:, 0] for x in values]
        fov_ids = self.fov_index[index]
        return values, torch.from_numpy(self.targets[index]).cuda(), self.fov[fov_ids], self.native[fov_ids]


@torch.inference_mode()
def evaluate(model, batch, phase, objective, micro, representative=False):
    model.eval()
    ids = batch.indices[phase]
    measurements, validation, example = [], [], None
    for start in range(0, len(ids), micro):
        pictures, truth, fov, native = batch(ids[start:start+micro])
        with torch.autocast('cuda', dtype=torch.bfloat16):
            output = model(pictures)
        values = objective.measure(output, truth, fov, native)
        if objective.task == 'hdr':
            validation.append((values[:, 0]+.25*values[:, 1]+.08*values[:, 2]).cpu().numpy())
        else:
            validation.append(values[:, 0].cpu().numpy())
        measurements.append(values.cpu().numpy())
        if example is None and representative:
            example = {'estimate': decode(output[0]).cpu().numpy(), 'reference': truth[0].cpu().numpy(),
                       'fov': fov[0].cpu().numpy(), 'native_fov': native[0].cpu().numpy()}
    return np.concatenate(measurements), float(np.concatenate(validation).mean()), example


def metrics(values, keys):
    return dict(zip(keys, np.mean(values, 0).tolist(), strict=True))


def train(root, task, regime, mode, epochs, micro):
    folder = root/'runs'/task/regime/mode
    if (folder/'test-report.json').is_file():
        return
    plan, cache = root/'examples', root/'features'
    scratch = regime == 'scratch'
    spec = {'code': file_hash(__file__), 'examples': read_json(plan/'provenance.json')['signature'],
            'features': read_json(cache/'provenance.json')['signature'], 'task': task, 'regime': regime, 'mode': mode,
            'epochs': epochs, 'effective_batch': data.BATCH, 'microbatch': micro, 'seed': 492607}
    lock(folder/'protocol.json', spec)
    batch = Batches(plan, cache, scratch, mode)
    if len(batch.indices['train']) % data.BATCH:
        raise ValueError('Require full-size equal optimizer batches')
    torch.manual_seed(spec['seed'])
    model = PanoramaViT(scratch, ARMS[mode], task).cuda()
    objective = Objective('cuda', task)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0003, weight_decay=.05, fused=True)
    latest, best = folder/'latest.pt', folder/'best.pt'
    history, best_value = [], float('inf')
    if latest.is_file():
        state = torch.load(latest, weights_only=True, map_location='cpu')
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        history, best_value = state['history'], state['best']
    for epoch in range(len(history), epochs):
        start = monotonic()
        warmup = min(5, epochs)
        scale = (epoch+1)/warmup if epoch < warmup else .04+.96*(1+np.cos(np.pi*(epoch-warmup)/max(epochs-warmup-1, 1)))/2
        optimizer.param_groups[0]['lr'] = float((.00025 if scratch else .0003) * scale)
        roster = np.random.default_rng([spec['seed'], epoch]).permutation(batch.indices['train'])
        model.train()
        for offset in range(0, len(roster), data.BATCH):
            optimizer.zero_grad(set_to_none=True)
            for begin in range(offset, offset+data.BATCH, micro):
                ids = roster[begin:min(begin+micro, offset+data.BATCH)]
                pictures, truth, fov, _ = batch(ids)
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    predicted = model(pictures)
                (objective(predicted, truth, fov).sum()/data.BATCH).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.)
            optimizer.step()
        validation, current, _ = evaluate(model, batch, 'val', objective, micro)
        if not np.isfinite(current):
            raise ValueError('HDR validation loss has become non-finite')
        improved = current < best_value
        if improved:
            best_value = current
            checkpoint(best, model.state_dict())
        history.append(dict(epoch=epoch+1, seconds=monotonic()-start, objective=current, **metrics(validation, objective.keys)))
        checkpoint(latest, dict(model=model.state_dict(), optimizer=optimizer.state_dict(), history=history, best=best_value))
        write_json(folder/'history.json', history)
        print(f'{task}/{regime}/{mode} epoch {epoch+1}/{epochs} · validation {current:.4f}', flush=True)
    model.load_state_dict(torch.load(best, weights_only=True, map_location='cpu'))
    values, _, sample = evaluate(model, batch, 'test', objective, micro, representative=task == 'hdr')
    rows = [batch.rows[i] for i in batch.indices['test']]
    reports = {}
    for dimension in ('person', 'camera', 'catalog'):
        keys = np.asarray([r[dimension] for r in rows])
        reports[dimension] = {k: dict(count=int((keys == k).sum()), **metrics(values[keys == k], objective.keys))
                              for k in np.unique(keys)}
    write_json(folder/'scores.json', [dict(r, **dict(zip(objective.keys, v.tolist(), strict=True)))
                                     for r, v in zip(rows, values, strict=True)])
    if sample is not None:
        np.savez_compressed(folder/'held-out-example.npz', **sample)
    write_json(folder/'test-report.json', dict(task=task, overall=metrics(values, objective.keys),
                                             test_examples=len(rows), **reports))


def paired_gain(base, alternative, keys):
    def identity(row):
        return tuple(row[k] for k in ('person', 'camera', 'take', 'pair'))

    base = {identity(r): r for r in read_json(base)}
    deltas = defaultdict(list)
    seen = set()
    for r in read_json(alternative):
        key = identity(r)
        seen.add(key)
        deltas[r['person'], r['camera']].append([base[key][m]-r[m] for m in keys])
    if seen != set(base):
        raise ValueError('Compared runs were scored on different examples')
    per_camera = {c: {} for _, c in deltas}
    by_person = defaultdict(list)
    for (p, c), values in deltas.items():
        per_camera[c][p] = np.mean(values, 0)
        by_person[p].extend(values)
    rng = np.random.default_rng(6034)

    def paired(per_person):
        ordered = np.asarray(list(per_person.values()))
        bootstrap = ordered[rng.integers(len(ordered), size=(2000, len(ordered)))].mean(1)
        low, high = np.quantile(bootstrap, [.025, .975], 0)
        mean = ordered.mean(0)
        return {name: dict(mean_gain=float(mean[i]), bootstrap_95=[float(low[i]), float(high[i])],
                           improved_people=int((ordered[:, i] > 0).sum()), people=len(ordered))
                for i, name in enumerate(keys)}

    means = {k: np.mean(v, 0) for k, v in by_person.items()}
    return {'overall': paired(means), 'by_person': {k: dict(zip(keys, v.tolist(), strict=True)) for k, v in means.items()},
            'by_camera': {k: paired(v) for k, v in per_camera.items()}}


def compare(root, runs, *, output=None):
    summary = {}
    tasks = {}
    base = root/'runs'
    for regime, mode in runs:
        hdr = base/'hdr'/regime/mode/'scores.json'
        direction = base/'direction'/regime/mode/'scores.json'
        if hdr.is_file() and direction.is_file():
            tasks[f'{regime}/{mode}'] = paired_gain(hdr, direction, DIRECTION_METRICS)
        if mode == 'portrait':
            continue
        for task, target, keys in (('hdr', hdr, HDR_METRICS), ('direction', direction, DIRECTION_METRICS)):
            reference = base/task/regime/'portrait'/'scores.json'
            if reference.is_file() and target.is_file():
                summary.setdefault(task, {}).setdefault(regime, {})[mode] = paired_gain(reference, target, keys)
    write_json(output or root/'paired-comparisons.json', {'input_gains_over_portrait': summary,
                                                        'direction_head_gain_over_hdr_peak': tasks})


def matrix(root, runs, smoke):
    architecture = {'frozen': 'vit-b-16', 'scratch': 'deit-tiny-16'}
    write_json(root/'matrix.json', {
        'axes': ['task', 'architecture', 'training_regime', 'imaging_system'],
        'tasks': {'hdr': '128 × 64 relative linear RGB panorama', 'direction': 'unit vector to the brightest in-FOV cell'},
        'architectures': {'vit-b-16': 'DINOv3 ViT-B/16', 'deit-tiny-16': 'DeiT-Ti/16'},
        'training_regimes': {'frozen': 'Frozen pretrained encoder', 'scratch': 'Randomly initialized end-to-end transformer'},
        'imaging_systems': {mode: [data.VIEWS[v] for v in ARMS[mode]] for _, mode in runs},
        'fov': 'Shared union of the two calibrated ellipsoidal limbus footprints. Secondary score on traced native samples.',
        'arms': [dict(task=task, architecture=architecture[regime], training_regime=regime, imaging_system=mode,
                      output=f'runs/{task}/{regime}/{mode}',
                      effective_batch=data.BATCH, epochs=1 if smoke else 300 if regime == 'scratch' else 120)
                 for regime, mode in runs for task in TASKS],
    })


def train_job(root, task, regime, mode, smoke):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    with gpu_lane():
        train(root, task, regime, mode, 1 if smoke else 300 if regime == 'scratch' else 120,
              64 if regime == 'frozen' else 48)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=RUN)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--catalog-only', action='store_true')
    parser.add_argument('--task', choices=TASKS, help='Train only the specified task within the shared matrix.')
    parser.add_argument('--workers', type=int, default=3, help='Maximum concurrent training workers.')
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('At least one training worker is required.')
    cv2.setNumThreads(2)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('high')
    runs = (('frozen', 'combined'), ('scratch', 'combined')) if args.smoke else ARMS_TO_RUN
    with workspace_lock(args.root):
        matrix(args.root, runs, args.smoke)
        data.make_catalog(args.root/'catalog', ('outdoor',) if args.smoke else ('indoor', 'outdoor'))
        if args.catalog_only:
            return
        data.examples(args.root/'examples', args.root/'catalog', ROOT if args.smoke else data.DATA, args.smoke)
        with gpu_lane():
            cache_features(args.root/'examples', args.root/'features', runs)
        tasks = (args.task,) if args.task else TASKS
        pending = [(task, regime, mode) for regime, mode in runs for task in tasks
                   if not (args.root/'runs'/task/regime/mode/'test-report.json').is_file()]
        errors = []
        if pending:
            with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context('spawn')) as pool:
                jobs = {pool.submit(train_job, args.root, *cell, args.smoke): cell for cell in pending}
                for job in as_completed(jobs):
                    task, regime, mode = jobs[job]
                    try:
                        job.result()
                    except Exception as exc:
                        errors.append(f'{task}/{regime}/{mode}: {exc}')
                        print(errors[-1], flush=True)
                        continue
                    compare(args.root, runs)
                    if not args.smoke and task == 'hdr':
                        from scripts.film_hdr_demo import run
                        with gpu_lane():
                            run(args.root)
        if errors:
            raise RuntimeError('\n'.join(errors))
        spec = read_json(args.root/'matrix.json')
        if all((args.root/arm['output']/'test-report.json').is_file() for arm in spec['arms']):
            write_json(args.root/'complete.json', spec)


if __name__ == '__main__':
    main()
