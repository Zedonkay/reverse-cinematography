"""Compare imaging inputs on a paper-matched LightMatch C12 real-data phase."""

import argparse
from hashlib import sha256
from pathlib import Path
from time import monotonic

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
from scipy.optimize import least_squares
from scipy.spatial import SphericalVoronoi
from scipy.spatial.transform import Rotation
import timm
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file
from huggingface_hub import snapshot_download

from reverse_cinematography.io import file_hash, linear_to_srgb, product, read_json, srgb_to_linear, write_json
from reverse_cinematography.model import checkpoint, lock
from reverse_cinematography.optics import reflect
from reverse_cinematography.glints import strongest_glint
from reverse_cinematography.sphere import RGB, angles, angular, unit, xyz
from scripts.lighting_modalities import autocast, patches
from scripts.polar_calibration_audit import fold_lamp, lamp_table, upright

STUDY = Path('work/semester-project')
ROOT = STUDY / 'lightmatch-calibration'
CALIBRATION = STUDY / 'calibration-audit-replay'
MODEL = 'timm/vit_base_patch16_dinov3.lvd1689m'
REVISION = 'c6a5fb7d12bbd3cf3b0079253141c3332aaed7da'
SIZE = 336
GRID = 48
CHANNELS = ('portrait', 'nominal', 'registered', 'shuffled')
K0 = 1 / np.sqrt(4 * np.pi)
K1 = np.sqrt(3 / (4 * np.pi))


def rng_for(*parts):
    return np.random.default_rng(int.from_bytes(sha256('/'.join(parts).encode()).digest()[:8], 'little'))


def ambient_vectors(manifest):
    az = np.linspace(-np.pi, np.pi, 256, endpoint=False) + np.pi / 256
    el = (0.5 - (np.arange(128) + .5) / 128) * np.pi
    directions = xyz(az[None, :], el[:, None])
    area = np.cos(el)[:, None]
    results = {}
    for row in manifest:
        path = Path(row['path'])
        if file_hash(path) != row['sha256']:
            raise ValueError(f'Unexpected bytes for {path}')
        image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if image is None or not np.isfinite(image).all():
            raise ValueError(f'Invalid HDR image {path}')
        luminance = cv2.resize(image[..., ::-1], (256, 128), interpolation=cv2.INTER_AREA) @ RGB
        weight = np.maximum(luminance, 0) * area
        results[row['id']] = K1 / K0 * np.einsum('hw,hwc->c', weight, directions) / weight.sum()
    return results


def photo_preview(linear):
    height, width = linear.shape[:2]
    scale = SIZE / max(width, height)
    w, h = round(width * scale), round(height * scale)
    resized = cv2.resize(linear, (w, h), interpolation=cv2.INTER_AREA)
    x, y = (SIZE - w) // 2, (SIZE - h) // 2
    output = np.zeros((SIZE, SIZE, 3), dtype=np.float32)
    output[y:y + h, x:x + w] = resized
    return output.reshape(-1, 3)


def stage_light_responses(take, view, directions, lamps):
    photos, crops, balance = [], [[], []], []
    centers = np.array([np.asarray(eye['pixels_yx'])[:, ::-1].mean(axis=0) + eye['box'][:2] for eye in view['eyes']])
    middle = centers.mean(0)
    span = centers[1, 0] - centers[0, 0]
    left_outer, left_inner, right_inner, right_outer = np.rint(middle[0] + span * np.array([-.63, -.16, .16, .63])).astype(int)
    top, bottom = np.rint(middle[1] + span * np.array([.11, .62])).astype(int)
    for name, az, el in lamps:
        image = srgb_to_linear(np.asarray(upright(take / name), dtype=np.float32) / 255)
        photos.append(photo_preview(image))
        for array, eye in zip(crops, view['eyes'], strict=True):
            x0, y0, x1, y1 = eye['box']
            array.append(image[y0:y1, x0:x1].reshape(-1, 3))
        left = float((image[top:bottom, left_outer:left_inner] @ RGB).mean())
        right = float((image[top:bottom, right_inner:right_outer] @ RGB).mean())
        balance.append((right - left) / max(left + right, 1e-4))
    angles_azimuth = np.deg2rad([az for _, az, _ in lamps])
    active = np.array([fold_lamp(name) and abs(el) <= 45 for name, _, el in lamps])
    design = np.c_[directions[:, 0], np.cos(angles_azimuth) * np.sqrt(1 - directions[:, 1]**2), np.ones(len(lamps))]
    fitted = least_squares(lambda coefficients: (design @ coefficients - balance)[active], [1., 0., 0.], loss='soft_l1', f_scale=.1)
    phase = float(np.arctan2(fitted.x[1], fitted.x[0]))
    return np.asarray(photos), [np.asarray(eye) for eye in crops], phase, fitted.x.tolist()


def eye_maps(view, rotation, phase):
    photometric_yaw = Rotation.from_rotvec([0., phase, 0.])
    optical = []
    for eye in view['eyes']:
        pixels = np.asarray(eye['pixels_yx'])
        xy = pixels[:, ::-1] + eye['box'][:2]
        rays, valid = {}, {}
        for mode in ('nominal', 'registered'):
            matrix = view['K_old' if mode == 'nominal' else 'K']
            position = np.asarray(eye['old_position' if mode == 'nominal' else 'position'])
            axis = -unit(position)
            if mode == 'registered':
                minor = np.asarray(eye['minor'])
                tilt = eye['tilt']
                choices = np.c_[np.stack((minor, -minor)) * np.sin(tilt), np.full(2, -np.cos(tilt))]
                axis = choices[np.argmax(choices @ axis)]
            camera = unit(np.c_[xy, np.ones(len(xy))] @ np.linalg.inv(matrix).T)
            rays[mode], valid[mode] = reflect(camera, position, axis)
            if mode == 'registered':
                rays[mode] = rotation.apply(rays[mode])
            rays[mode] = photometric_yaw.apply(rays[mode])
        common = valid['nominal'] & valid['registered'] & (rays['nominal'][:, 2] >= 0) & (rays['registered'][:, 2] >= 0)
        if not common.any():
            raise ValueError('No common camera-ray support in an eye')
        assignments = {}
        for mode, values in rays.items():
            az, el = angles(values[common])
            row, col = np.clip(((.5 - el / np.pi)[:, None] * GRID).astype(int), 0, GRID - 1), np.clip(((.5 + az / np.pi) * GRID).astype(int), 0, GRID - 1)
            assignments[mode] = row.ravel() * GRID + col
        optical.append((eye['box'], pixels[common], rays, common, assignments))
    return optical


def eye_tiles(images, geometry, permutation):
    tiled = {mode: [] for mode in CHANNELS[1:]}
    for eye, ((x0, y0, x1, y1), pixels, _, _, bins) in zip(images, geometry, strict=True):
        image = eye.reshape(y1 - y0, x1 - x0, 3) @ RGB
        contrast = np.maximum(image - gaussian_filter(image, .9), 0)
        val, detail = image[tuple(pixels.T)], contrast[tuple(pixels.T)]
        rendered = {}
        for mode, index in bins.items():
            count = np.bincount(index, minlength=GRID**2)
            layers = [np.bincount(index, weights=layer, minlength=GRID**2) / np.maximum(1, count)
                      for layer in (val, detail)]
            rendered[mode] = np.rint(np.stack([*layers, 255 * (count > 0)], axis=-1)).astype(np.uint8).reshape(GRID, GRID, 3)
        shuffled = rendered['registered'].copy()
        has_ray = shuffled[..., 2] > 0
        # Use the same permutation for both exposures in each pair.
        indexes = rng_for(permutation, str(x0), str(y0)).permutation(has_ray.sum())
        shuffled[has_ray, :2] = shuffled[has_ray, :2][indexes]
        for mode, tile in (*rendered.items(), ('shuffled', shuffled)):
            tiled[mode].append(tile)
    return {mode: np.pad(np.concatenate(eyes, axis=1), ((GRID//2, GRID//2), (0, 0), (0, 0)))
            for mode, eyes in tiled.items()}


def light_weights(records, directions, area, vectors, person):
    samples, weights = [], []
    for split, count, environment_ids in records:
        rng = rng_for('pairs', person, split)
        for version in range(count):
            env = str(rng.choice(environment_ids))
            angle = float(rng.uniform(-np.pi, np.pi))
            v = Rotation.from_rotvec([0., angle, 0.]).apply(vectors[env])
            azimuth = float(rng.uniform(-90., 90.))
            elevation = float(rng.uniform(-30., 75.))
            lamp = xyz(*np.deg2rad([azimuth, elevation]))
            ratio = float(np.exp(rng.uniform(np.log(.5), np.log(4.))))
            ambient = area * np.maximum(0, 1 / (4*np.pi*K0) + 3 * (directions @ v) / (4*np.pi*K1))
            nearest = np.argsort(directions @ lamp)[-3:]
            key = np.zeros(len(directions))
            key[nearest] = ratio / (3 * K1)
            weights.extend([ambient, ambient + key])
            samples.append({'person': person, 'split': split, 'environment': env, 'ratio': ratio,
                            'continuous': lamp.tolist(), 'realized': unit(directions.T @ key).tolist(),
                            'mirror': split == 'train' and version % 2 == 0})
    return samples, np.asarray(weights, dtype=np.float32)


def photo_pair_linear(bases, weights):
    return [np.stack([weights @ basis[..., channel] for channel in range(3)], axis=-1) for basis in bases]


def pair_glint(linear, optical, truth):
    error = {mode: [] for mode in ('nominal', 'registered')}
    for exposure, ((x0, y0, x1, y1), pixels, rays, common, _) in zip(linear, optical, strict=True):
        image = np.maximum(exposure[1] - exposure[0], 0).reshape(y1-y0, x1-x0, 3)
        mask = np.zeros(image.shape[:2], dtype=bool)
        mask[tuple(pixels.T)] = True
        hit = strongest_glint(image, mask)
        if hit is None:
            continue
        pixel, height = hit
        if height < .018:
            continue
        point = np.linalg.norm(pixels[:, ::-1] - pixel, axis=-1).argmin()
        for mode in error:
            error[mode].append(rays[mode][common][point])
    return {mode: float(angular(unit(np.sum(views, axis=0)), truth)) if views else None for mode, views in error.items()}


def stage():
    geometry_path = CALIBRATION / 'geometry.json'
    rotation_path = CALIBRATION / 'report.json'
    maps_path = ROOT / 'polyhaven.json'
    geometry = read_json(geometry_path)
    rotation_by_person = {person: Rotation.from_rotvec(np.deg2rad(item['rotvec_deg']))
                          for item in read_json(rotation_path)['fits'] if item['mode'] == 'limbus'
                          for person in item['test_people']}
    lamps = lamp_table()
    raw_directions = xyz(*np.deg2rad([[row[1] for row in lamps], [row[2] for row in lamps]]))
    manifest = read_json(maps_path)
    # The authors did not publish a real-phase validation split. Use validation
    # pairs from training people and disjoint panorama IDs for checkpoint choice.
    train_maps = [row['id'] for row in manifest if row['partition'] == 'train']
    test_maps = [row['id'] for row in manifest if row['partition'] == 'test']
    sample_plan = [('train', 300, train_maps), ('val', 20, test_maps), ('test', 80, train_maps)]
    protocol = {'code': file_hash(__file__), 'geometry': file_hash(geometry_path), 'rotation': file_hash(rotation_path),
                'maps': file_hash(maps_path), 'count_per_person': {split: count for split, count, _ in sample_plan}}
    with product(ROOT / 'data', protocol) as output:
        if output is None:
            return
        vectors = ambient_vectors(manifest)
        count = len(geometry) * sum(count for _, count, _ in sample_plan)
        arrays = {name: np.lib.format.open_memmap(output / f'{name}.npy', 'w+', dtype=np.uint8,
                                                 shape=(count, 2, width, width, 3))
                  for name, width in [('portrait', SIZE), *[(mode, GRID*2) for mode in CHANNELS[1:]]]}
        takes = read_json(STUDY / 'paper-reproduction' / 'assets.json')['polar']['subjects']
        data, diagnostics = [], {}
        for person, view in geometry.items():
            photos, eyes, phase, values = stage_light_responses(Path(takes[person]['path']), view, raw_directions, lamps)
            directions = Rotation.from_rotvec([0., phase, 0.]).apply(raw_directions)
            optical = eye_maps(view, rotation_by_person[person], phase)
            area = SphericalVoronoi(directions).calculate_areas()
            coefficients = np.c_[np.full(len(directions), K0), K1*directions]
            samples, weights = light_weights(sample_plan, directions, area, vectors, person)
            diagnostics[person] = {'yaw_degrees': float(np.rad2deg(phase)), 'asymmetry_fit': values,
                                   'valid_eye_pixels': [int(eye[3].sum()) for eye in optical]}
            for j in range(0, len(samples), 20):
                start, stop = j, min(j + 20, len(samples))
                weights_fragment = weights[start*2:stop*2]
                rendered = photo_pair_linear((photos, *eyes), weights_fragment)
                for k in range(stop - start):
                    index = len(data)
                    metadata = samples[start + k]
                    pair = slice(k*2, (k+1)*2)
                    linear = [view[pair] for view in rendered]
                    exposure = .78 / max(float(np.quantile(linear[0][1], .995)), .05)
                    result = [np.rint(255 * linear_to_srgb(exposure * view)).astype(np.uint8) for view in linear]
                    if metadata['split'] == 'test':
                        metadata['glint_errors'] = pair_glint(linear[1:], optical, np.asarray(metadata['continuous']))
                    targets = exposure * weights_fragment[pair] @ coefficients
                    for capture in (0, 1):
                        images = {'portrait': result[0][capture].reshape(SIZE, SIZE, 3),
                                  **eye_tiles([view[capture] for view in result[1:]], optical, f'{person}/{start+k}')}
                        for name, pixels in images.items():
                            arrays[name][index, capture] = pixels[:, ::-1] if metadata['mirror'] else pixels
                    if metadata['mirror']:
                        targets[:, 1] *= -1
                    metadata['sh'] = targets.tolist()
                    data.append(metadata)
            print(person, f'{np.rad2deg(phase):.1f}° brightness yaw', len(data), 'pairs', flush=True)
        for value in arrays.values():
            value.flush()
        write_json(output / 'labels.json', data)
        write_json(output / 'calibration.json', diagnostics)


class AttentionBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.cross = nn.MultiheadAttention(512, 8, batch_first=True)
        self.attention = nn.MultiheadAttention(512, 8, batch_first=True)
        self.norm = nn.ModuleList([nn.LayerNorm(512) for _ in range(3)])
        self.mlp = nn.Sequential(nn.Linear(512, 1024), nn.GELU(), nn.Linear(1024, 512))

    def forward(self, query, patches):
        query = query + self.cross(self.norm[0](query), patches, patches, need_weights=False)[0]
        q = self.norm[1](query)
        query = query + self.attention(q, q, q, need_weights=False)[0]
        return query + self.mlp(self.norm[2](query))


class LightingHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.project = nn.Linear(768, 512)
        self.queries = nn.Parameter(torch.randn(1, 8, 512) * .02)
        self.blocks = nn.ModuleList([AttentionBlock(), AttentionBlock()])
        self.readout = nn.Sequential(nn.Linear(512, 512), nn.GELU(), nn.Linear(512, 9))

    def forward(self, pictures):
        tokens = self.project(pictures)
        queries = self.queries.expand(len(tokens), -1, -1)
        for block in self.blocks:
            queries = block(queries, tokens)
        return self.readout(queries.mean(dim=1)).float()


def features(name, source, weights):
    spec = {'data': file_hash(source), 'weights': file_hash(weights), 'code': file_hash(__file__)}
    output = ROOT / f'features-{name}'
    with product(output, spec) as destination:
        if destination is not None:
            rgb = np.load(source, mmap_mode='r')
            model = timm.create_model('vit_base_patch16_dinov3', pretrained=False, num_classes=0, img_size=SIZE)
            model.load_state_dict(load_file(weights), strict=True)
            model = model.cuda().eval()
            table = np.lib.format.open_memmap(destination / 'pairs.npy', 'w+', dtype=np.float16,
                                             shape=(len(rgb), 2, (SIZE // 16)**2, 768))
            with torch.inference_mode(), autocast('cuda'):
                for start in range(0, len(rgb), 20):
                    stop = min(start+20, len(rgb))
                    image = torch.from_numpy(rgb[start:stop].copy()).flatten(0, 1).permute(0,3,1,2).cuda().float() / 255
                    if image.shape[-1] != SIZE:
                        image = F.interpolate(image, (SIZE, SIZE), mode='bilinear', align_corners=False)
                    table[start:stop] = patches(model, image).cpu().to(torch.float16).reshape(stop-start, 2, -1, 768).numpy()
            table.flush()
            print(name, len(rgb), 'encoded pairs', flush=True)
    return np.load(output / 'pairs.npy', mmap_mode='r')


def batch(features, indices):
    return torch.from_numpy(features[indices]).cuda().float().flatten(0, 1)


@torch.inference_mode()
def predict(head, encoded, indices):
    head.eval()
    predictions = []
    with autocast('cuda'):
        for group in np.array_split(indices, max(1, (len(indices) + 15)//16)):
            predictions.append(head(batch(encoded, group))[:, :4].reshape(len(group), 2, 4).cpu().numpy())
    return np.concatenate(predictions)


def lamp_estimate(predicted):
    # Both the nine-coefficient estimate and its first-order slice encode direction in slots 1–3.
    estimate = predicted[:, 1, 1:4] - predicted[:, 0, 1:4]
    unresolved = np.linalg.norm(estimate, axis=1) < 1e-8
    estimate[unresolved] = [0., 0., 1.]
    return estimate, int(unresolved.sum())


def compare(predicted, rows):
    estimate, unresolved = lamp_estimate(predicted)
    metrics = {key: float(np.median(angular(estimate, np.array([row[key] for row in rows]))))
               for key in ('continuous', 'realized')}
    return {**metrics, 'zero_difference_count': unresolved}


def fit_head(encoded, rows, groups, epochs, directory):
    torch.manual_seed(0)
    head = LightingHead().cuda()
    truth = np.array([row['sh'] for row in rows], dtype=np.float32)
    targets = torch.from_numpy(truth).cuda()
    optimizer = torch.optim.AdamW(head.parameters(), lr=1e-4, weight_decay=.01)
    history, winners = [], {}
    for epoch in range(1, epochs+1):
        started = monotonic()
        head.train()
        enumerated = rng_for('optimizer', str(epoch)).permutation(groups['train'])
        for start in range(0, len(enumerated), 16):
            group = enumerated[start:start+16]
            optimizer.zero_grad(set_to_none=True)
            with autocast('cuda'):
                output = head(batch(encoded, group))[:, :4]
                loss = F.mse_loss(output, targets[group].reshape(-1, 4))
            loss.backward()
            optimizer.step()
        prediction = predict(head, encoded, groups['val'])
        error = float(np.mean((prediction-truth[groups['val']])**2))
        history.append(error)
        for budget in (4, epochs):
            if epoch <= budget and (budget not in winners or error < winners[budget][0]):
                winners[budget] = (error, epoch, {key: value.detach().cpu().clone() for key,value in head.state_dict().items()})
        print(directory.parent.name, directory.name, epoch, f'{error:.4f}', f'{monotonic()-started:.1f}s', flush=True)
    result = {'validation_loss': history, 'updates_per_epoch': (len(groups['train']) + 15)//16, 'test': {}}
    for budget, (_, epoch, weights) in winners.items():
        checkpoint(directory / f'best-through-{budget}.pt', {'epoch': epoch, 'weights': weights})
        head.load_state_dict(weights)
        prediction = predict(head, encoded, groups['test'])
        result['test'][str(budget)] = {'best_epoch': epoch,
                                       **compare(prediction, [rows[i] for i in groups['test']])}
    return result


def run(epochs, channels):
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('high')
    weights = Path(snapshot_download(MODEL, revision=REVISION, allow_patterns=['model.safetensors'])) / 'model.safetensors'
    base = ROOT / 'data'
    rows = read_json(base / 'labels.json')
    people = sorted({row['person'] for row in rows})
    groups = []
    for test_people in (people[::2], people[1::2]):
        splits = {group: np.array([i for i, row in enumerate(rows) if row['split'] == group and ((row['person'] in test_people) == (group == 'test'))])
                  for group in ('train', 'val', 'test')}
        assert {group: len(indices) for group, indices in splits.items()} == {'train': 1500, 'val': 100, 'test': 400}
        groups.append(splits)
    results = {}
    for name in channels:
        encoded = features(name, base / f'{name}.npy', weights)
        results[name] = {}
        for index, split in enumerate(groups):
            directory = ROOT / 'runs' / name / f'fold-{index}'
            lock(directory / 'split.json', {group: values.tolist() for group, values in split.items()})
            lock(directory / 'settings.json', {'code': file_hash(__file__), 'epochs': epochs, 'learning_rate': .0001,
                                               'backbone': REVISION, 'loss': 'MSE over SH 0:4'})
            record = directory / 'results.json'
            if not record.is_file():
                write_json(record, fit_head(encoded, rows, split, epochs, directory))
            results[name][str(index)] = read_json(record)
        write_json(ROOT / 'summary.json', results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train', action='store_true')
    parser.add_argument('--epochs', default=20, type=int)
    parser.add_argument('--channels', nargs='+', choices=CHANNELS, default=CHANNELS)
    args = parser.parse_args()
    stage()
    if args.train:
        run(args.epochs, args.channels)
