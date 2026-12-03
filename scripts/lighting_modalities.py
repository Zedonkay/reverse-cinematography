"""Train matched DINOv3 and random-init spherical lighting estimators."""

import argparse
from contextlib import nullcontext
from hashlib import sha256
import math
from pathlib import Path
from time import monotonic

from huggingface_hub import snapshot_download
import numpy as np
from safetensors.torch import load_file
import timm
import torch
from torch import nn
from torch.nn import functional as F

from reverse_cinematography.io import file_hash, product, read_json, workspace_lock, write_json
from reverse_cinematography.model import checkpoint, lock
from reverse_cinematography.scratch import direction_error
from scripts.fill_light_auxiliary import source_split
from scripts.lighting_modality_inputs import SIZE
from scripts.ray_training_probe import SETTINGS, split


BACKBONES = {
    'small': ('vit_small_patch16_dinov3', '3bf4720a82ec2066db88137180ff1f83a675cef0', 384),
    'large': ('vit_large_patch16_dinov3', '30c1109559f65dea34316b0d4842d35c5771fe11', 1024),
}
GRID = SIZE // 16
MODALITIES = {'cornea': ('cornea',), 'full': ('full',), 'combined': ('full', 'cornea')}
REGIMES = ('frozen-dinov3', 'scratch')


def directions(count=256):
    i = torch.arange(count, dtype=torch.float32)
    y = 1 - (2 * i + 1) / count
    radius = torch.sqrt(1 - y.square())
    az = i * (math.pi * (3 - math.sqrt(5)))
    return torch.stack((radius * az.sin(), y, radius * az.cos()), dim=1)


def autocast(device):
    return torch.autocast('cuda', dtype=torch.bfloat16) if device == 'cuda' else nullcontext()


def make_backbone(backbone, weights=None):
    model = timm.create_model(BACKBONES[backbone][0], pretrained=False, num_classes=0, img_size=SIZE)
    if weights is not None:
        model.load_state_dict(load_file(weights), strict=True)
    return model


def image_tensor(array, indices, modality, device):
    tensor = torch.from_numpy(array[indices].copy()).to(device)
    if tensor.ndim == 3:
        tensor = tensor.unsqueeze(1).expand(-1, 3, -1, -1)
    else:
        tensor = tensor.permute(0, 3, 1, 2)
    tensor = tensor.float().div_(255)
    if modality == 'cornea':
        # Left and right occupy a fixed tile, with unchanged up/down and azimuth axes.
        eyes = torch.cat((tensor[:, :3], tensor[:, 3:]), dim=3)
        eyes = F.interpolate(eyes, (SIZE // 2, SIZE), mode='nearest')
        tensor = F.pad(eyes, (0, 0, SIZE // 4, SIZE // 4))
    elif tensor.shape[-1] != SIZE:
        tensor = F.interpolate(tensor, (SIZE, SIZE), mode='bilinear', align_corners=False, antialias=True)
    return tensor


def patches(encoder, image):
    mean = image.new_tensor([.485, .456, .406]).view(1, 3, 1, 1)
    std = image.new_tensor([.229, .224, .225]).view(1, 3, 1, 1)
    return encoder.forward_features((image - mean) / std)[:, encoder.num_prefix_tokens:]


class QueryBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.cross = nn.MultiheadAttention(width, 4, batch_first=True)
        self.self_attention = nn.MultiheadAttention(width, 4, batch_first=True)
        self.norm = nn.LayerNorm(width)
        self.mlp = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2 * width), nn.GELU(), nn.Linear(2 * width, width))

    def forward(self, queries, tokens):
        queries = queries + self.cross(self.norm(queries), tokens, tokens, need_weights=False)[0]
        normed = self.norm(queries)
        queries = queries + self.self_attention(normed, normed, normed, need_weights=False)[0]
        return queries + self.mlp(queries)


class SphericalEstimator(nn.Module):
    def __init__(self, scratch, num_directions, backbone, width=128):
        super().__init__()
        channels = BACKBONES[backbone][2]
        self.projection = nn.Sequential(nn.LayerNorm(channels), nn.Linear(channels, width))
        self.queries = nn.Parameter(torch.randn(1, 8, width) * .02)
        self.position = nn.Parameter(torch.randn(1, GRID**2, width) * .02)
        self.modality = nn.Parameter(torch.randn(2, 1, width) * .02)
        self.blocks = nn.ModuleList([QueryBlock(width), QueryBlock(width)])
        self.readout = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, num_directions))
        self.encoder = make_backbone(backbone) if scratch else None

    def forward(self, inputs):
        batches = tuple(inputs.values())
        if self.encoder is not None:
            batches = patches(self.encoder, torch.cat(batches)).split(len(batches[0]))
        tokens = torch.cat([self.projection(batch) + self.position + self.modality[int(name == 'cornea')]
                            for name, batch in zip(inputs, batches, strict=True)], dim=1)
        queries = self.queries.expand(len(tokens), -1, -1)
        for block in self.blocks:
            queries = block(queries, tokens)
        return self.readout(queries.mean(dim=1)).float()


def feature_cache(raw, input_hashes, cache, backbone, weights, device, batch_size):
    provenance = {'inputs': input_hashes, 'backbone': backbone, 'weights': file_hash(weights), 'code': file_hash(__file__),
                  'batch_size': batch_size,
                  'timm': timm.__version__, 'device': device, 'torch': str(torch.__version__)}
    with product(cache, provenance) as temp:
        if temp is not None:
            encoder = make_backbone(backbone, weights).to(device).eval()
            for name, array in raw.items():
                shape = (len(array), GRID**2, encoder.num_features)
                features = np.lib.format.open_memmap(temp / f'{name}.npy', 'w+', dtype=np.float16, shape=shape)
                with torch.inference_mode(), autocast(device):
                    for start in range(0, len(array), batch_size):
                        stop = min(start + batch_size, len(array))
                        images = image_tensor(array, slice(start, stop), name, device)
                        features[start:stop] = patches(encoder, images).to(dtype=torch.float16).cpu().numpy()
                features.flush()
    return {name: np.load(cache / f'{name}.npy', mmap_mode='r') for name in raw}


def inputs(data, modalities, indices, device, scratch):
    if scratch:
        return {name: image_tensor(data[name], indices, name, device) for name in modalities}
    return {name: torch.from_numpy(data[name][indices]).to(device, dtype=torch.float32) for name in modalities}


@torch.inference_mode()
def score(model, data, labels, indices, modalities, anchors, batch_size, device):
    model.eval()
    predicted = []
    for start in range(0, len(indices), batch_size):
        idx = indices[start:start + batch_size]
        with autocast(device):
            logits = model(inputs(data, modalities, idx, device, model.encoder is not None))
        estimate = F.normalize(logits.softmax(dim=1) @ anchors, dim=1)
        predicted.append(estimate.cpu().numpy())
    return direction_error(np.concatenate(predicted), labels[indices].cpu().numpy())


def fit(model, data, labels, splits, modalities, anchors, epochs, batch_size, device, seed, microbatch_size, resume_path):
    scratch = model.encoder is not None
    rate = 5e-4 if scratch else 3e-4
    optimizer = torch.optim.AdamW(model.parameters(), lr=rate, weight_decay=.02)
    steps = math.ceil(len(splits['train']) / batch_size)
    warmup = max(steps, 5)
    total_steps = steps * epochs
    targets = (32 * (labels @ anchors.T)).softmax(dim=1)
    best, weights, history = float('inf'), None, []
    if resume_path.is_file():
        previous = torch.load(resume_path, map_location='cpu', weights_only=True)
        model.load_state_dict(previous['model'])
        optimizer.load_state_dict(previous['optimizer'])
        best, weights, history = previous['best'], previous['weights'], previous['history']
        print(f'Resuming {resume_path.stem} at epoch {len(history) + 1}', flush=True)
        del previous
    for epoch in range(len(history), epochs):
        started = monotonic()
        model.train()
        order = np.random.default_rng([seed, epoch]).permutation(splits['train'])
        for local, start in enumerate(range(0, len(order), batch_size)):
            idx = order[start:start + batch_size]
            step = epoch * steps + local
            progress = (step - warmup) / max(1, total_steps - warmup)
            scale = (step + 1) / warmup if step < warmup else .1 + .9 * (1 + math.cos(math.pi * progress)) / 2
            optimizer.param_groups[0]['lr'] = rate * scale
            optimizer.zero_grad(set_to_none=True)
            for offset in range(0, len(idx), microbatch_size):
                microbatch = idx[offset:offset + microbatch_size]
                with autocast(device):
                    logits = model(inputs(data, modalities, microbatch, device, scratch))
                probabilities = logits.softmax(dim=1)
                cosine = (F.normalize(probabilities @ anchors, dim=1) * labels[microbatch]).sum(dim=1)
                loss = -(targets[microbatch] * logits.log_softmax(dim=1)).sum() + (1 - cosine).sum()
                (loss / len(idx)).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
        error = float(score(model, data, labels, splits['val'], modalities, anchors, microbatch_size, device).mean())
        history.append(error)
        if error < best:
            best = error
            weights = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        checkpoint(resume_path, {'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                                 'best': best, 'weights': weights, 'history': history})
        print(f'{resume_path.stem} epoch {epoch + 1}/{epochs} val {error:.3f} deg '
              f'({monotonic() - started:.1f}s)', flush=True)
    return {'weights': weights, 'best_epoch': int(np.argmin(history)) + 1, 'history': history}


def synthetic_partition(rows, fraction):
    partition = source_split(rows)
    if fraction < 1:
        sources = {rows[index]['source'] for index in partition['train']}
        ordered = sorted(sources, key=lambda name: sha256(f'lighting-scale/{name}'.encode()).digest())
        selected = set(ordered[:max(1, round(fraction * len(ordered)))])
        partition['train'] = np.asarray([index for index in partition['train'] if rows[index]['source'] in selected])
    return partition


def run(args):
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('high')
    raw, manifests = {}, {}
    if args.synthetic:
        manifest = args.data / 'labels.json'
        rows = read_json(manifest)
        if args.flip_synthetic_xy:
            for row in rows:
                x, y, z = row['direction']
                row['direction'] = [-x, -y, z]
        source = args.data / 'full.npy'
        if source.is_file():
            raw['full'] = np.load(source, mmap_mode='r')
            if raw['full'].shape != (len(rows), SIZE, SIZE, 3) or raw['full'].dtype != np.uint8:
                raise ValueError('Expected a full RGB image per synthetic label')
        else:
            source = args.data / 'face.uint8'
            raw['full'] = np.memmap(source, dtype=np.uint8, mode='r', shape=(len(rows), 96, 96))
        roster = None
        args.settings = ['synthetic-source-holdout']
        args.modalities = ['full']
        manifests['full'] = file_hash(source)
    else:
        manifest = args.data / 'labels.json'
        rows = read_json(manifest)
        roster_file = args.data / 'identity-splits.json'
        roster = read_json(roster_file) if roster_file.is_file() else None
        for name, path in {'full': args.photos / 'full.npy', 'cornea': args.data / f'{args.eye_map}.npy'}.items():
            raw[name] = np.load(path, mmap_mode='r')
            if len(raw[name]) != len(rows):
                raise ValueError(f'Unmatched {name} and light labels')
            manifests[name] = file_hash(path)
        photo_provenance = read_json(args.photos / 'provenance.json')['inputs']
        if photo_provenance.get('labels') != file_hash(manifest):
            raise ValueError('The full photos were staged in a different ray-data order')
    anchors = directions().to(args.device)
    target = torch.tensor([row['direction'] for row in rows], dtype=torch.float32, device=args.device)
    provenance = {'code': file_hash(__file__), 'rows': file_hash(manifest), 'inputs': manifests, 'roster': roster,
                  'torch': str(torch.__version__), 'timm': timm.__version__, 'device': args.device, 'epochs': args.epochs,
                  'seeds': args.seeds, 'batch_size': args.batch_size, 'settings': args.settings,
                  'modalities': args.modalities, 'regimes': args.regimes, 'backbone': args.backbone,
                  'feature_batch_size': args.feature_batch_size, 'microbatch_size': args.microbatch_size}
    if args.synthetic:
        provenance['train_fraction'] = args.train_fraction
        provenance['flip_synthetic_xy'] = args.flip_synthetic_xy
    else:
        provenance['eye_map'] = args.eye_map
    if 'frozen-dinov3' in args.regimes:
        architecture, revision, _ = BACKBONES[args.backbone]
        repo = f'timm/{architecture}.lvd1689m'
        weights = Path(snapshot_download(repo, revision=revision, allow_patterns=['model.safetensors'])) / 'model.safetensors'
        provenance['pretraining'] = {'source': repo, 'revision': revision, 'sha256': file_hash(weights)}
    initialization = {}
    if args.initialize_from is not None:
        for regime in args.regimes:
            for seed in args.seeds:
                path = args.initialize_from / f'{regime}-full-{seed}.pt'
                if not path.is_file():
                    path = args.initialize_from / f'{regime}-full-0.pt'
                initialization[regime, seed] = path
        provenance['synthetic_initialization'] = {f'{regime}-{seed}': file_hash(path)
                                                  for (regime, seed), path in initialization.items()}
    lock(args.output / 'protocol.json', provenance)
    if 'frozen-dinov3' in args.regimes:
        cached = feature_cache(raw, manifests, args.cache or args.output / 'features', args.backbone, weights, args.device,
                               args.feature_batch_size)
    for setting in args.settings:
        directory = args.output / setting
        partition = synthetic_partition(rows, args.train_fraction) if args.synthetic else split(rows, setting, roster)[1]
        print(setting, {name: len(indices) for name, indices in partition.items()}, flush=True)
        lock(directory / 'split.json', {k: v.tolist() for k, v in partition.items()})
        for regime in args.regimes:
            scratch = regime == 'scratch'
            data = raw if scratch else cached
            for condition in args.modalities:
                for seed in args.seeds:
                    path = directory / f'{regime}-{condition}-{seed}.pt'
                    resume_path = path.with_suffix('.resume')
                    if path.is_file():
                        resume_path.unlink(missing_ok=True)
                        continue
                    torch.manual_seed(seed)
                    model = SphericalEstimator(scratch, len(anchors), args.backbone).to(args.device)
                    if (regime, seed) in initialization:
                        weights = torch.load(initialization[regime, seed], map_location='cpu', weights_only=True)['weights']
                        model.load_state_dict(weights)
                    result = fit(model, data, target, partition, MODALITIES[condition], anchors,
                                 args.epochs, args.batch_size, args.device, seed, args.microbatch_size, resume_path)
                    checkpoint(path, result)
                    resume_path.unlink()
                    print(setting, regime, condition, seed, result['best_epoch'], flush=True)
        lock(directory / 'test-checkpoints.json', {p.name: file_hash(p) for p in sorted(directory.glob('*.pt'))})
        scores = {}
        for regime in args.regimes:
            scratch = regime == 'scratch'
            data = raw if scratch else cached
            scores[regime] = {}
            for condition in args.modalities:
                per_seed = []
                for seed in args.seeds:
                    model = SphericalEstimator(scratch, len(anchors), args.backbone).to(args.device)
                    state = torch.load(directory / f'{regime}-{condition}-{seed}.pt', map_location='cpu', weights_only=True)
                    model.load_state_dict(state['weights'])
                    per_seed.append(score(model, data, target, partition['test'], MODALITIES[condition], anchors,
                                          args.microbatch_size, args.device).tolist())
                scores[regime][condition] = per_seed
        write_json(directory / 'test.json', {'labels': [rows[i] for i in partition['test']], 'scores': scores})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--photos', type=Path)
    parser.add_argument('--cache', type=Path)
    parser.add_argument('--initialize-from', type=Path)
    parser.add_argument('--eye-map', choices=('corneal-rays', 'raw-eye', 'shuffled-rays'), default='corneal-rays')
    parser.add_argument('--backbone', choices=BACKBONES, default='small')
    parser.add_argument('--synthetic', action='store_true')
    parser.add_argument('--train-fraction', type=float, default=1., help='Fraction of synthetic training photo groups')
    parser.add_argument('--flip-synthetic-xy', action='store_true',
                        help='Convert LightYourFace renderer offsets to image right and up')
    parser.add_argument('--settings', nargs='+', choices=SETTINGS, default=list(SETTINGS[:2]))
    parser.add_argument('--regimes', nargs='+', choices=REGIMES, default=list(REGIMES))
    parser.add_argument('--modalities', nargs='+', choices=MODALITIES, default=list(MODALITIES))
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--seeds', nargs='+', type=int, default=[0, 1])
    parser.add_argument('--batch-size', type=int, default=80)
    parser.add_argument('--microbatch-size', type=int)
    parser.add_argument('--feature-batch-size', type=int, default=128)
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    args = parser.parse_args()
    if args.microbatch_size is None:
        args.microbatch_size = args.batch_size
    if not args.synthetic and args.photos is None:
        parser.error('--photos is required for measured inputs')
    if not 0 < args.train_fraction <= 1 or (not args.synthetic and args.train_fraction < 1):
        parser.error('--train-fraction must be in (0, 1] and is only supported for synthetic data')
    if args.flip_synthetic_xy and not args.synthetic:
        parser.error('--flip-synthetic-xy requires synthetic inputs')
    if min(args.epochs, args.batch_size, args.feature_batch_size, args.microbatch_size) < 1:
        parser.error('epochs and batch size must be positive')
    with workspace_lock(args.output):
        run(args)


if __name__ == '__main__':
    main()
