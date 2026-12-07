"""Run saved corneal scene models on the archived film stills."""

from html import escape
import json
import os
from pathlib import Path
import sys

import cv2
import mediapipe as mp
import numpy as np
from PIL import Image
import torch

from reverse_cinematography import corneal_stereo as stereo
from reverse_cinematography.io import atomic_file, write_json
from reverse_cinematography.sphere import AXES
from scripts import corneal_geometry_data as charts
from scripts import corneal_geometry_train as geometry
from scripts import corneal_hires_geometry as hires
from scripts.faceolat_film_demo import OUTPUT, roi, selected_shots, trace_film_eyes

SCENE = OUTPUT/'scene'
RUN = Path('work/corneal-geometry-study/runs/seed-0-batch-256')
VIT = Path('work/corneal-hires-geometry/runs/left/best.pt')
LABELS = {'all': 'Full stereo model', 'epipolar': 'Epipolar model', 'independent': 'Independent eyes model',
          'simple': 'Central stereo model', 'left': 'Single eye model', 'vit': 'Single eye ViT pilot',
          'sweep': 'Physical stereo sweep'}


def film_inputs(rgb, eyes, size):
    views = [item[0] for item in eyes]
    frame = stereo.stereo_frame(*views)
    middle, basis = frame
    central, epipolar, origins, centers = [], [], [], []
    for view, pixels, _ in eyes:
        values = rgb[pixels[:, 1], pixels[:, 0]].astype(np.float32)/255
        plane = stereo.epipolar_coordinates(view, frame)
        plane[view.directions @ basis[2] <= .03] = np.nan
        coordinates = (stereo.central_coordinates(view, frame), plane)
        for coord, extent, output in zip(coordinates, (charts.EXTENT, .50), (central, epipolar), strict=True):
            projection, mask = stereo.raster_weights(coord, (size, size), (charts.EXTENT, extent))
            colors = (projection @ values).reshape(size, size, 3)
            output.append(np.concatenate((colors, mask[..., None]), axis=-1))
            if output is central:
                origins.append((projection @ ((view.points-middle) @ basis.T)).reshape(size, size, 3))
        centers.append((view.center-middle) @ basis.T)
    packed = np.moveaxis(np.concatenate((*central, *epipolar), axis=-1), -1, 0)
    return tuple(torch.from_numpy(np.asarray(value, dtype=np.float32))[None]
                 for value in (packed, centers, origins))


def save_color(path, data, support):
    image = np.round(np.clip(data, 0, 1)*255).astype(np.uint8)
    rgba = np.concatenate([image, (support[..., None]*255).astype(np.uint8)], -1)
    Image.fromarray(rgba).save(path)


def save_depth(path, depth, support):
    near, far = .23, 4.35
    scaled = np.clip(np.log(np.maximum(depth, near)/near)/np.log(far/near), 0., 1.)
    color = cv2.applyColorMap(np.uint8(255*(1-scaled)), cv2.COLORMAP_CIVIDIS)[..., ::-1]
    save_color(path, color/255, support)


def results_for(folder, rgb, eyes, models, vit):
    packed, centers, origins = film_inputs(rgb, eyes, charts.SIZE)
    features, _, exact = geometry.features(packed, centers, origins)
    inputs = packed[0].permute(1, 2, 0).numpy()
    support = (inputs[..., 3] > 0) | (inputs[..., 7] > 0)
    for side, start in [('left', 0), ('right', 4), ('left-epipolar', 8), ('right-epipolar', 12)]:
        save_color(folder/f'{side}.png', inputs[..., start:start+3], inputs[..., start+3] > 0)
    for side, (view, pixels, _) in zip(('left', 'right'), eyes, strict=True):
        directions = stereo.spherical_coordinates(view.directions * AXES)
        projection, visible = stereo.raster_weights(directions, (336, 672), (np.pi, np.pi/2), wrap=True)
        samples = rgb[pixels[:, 1], pixels[:, 0]].astype(np.float32)/255
        panorama = (projection @ samples).reshape(*visible.shape, 3)
        save_color(folder/f'{side}-native.png', panorama, visible)
    candidates = {}
    for mode, network in models.items():
        log, novel, _ = network(features[mode])
        visible = inputs[..., 3] > 0 if mode == 'left' else support
        candidates[mode] = (log[0].exp(), novel[0], visible)
    if vit is not None:
        large, _, _ = film_inputs(rgb, eyes, hires.SIZE)
        log, novel, _, _ = vit(large, None)
        candidates['vit'] = (log[0].exp(), novel[0], large[0, 3].numpy() > 0)
    depth, novel, valid = geometry.analytical(exact, torch.tensor(1000.))
    if valid.any():
        candidates['sweep'] = (depth[0]/1000, novel[0], valid[0].numpy())
    stats = {'native_samples': [len(item[1]) for item in eyes], 'models': {}}
    for mode, (distance, novel, valid) in candidates.items():
        depth, color = distance.numpy(), novel.permute(1, 2, 0).numpy()
        if not valid.any():
            continue
        save_color(folder/f'{mode}-rgb.png', color, valid)
        save_depth(folder/f'{mode}-depth.png', depth, valid)
        np.savez_compressed(folder/f'{mode}.npz', depth_m=depth, estimate_rgb=color, corneal_support=valid)
        stats['models'][mode] = {'coverage': float(valid.mean()), 'median_depth_m': float(np.median(depth[valid]))}
    return stats


def render(records):
    parts = ['''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
    <title>Scene recovery through the eyes</title><style>
    :root{color-scheme:dark}body{margin:0 auto;max-width:1180px;padding:40px 24px 70px;background:#101113;color:#edeae5;font:16px/1.5 system-ui}
    h1{font:clamp(38px,6.5vw,77px)/.99 Georgia;margin:16px 0 22px}h2{font:clamp(25px,4vw,46px)/1.15 Georgia;margin:0}p{color:#bec2c8;max-width:74ch}a{color:#f2bd93}
    header{margin-bottom:44px}article{border-top:1px solid #51483f;padding:29px 0 40px}img{width:100%;display:block;background:#08090b;border-radius:5px}
    .frame{max-height:430px;object-fit:contain;margin:18px 0}.grid{display:grid;grid-template-columns:repeat(4,1fr);gap:12px}
    figure{margin:0}figure img{aspect-ratio:1;image-rendering:pixelated}figcaption{font-size:.87rem;color:#c5c5ca;margin-top:5px}
    summary,select{cursor:pointer}select{margin:10px 6px;padding:5px;border:1px solid #5a514a;border-radius:5px;background:#191716;color:#fff}
    small{color:#beb8b1}details{margin-top:10px}.scale{height:7px;background:linear-gradient(90deg,#fee838,#918a70,#00214e);width:min(150px,95%);margin-top:4px}
    .panoramas{grid-template-columns:repeat(2,1fr)}.panoramas img{aspect-ratio:2}
    @media(max-width:630px){.grid{grid-template-columns:repeat(2,1fr)}body{padding:25px 15px}}
    </style><main><header><nav><a href="../index.html">Lighting estimates</a> · <a href="../hdr/index.html">HDR environment maps</a></nav>
    <h1>Scene recovery through the eyes</h1><p>The film frame supplies two corneal reflections. The recovered eye views drive a prediction of the scene facing the actor, viewed from the midpoint between their eyes.</p>
    <p>The saved scene models learned on procedural scenes. Film focal length and gaze are approximate. Transparent pixels are outside displayed corneal support. Color and depth are qualitative, with no reference view of what the actor saw.</p>
    <a href="scene.json">Input coverage and per-model results</a> · <a href="../../../corneal-geometry-study/geometry-holdout-example.png">Held-out procedural scene</a></header>''']
    for name, r in records.items():
        title = f"{r['title']} · {r['role']}"
        source = os.path.relpath(r['source'], SCENE.resolve())
        parts.append(f'<article><h2>{escape(title)}</h2><img class="frame" loading="lazy" src="{escape(source)}" alt="{escape(title)}">')
        if 'reason' in r:
            parts.append(f'<p>Scene recovery unavailable. {escape(r["reason"])}</p></article>')
            continue
        folder = f'assets/{name}'
        default = 'all' if 'all' in r['models'] else next(iter(r['models']))
        credit = f' · <a href="{escape(r["credit"])}">Still source</a>' if 'credit' in r else ''
        parts.append(f'<p>{r["native_samples"][0]:,} and {r["native_samples"][1]:,} traced native pixels{credit}</p>')
        options = ''.join(f'<option value="{mode}"{" selected" if mode == default else ""}>{LABELS[mode]}</option>'
                          for mode in r['models'])
        coverage = escape(json.dumps({k: v['coverage'] for k, v in r['models'].items()}), quote=True)
        parts.append(f'<label>Scene model<select data-folder="{folder}" data-coverage="{coverage}">{options}</select></label>'
                     f'<small class="coverage">{r["models"][default]["coverage"]:.0%} displayed</small>'
                     '<div class="grid">')
        for file, label in [('left', 'Image-left reflection'), ('right', 'Image-right reflection'),
                            (f'{default}-rgb', 'Predicted midpoint view'), (f'{default}-depth', 'Predicted depth')]:
            style = 'class="rgb"' if file.endswith('-rgb') else 'class="depth"' if file.endswith('-depth') else ''
            scale = '<div class="scale"></div><small>Near → Far</small>' if file.endswith('-depth') else ''
            parts.append(f'<figure><img {style} loading="lazy" src="{folder}/{file}.png" alt="{label}">'
                         f'<figcaption>{label}{scale}</figcaption></figure>')
        parts.append(f'</div><a class="arrays" href="{folder}/{default}.npz">Prediction arrays</a>'
                     '<details><summary>Native reflected rays on the sphere</summary><div class="grid panoramas">'
                     f'<figure><img loading="lazy" src="{folder}/left-native.png" alt="Image-left spherical corneal samples"><figcaption>Image-left eye</figcaption></figure>'
                     f'<figure><img loading="lazy" src="{folder}/right-native.png" alt="Image-right spherical corneal samples"><figcaption>Image-right eye</figcaption></figure>'
                     '</div></details>'
                     '<details><summary>Epipolar alignment</summary><div class="grid">'
                     f'<figure><img loading="lazy" src="{folder}/left-epipolar.png" alt="Image-left epipolar chart"></figure>'
                     f'<figure><img loading="lazy" src="{folder}/right-epipolar.png" alt="Image-right epipolar chart"></figure>'
                     '</div></details></article>')
    parts.append('''</main><script>
    document.querySelectorAll('select[data-folder]').forEach(select => select.addEventListener('change', () => {
      const card = select.closest('article'), model = select.value, base = select.dataset.folder + '/' + model
      card.querySelector('.rgb').src = base + '-rgb.png'
      card.querySelector('.depth').src = base + '-depth.png'
      card.querySelector('.arrays').href = base + '.npz'
      card.querySelector('.coverage').textContent = Math.round(JSON.parse(select.dataset.coverage)[model] * 100) + '% displayed'
    }))
    </script></html>''')
    with atomic_file(SCENE/'index.html') as tmp:
        tmp.write_text(''.join(parts))


@torch.inference_mode()
def main():
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    sys.path.insert(0, str(Path('work/real-data-pilot').resolve()))
    from split_limbus_models import load_ellseg

    models = {}
    for mode in ('all', 'epipolar', 'simple', 'independent', 'left'):
        net = geometry.Reconstructor().eval()
        net.load_state_dict(torch.load(RUN/f'best-{mode}.pt', weights_only=True, map_location='cpu'))
        models[mode] = net
    vit = hires.GeometryViT('left').eval()
    vit.load_state_dict(torch.load(VIT, weights_only=True, map_location='cpu')['model'])
    records = {}
    shots = selected_shots()
    ordered = sorted(shots, key=lambda name: ('roi' not in shots[name], list(shots).index(name)))
    with mp.solutions.face_mesh.FaceMesh(static_image_mode=True, refine_landmarks=True, max_num_faces=1) as mesh:
        segment = load_ellseg()
        for name in ordered:
            shot = shots[name]
            replacement = 'roi' in shot
            record = {k: shot[k] for k in ('title', 'source', 'role', 'credit') if k in shot}
            record['source'] = shot['path']
            with Image.open(shot['path']) as source:
                rgb = np.asarray(source.convert('RGB'))
            try:
                box = shot['roi'] if replacement else roi(name)
                if box is None:
                    raise ValueError('No portrait region was selected.')
                eyes = trace_film_eyes(rgb, box, None if replacement else name, mesh, segment)
            except (OSError, ValueError, RuntimeError, cv2.error) as exc:
                record['reason'] = str(exc)
            else:
                folder = SCENE/'assets'/name
                folder.mkdir(parents=True, exist_ok=True)
                record.update(results_for(folder, rgb, eyes, models, vit))
                if not record['models']:
                    record['reason'] = 'Neither recovered eye provided samples inside the scene-model grid.'
            records[name] = record
            print(name, list(record.get('models', {})) or record.get('reason'), flush=True)
    write_json(SCENE/'scene.json', records)
    render(records)


if __name__ == '__main__':
    main()
