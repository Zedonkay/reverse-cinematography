"""Apply each completed FaceOLAT lighting arm to the archived film stills."""

import argparse
from collections import Counter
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

from reverse_cinematography.io import atomic_file, read_json, srgb_to_linear, write_json
from reverse_cinematography.sphere import angles
from scripts import faceolat_lighting as lighting
from scripts.corneal_hires_lightmatch_data import SIZE, letterbox
from scripts.faceolat_basis import chart_mappings, crop
from scripts.faceolat_recover import EYES, fit_eye
from scripts.film_methods import OLD, roi
from scripts.polar_calibration_audit import camera_matrix


OUTPUT = Path('work/film-stills/faceolat-demo')
LEGACY = Path('/data/ishayu/datasets/reverse-cinematography-film-analysis')


def selected_shots(output=OUTPUT):
    shots = read_json(OLD/'labels/shots.json')
    selections = output/'selections.json'
    if selections.is_file():
        for name, replacement in read_json(selections).items():
            shots[name] = {**shots[name], **replacement,
                           'path': str((output/replacement['path']).resolve())}
    return shots


def match_film_views(views, values, mappings, columns, valid):
    if valid.any():
        return columns, valid, SIZE
    left, right = [m[2][1] for m in mappings]
    for grid in (96, 64):
        _, coarse, accepted = chart_mappings(views, values, size=grid)
        if not accepted.any():
            continue
        mask = cv2.resize(accepted.astype(np.uint8), (SIZE, SIZE), interpolation=cv2.INTER_NEAREST).astype(bool)&left
        disparity = cv2.resize((coarse-np.arange(grid)).astype(np.float32), (SIZE, SIZE), interpolation=cv2.INTER_NEAREST)
        nominal = np.rint(disparity*SIZE/grid).astype(int)+np.arange(SIZE)
        columns = np.zeros((SIZE, SIZE), int)
        valid = np.zeros((SIZE, SIZE), bool)
        for d in (0, -1, 1, -2, 2):
            trial = np.clip(nominal+d, 0, SIZE-1)
            keep = mask & ~valid & np.take_along_axis(right, trial, axis=1)
            columns[keep] = trial[keep]
            valid |= keep
        if valid.any():
            return columns, valid, grid
    return columns, valid, None


def film_eye_intrinsics(width, height, name):
    prior = OLD/'fits'/f'{name}-source.json'
    prior_k = read_json(prior).get('K') if name is not None and prior.is_file() else None
    matrix = np.asarray(prior_k, dtype=float) if prior_k is not None else camera_matrix(width, height)
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all() or matrix[0, 0] <= 0:
        matrix = camera_matrix(width, height)
    return matrix


def trace_film_eyes(rgb, box, name, mesh, segment):
    height, width = rgb.shape[:2]
    low, high = np.asarray(box).reshape(2, 2)
    pad = .18*(high-low)
    start = np.maximum(0, np.floor(low-pad)).astype(int)
    end = np.minimum([width, height], np.ceil(high+pad)).astype(int)
    original = crop(rgb, (start, end))
    h, w = original.shape[:2]
    proxy = cv2.resize(original, (round(w*768/max(w,h)), round(h*768/max(w,h))), interpolation=cv2.INTER_AREA)
    detected = mesh.process(proxy).multi_face_landmarks
    if not detected:
        raise ValueError('The selected portrait has no two-eye landmark fit')
    landmarks = np.asarray([(p.x*w, p.y*h) for p in detected[0].landmark]) + start
    matrix = film_eye_intrinsics(width, height, name)
    eyes = sorted((fit_eye(rgb, landmarks, *side, matrix, np.zeros(5), segment, True) for side in EYES),
                  key=lambda item: item[0].center[0])
    return eyes


def recover_views(rgb, box, name, mesh, segment):
    eyes = trace_film_eyes(rgb, box, name, mesh, segment)
    return render_views(rgb, eyes)


def render_views(rgb, eyes):
    views = [v for v, _, _ in eyes]
    values = [srgb_to_linear(rgb[xy[:, 1], xy[:, 0]].astype(np.float32)/255) for _, xy, _ in eyes]
    mappings, columns, valid = chart_mappings(views, values)
    columns, valid, matching_grid = match_film_views(views, values, mappings, columns, valid)
    recovered = {}
    for i, (maps, colors) in enumerate(zip(mappings, values, strict=True)):
        for j, (projection, _) in enumerate(maps):
            recovered[1+i+2*j] = (projection @ colors).reshape(SIZE, SIZE, 3)
    recovered[7] = np.take_along_axis(recovered[6], columns[..., None], axis=1)*valid[..., None]
    return recovered, {'native_samples': [len(xy) for _, xy, _ in eyes], 'matched_pixels': int(valid.sum()),
                       'matching_grid': matching_grid,
                       'calibration': 'Approximate focal length and camera-facing gaze'}


def prepare(shots, output, fov_masks=None):
    sys.path.insert(0, str(Path('work/real-data-pilot').resolve()))
    from split_limbus_models import load_ellseg

    images, records = {}, {}
    with torch.inference_mode(), mp.solutions.face_mesh.FaceMesh(static_image_mode=True, refine_landmarks=True,
                                                                 max_num_faces=1) as mesh:
        segment = load_ellseg()
        for name, shot in shots.items():
            with Image.open(shot['path']) as source:
                rgb = np.asarray(source.convert('RGB'))
            new_frame = 'roi' in shot
            box = shot['roi'] if new_frame else roi(name)
            if box is None:
                raise ValueError(f'{name}: missing portrait selection')
            portrait = letterbox(srgb_to_linear(crop(rgb, np.asarray(box).reshape(2, 2)).astype(np.float32)/255))
            views = {0: portrait}
            record = {'title': shot['title'], 'role': shot['role'], 'source': shot['path'], 'estimates': {}}
            if new_frame:
                record['credit'] = shot['credit']
            try:
                eyes = trace_film_eyes(rgb, box, None if new_frame else name, mesh, segment)
                recovered, details = render_views(rgb, eyes)
                if fov_masks is not None:
                    from reverse_cinematography.sphere import AXES
                    from scripts.faceolat_hdr_data import corneal_support
                    support = [(view.center, view.outward, view.directions*AXES) for view, _, _ in eyes]
                    fov_masks[name], _ = corneal_support(support)
                views.update(recovered)
                record['eyes'] = details
            except (OSError, ValueError, RuntimeError, cv2.error) as exc:
                record['eyes'] = {'reason': str(exc)}
            exposure = .78 / max(.05, float(np.quantile(portrait[::4, ::4], .995)))
            # Keep the same exposure for portrait and eye channels.
            order = sorted(views)
            linear = torch.from_numpy(np.stack([views[v] for v in order])).cuda()[:, None]
            pixels = lighting.normalize(lighting.display_rgb(linear, np.full(len(order), exposure, np.float32))).cpu()
            images[name] = {v: pixels[i] for i, v in enumerate(order)}
            earlier = LEGACY/'light'/f'{name}.json'
            if not new_frame and earlier.is_file():
                record['earlier'] = read_json(earlier)['estimates']
            records[name] = record
    write_json(output/'inputs.json', {name: r['eyes'] for name, r in records.items()})
    return images, records


def sources(experiments):
    for experiment in experiments:
        for score in sorted(experiment.glob('*/runs/*/*/test-report.json')):
            task, _, regime, arm = score.relative_to(experiment).parts[:4]
            phase = 'scratch' if regime == 'scratch' else 'adaptation' if task == 'mixed' else 'base'
            checkpoint = score.parent/f'best-{phase}.pt'
            if checkpoint.is_file() and arm in lighting.ARMS:
                yield f'{experiment.name}/{task}/{regime}/{arm}', checkpoint, arm, regime, task


@torch.inference_mode()
def predict(images, records, experiments, matched_root=None):
    encoder = lighting.backbone()
    encoded = {}
    with torch.autocast('cuda', dtype=torch.bfloat16):
        for name, views in images.items():
            ordered = sorted(views)
            tokens = lighting.patch_features(encoder, torch.cat([views[v] for v in ordered]).cuda())
            encoded[name] = dict(zip(ordered, tokens, strict=True))
    del encoder
    models = {}
    for name, checkpoint, arm, regime, task in sources(experiments):
        active = lighting.ARMS[arm]
        model = lighting.Estimator(regime == 'scratch').cuda().eval()
        model.load_state_dict(torch.load(checkpoint, weights_only=True, map_location='cpu'))
        eligible = [key for key, views in images.items() if all(v in views for v in active)]
        source = images if regime == 'scratch' else encoded
        for begin in range(0, len(eligible), 6):
            keys = eligible[begin:begin+6]
            values = [torch.stack([source[key][v] for key in keys]).cuda() for v in active]
            if regime != 'scratch':
                values = [value[:, None] for value in values]
            with torch.autocast('cuda', dtype=torch.bfloat16):
                harmonics = model(values)[:, 0].cpu().numpy()
            for key, sh in zip(keys, harmonics, strict=True):
                vector = sh[1:4]
                direction = np.rad2deg(angles(vector)).round(1).tolist() if np.linalg.norm(vector) > 1e-7 else None
                records[key]['estimates'][name] = {'degrees': direction, 'sh': sh.tolist()}
        models[name] = {'checkpoint': str(checkpoint), 'stills': len(eligible),
                        'reads': 'dominant direction' if task == 'direct' else 'overall lighting centroid'}
        print(f'{name}: {len(eligible)}/{len(images)} film stills', flush=True)
    if matched_root is not None:
        models.update(predict_matched_direction(images, encoded, records, matched_root))
    return models


def predict_matched_direction(images, encoded, records, root):
    from scripts.faceolat_hdr import PanoramaViT, pool

    runs = root/'runs/direction'
    models = {}
    for report in sorted(runs.glob('*/*/test-report.json')):
        regime, arm = report.relative_to(runs).parts[:2]
        checkpoint = report.with_name('best.pt')
        name = f'{root.name}/direction/{regime}/{arm}'
        active = lighting.ARMS[arm]
        scratch = regime == 'scratch'
        model = PanoramaViT(scratch, active, task='direction').cuda().eval()
        model.load_state_dict(torch.load(checkpoint, weights_only=True, map_location='cpu'))
        source = images if scratch else encoded
        eligible = [key for key, views in source.items() if all(v in views for v in active)]
        for begin in range(0, len(eligible), 6):
            keys = eligible[begin:begin+6]
            samples = [torch.stack([source[key][view] for key in keys]).cuda() for view in active]
            samples = [sample[:, 0] for sample in samples] if scratch else [pool(sample) for sample in samples]
            with torch.autocast('cuda', dtype=torch.bfloat16):
                directions = model(samples).float().cpu().numpy()
            if not np.isfinite(directions).all():
                raise ValueError(f'Invalid film direction output from {name}')
            for key, vector in zip(keys, directions, strict=True):
                direction = np.rad2deg(angles(vector)).round(1).tolist() if np.linalg.norm(vector) > 1e-7 else None
                records[key]['estimates'][name] = {'degrees': direction, 'unit_vector': vector.tolist()}
        models[name] = {'checkpoint': str(checkpoint), 'stills': len(eligible),
                        'reads': 'brightest direction from training with a corneal field of view'}
        print(f'{name}: {len(eligible)}/{len(images)} film stills', flush=True)
    return models


def html_report(output, records, models):
    head = '''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Corneal lighting on film stills</title><style>
      body{background:#111419;color:#e8edf2;font-family:system-ui,sans-serif;margin:0 auto;padding:36px 24px;max-width:1220px}h1{font-size:clamp(2rem,6vw,3.75rem);line-height:1.05}a{color:#a9d8f5}p{line-height:1.55;color:#c1ccd7;max-width:75ch}article{border-top:1px solid #46525e;padding:20px 0 30px;display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:24px}img{max-width:100%;border-radius:8px}table{border-collapse:collapse;width:100%;text-align:left;font-size:.92rem}td,th{border-bottom:1px solid #3b4550;padding:6px 8px}td:last-child,th:last-child{text-align:right}details summary{cursor:pointer;padding:8px 0}header{margin-bottom:32px}select{background:#23303c;color:#e8edf2;padding:8px;margin-left:8px;max-width:80%}canvas{max-width:100%;vertical-align:middle}@media(max-width:800px){article{grid-template-columns:1fr}}
    </style>'''
    content = [head, '<header><h1>Corneal lighting on film stills</h1>',
               f'<p>{len(records)} archived stills · {len(models)} completed FaceOLAT checkpoints</p>',
               '<p>Direct models estimate dominant lighting. Mixed-lighting models summarize the same exposure with low-order luminance harmonics. The matched direction models predict the brightest direction using training labels limited to the corneal field of view. Angles are azimuth and elevation in camera coordinates. Eye views use approximate camera calibration. These film examples have no measured lighting labels.</p>',
               '<p><a href="scene/index.html">Scene recovery</a> · <a href="hdr/index.html">HDR environment maps</a> · <a href="../atlas/index.html">Earlier lighting and gaze analysis</a> · <a href="predictions.json">Model estimates and input coverage</a></p>',
               '<label>Model for the direction display<select id="model">']
    preset = next((m for m in reversed(models) if m.endswith('/direct/frozen/combined')), '')
    content.extend(f'<option{" selected" if name == preset else ""}>{escape(name)}</option>' for name in models)
    content.append('</select></label></header>')
    for record in records.values():
        source = os.path.relpath(record['source'], output.resolve())
        title = f"{record['title']} · {record['role']}"
        eyes = record['eyes']
        support = (f"Native eye samples {eyes['native_samples'][0]:,} and {eyes['native_samples'][1]:,} · "
                   f"{eyes['matched_pixels']:,} correspondence pixels" if 'native_samples' in eyes else
                   f"Eye-based predictions unavailable. {eyes['reason']}")
        if eyes.get('matching_grid'):
            support += f" from a {eyes['matching_grid']} px search grid"
        vectors = escape(json.dumps({k: v['degrees'] for k, v in record['estimates'].items()}))
        credit = f' · <a href="{escape(record["credit"])}">Still source</a>' if 'credit' in record else ''
        content.append(f'<article><div><h2>{escape(title)}</h2><img loading="lazy" src="{escape(source)}" alt="{escape(title)}"><p>{escape(support)}{credit}</p><canvas width="250" height="134" data-directions="{vectors}" aria-label="Estimated direction in camera coordinates"></canvas></div><div><details><summary>All FaceOLAT predictions</summary><table><thead><tr><th>Model</th><th>Azimuth / elevation</th></tr></thead><tbody>')
        for name in models:
            reading = record['estimates'].get(name, {}).get('degrees')
            value = 'Input unavailable' if name not in record['estimates'] else (
                f'{reading[0]:+.1f}° / {reading[1]:+.1f}°' if reading else 'Direction unresolved')
            content.append(f'<tr><td>{escape(name)}</td><td>{value}</td></tr>')
        content.append('</tbody></table></details>')
        if record.get('earlier'):
            content.append('<details><summary>Earlier lighting models</summary><table><tbody>')
            for name, reading in record['earlier'].items():
                content.append(f'<tr><td>{escape(name)}</td><td>{reading[0]:+.1f}° / {reading[1]:+.1f}°</td></tr>')
            content.append('</tbody></table></details>')
        content.append('</div></article>')
    content.append('''<script>
      const picker = document.querySelector('#model');
      function redraw() {
        for (const canvas of document.querySelectorAll('canvas')) {
          const ctx = canvas.getContext('2d'), direction = JSON.parse(canvas.dataset.directions)[picker.value];
          ctx.clearRect(0, 0, 250, 134); ctx.font = '13px system-ui'; ctx.fillStyle = '#becbd7';
          if (!direction) { ctx.fillText('This model has no direction for this still.', 8, 25); continue; }
          const [az, el] = direction.map(degrees => degrees * Math.PI / 180);
          const cx = 59, cy = 65, radius = 43;
          const x = cx + radius*Math.sin(az)*Math.cos(el), y = cy - radius*Math.sin(el);
          ctx.strokeStyle = '#657584'; ctx.lineWidth = 1; ctx.beginPath(); ctx.arc(cx, cy, radius, 0, 7); ctx.stroke();
          ctx.beginPath(); ctx.moveTo(cx-radius, cy); ctx.lineTo(cx+radius, cy); ctx.moveTo(cx, cy-radius); ctx.lineTo(cx, cy+radius); ctx.stroke();
          ctx.strokeStyle = '#a9d8f5'; ctx.lineWidth = 2.5; ctx.beginPath(); ctx.moveTo(cx, cy); ctx.lineTo(x, y); ctx.stroke();
          ctx.fillStyle = '#d9efff'; ctx.beginPath(); ctx.arc(x, y, 4, 0, 7); ctx.fill();
          ctx.fillText(`Azimuth ${direction[0].toFixed(1)}°`, 117, 52); ctx.fillText(`Elevation ${direction[1].toFixed(1)}°`, 117, 73);
          if (Math.cos(az) < 0) ctx.fillText('Behind the face', 117, 94);
        }
      }
      picker.addEventListener('change', redraw); redraw();
    </script>''')
    with atomic_file(output/'index.html') as tmp:
        tmp.write_text(''.join(content))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--experiments', type=Path, nargs='+', default=[lighting.EXPERIMENT, Path('work/faceolat/training-full')])
    parser.add_argument('--matched-root', type=Path, default=Path('work/faceolat/training-hdr'))
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    shots = selected_shots()
    images, records = prepare(shots, args.output)
    models = predict(images, records, args.experiments, args.matched_root)
    write_json(args.output/'predictions.json', {'models': models, 'stills': records})
    html_report(args.output, records, models)
    print(dict(Counter('two recovered eyes' if 2 in v else 'portrait only' for v in images.values())), flush=True)


if __name__ == '__main__':
    main()
