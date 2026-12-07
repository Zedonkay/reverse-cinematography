"""Preview estimated and reference HDR panoramas at multiple exposures."""

import argparse
from html import escape
import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch

from reverse_cinematography.io import atomic_file, write_json
from scripts import faceolat_film_demo as film
from scripts import faceolat_hdr as hdr
from scripts import faceolat_lighting as lighting

EXPOSURES = (-4, -2, 0, 2, 4)


def previews(radiance, folder, fov):
    os.environ.setdefault('OPENCV_IO_ENABLE_OPENEXR', '1')
    folder.mkdir(parents=True, exist_ok=True)
    radiance = np.where(fov[..., None] > 0., radiance, 0.)
    bgra = np.dstack((radiance[..., ::-1], fov)).astype(np.float32)
    if not cv2.imwrite(str(folder/'radiance.exr'), bgra):
        raise OSError(f'Could not write float OpenEXR in {folder}')
    for ev in EXPOSURES:
        light = radiance * (2.**ev) * .18
        tone = (light/(1+light))**(1/2.2)
        rgba = np.dstack((tone.clip(0, 1), fov))
        Image.fromarray(np.uint8(np.round(rgba*255))).save(folder/f'ev{ev:+}.png')


def html(records, models, reference, output):
    parts = ['''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
      <title>HDR lighting through the eyes</title><style>
      :root{color-scheme:dark}body{margin:0 auto;max-width:1100px;padding:40px 24px 70px;background:#101113;color:#edeae5;font:16px/1.5 system-ui}
      h1{font:clamp(38px,6.5vw,77px)/.99 Georgia;margin:16px 0 22px}h2{font:clamp(25px,4vw,43px)/1.15 Georgia;margin:0 0 12px}
      p{color:#bec2c8;max-width:74ch}a{color:#f2bd93}article{border-top:1px solid #51483f;padding:28px 0 34px}
      .grid{display:grid;grid-template-columns:1fr 1fr;gap:20px}img{width:100%;display:block;border-radius:5px;background:#08090a}
      .still{max-height:300px;object-fit:contain}figure{margin:0}figcaption{margin-top:6px}label{display:inline-block;margin:6px 17px 10px 0}
      select,input{margin-left:7px;vertical-align:middle}small{color:#bec2c8}@media(max-width:700px){.grid{grid-template-columns:1fr}}
      </style><main><header><nav><a href="../index.html">Film lighting</a> · <a href="../scene/index.html">Scene recovery</a></nav>
      <h1>HDR lighting through the eyes</h1><p>The model predicts relative linear RGB on a 128 × 64 spherical grid. The two calibrated corneas define a shared field of view for every model. Transparent directions fall outside that field of view. Center is toward the camera and the seam is behind the subject.</p>
      <p>OpenEXR files store relative radiance and field-of-view coverage in the alpha channel. The exposure slider displays the same map at different exposures. <a href="../../../faceolat/training-hdr/matrix.json">Experiment matrix</a></p>
      <label>Display exposure<input id="exposure" type="range" min="-4" max="4" step="2" value="0" aria-label="Exposure in stops"></label><output id="stops">0 EV</output></header>''']
    if reference:
        parts.append('<article><h2>Held-out Laval reference</h2><p>A verified HDR target for a held-out OLAT composite, shown within its calibrated corneal field of view.</p>'
                     '<div class="grid"><figure data-preview="reference"><img src="reference/ev+0.png" alt="Reference HDR radiance shown at the selected exposure">'
                     '<figcaption><a href="reference/radiance.exr">Relative HDR OpenEXR</a></figcaption></figure></div></article>')
    if not models:
        parts.append('<article><h2>Film predictions pending</h2><p>The dense-map runs are waiting for full-cohort FaceOLAT bases and the verified Laval indoor catalogue. Film predictions will appear here as each full-cohort run finishes.</p></article>')
    for key, shot in records.items():
        title = escape(f"{shot['title']} · {shot['role']}")
        src = escape(os.path.relpath(shot['source'], output.resolve()))
        mapping = shot['models']
        parts.append(f'<article><h2>{title}</h2><div class="grid"><img class="still" src="{src}" alt="{title}" loading="lazy">')
        if mapping:
            choice = next((k for k in ('frozen/combined', 'frozen/eyes', 'frozen/portrait') if k in mapping), next(iter(mapping)))
            options = ''.join(f'<option value="{v}"{" selected" if k == choice else ""}>{escape(k)}</option>' for k, v in mapping.items())
            folder = mapping[choice]
            parts.append(f'<section><label>Model<select>{options}</select></label>'
                         f'<figure data-preview="{folder}"><img loading="lazy" src="{folder}/ev+0.png" alt="Estimated HDR panorama">'
                         f'<figcaption><a href="{folder}/radiance.exr">Relative HDR OpenEXR</a></figcaption></figure>'
                         '<small>Center · camera-facing direction</small></section>')
        else:
            parts.append(f'<p>{escape(shot["reason"])}</p>')
        parts.append('</div></article>')
    parts.append('''</main><script>
      const exposure = document.querySelector('#exposure')
      function refresh() {
        const e = Number(exposure.value), signed = (e >= 0 ? '+' : '') + e
        document.querySelector('#stops').value = e + ' EV'
        document.querySelectorAll('figure[data-preview]').forEach(f => {
          f.querySelector('img').src = f.dataset.preview + '/ev' + signed + '.png'
        })
      }
      exposure.addEventListener('input', refresh)
      document.querySelectorAll('article select').forEach(s => s.addEventListener('change', () => {
        const figure = s.closest('section').querySelector('figure')
        figure.dataset.preview = s.value
        figure.querySelector('a').href = s.value + '/radiance.exr'
        refresh()
      }))
      </script></html>''')
    with atomic_file(output/'index.html') as temp:
        temp.write_text(''.join(parts))


@torch.inference_mode()
def run(root=hdr.RUN, output=hdr.DEMO):
    sources = sorted(root.glob('runs/hdr/*/*/test-report.json'))
    smoke = Path('work/faceolat/training-task-fov-verification/runs/hdr/frozen/combined/held-out-example.npz')
    reference = smoke.is_file()
    if reference:
        with np.load(smoke) as sample:
            previews(sample['reference'], output/'reference', sample['fov'])
    if not sources:
        html({}, {}, reference, output)
        return
    shots = film.selected_shots()
    fov_masks = {}
    images, prepared = film.prepare(shots, output, fov_masks=fov_masks)
    encoder = lighting.backbone()
    with torch.autocast('cuda', dtype=torch.bfloat16):
        features = {}
        for key, views in images.items():
            sequence = sorted(views)
            tokens = hdr.pool(lighting.patch_features(encoder, torch.cat([views[v] for v in sequence]).cuda()))
            features[key] = dict(zip(sequence, tokens, strict=True))
    del encoder
    records = {key: {**{a: row[a] for a in ('title', 'role', 'source')}, 'models': {}}
               for key, row in sorted(prepared.items(), key=lambda item: 'credit' not in item[1])}
    counts = {}
    for report in sources:
        regime, mode = report.relative_to(root/'runs/hdr').parts[:2]
        name = f'{regime}/{mode}'
        views = lighting.ARMS[mode]
        model = hdr.PanoramaViT(regime == 'scratch', views).cuda().eval()
        model.load_state_dict(torch.load(report.parent/'best.pt', weights_only=True, map_location='cpu'))
        counts[name] = 0
        for key in records:
            inputs = images[key] if regime == 'scratch' else features[key]
            if key not in fov_masks or any(view not in inputs for view in views):
                continue
            samples = [inputs[view].reshape(1, *inputs[view].shape[-3:]).cuda() if regime == 'scratch'
                       else inputs[view][None] for view in views]
            with torch.autocast('cuda', dtype=torch.bfloat16):
                linear = hdr.decode(model(samples))[0].cpu().numpy()
            if not np.isfinite(linear).all():
                raise ValueError(f'Invalid film HDR output from {name} for {key}')
            relative = f'assets/{key}/{regime}/{mode}'
            previews(linear, output/relative, fov_masks[key])
            records[key]['models'][name] = relative
            counts[name] += 1
        print(f'HDR film stills · {name} · {counts[name]}/{len(records)}', flush=True)
    for key, row in records.items():
        if not row['models']:
            row['reason'] = ('A common corneal field of view could not be fitted.' if key not in fov_masks else
                             'The available checkpoints require eye inputs this frame could not provide.')
    write_json(output/'predictions.json', {'models': counts, 'stills': records,
                                         'radiance': 'relative linear RGB OpenEXR with field-of-view alpha'})
    html(records, counts, reference, output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=hdr.RUN)
    parser.add_argument('--output', type=Path, default=hdr.DEMO)
    args = parser.parse_args()
    run(args.root, args.output)
