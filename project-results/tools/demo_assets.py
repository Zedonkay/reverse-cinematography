"""Package model-generated film predictions for the portable, image-free gallery."""

from collections import Counter
import os
from pathlib import Path
from shutil import copy2

from build_archive import DEMO, FILM, OUT, clean, json, plain, read, write

DEST = OUT / 'demos'
HDR = DEMO / 'hdr'
SCENE = DEMO / 'scene'


def copy_preview(source, destination):
    p = DEST / destination
    p.parent.mkdir(parents=True, exist_ok=True)
    copy2(source, p)


def shareable_output():
    import numpy as np

    os.environ.setdefault('OPENCV_IO_ENABLE_OPENEXR', '1')
    import cv2

    directions = read(DEMO / 'predictions.json')
    hdr = read(HDR / 'predictions.json')
    scene = read(SCENE / 'scene.json')
    films = read(FILM / 'manifest.json')
    out = {'models': {k: {'interpretation': m['reads'], 'stills': m['stills']}
                      for k, m in directions['models'].items()}, 'stills': {}}
    counts = Counter()
    for name, direction in directions['stills'].items():
        displays = {}
        for model, folder in hdr['stills'][name]['models'].items():
            dst = f'hdr/{name}/{model}'
            source = HDR / folder
            rgba = cv2.imread(str(source / 'radiance.exr'), cv2.IMREAD_UNCHANGED)
            if rgba is None or rgba.shape != (64, 128, 4):
                raise ValueError(f'Missing film HDR for {name}/{model}')
            write(DEST / dst / 'radiance.json.gz',
                  {'width': 128, 'height': 64, 'units': 'relative linear RGB',
                   'channels': ['R', 'G', 'B', 'footprint_alpha'],
                   'data': rgba[:, :, [2, 1, 0, 3]].tolist()}, compact=True)
            for stop in (-4, -2, 0, 2, 4):
                image = f'ev{stop:+}.png'
                copy_preview(source / image, f'{dst}/{image}')
            displays[model] = dst
            counts['hdr_maps'] += 1
        structures = {}
        for model, summary in scene[name].get('models', {}).items():
            src = SCENE / 'assets' / name
            dst = f'scene/{name}/{model}'
            with np.load(src / f'{model}.npz') as a:
                values = clean({'depth_m': a['depth_m'].tolist(), 'support': a['corneal_support'].tolist()})
            write(DEST / dst / 'depth.json.gz', values, compact=True)
            copy_preview(src / f'{model}-depth.png', f'{dst}/depth.png')
            structures[model] = {'folder': dst, **summary}
            counts['scene_maps'] += 1
        estimate = direction['estimates']
        counts['direction_predictions'] += len(estimate)
        film = films[name.split('--')[0]]
        out['stills'][name] = {
            'title': direction['title'], 'role': direction['role'], 'year': film['year'],
            'source_credit': direction.get('credit', film['source_page']),
            'native_samples': direction['eyes'].get('native_samples'),
            'directions': estimate, 'earlier_directions': direction.get('earlier', {}),
            'hdr': displays, 'scene': structures,
        }
    counts['stills'] = len(out['stills'])
    counts['direction_models'] = len(out['models'])
    counts['hdr_models'] = len(hdr['models'])
    counts['scene_models'] = len(set(m for e in out['stills'].values() for m in e['scene']))
    write(DEST / 'predictions.json', out)
    payload = json.dumps(out, separators=(',', ':'), ensure_ascii=True, allow_nan=False)
    plain(DEST / 'predictions.js', f'const archive = {payload};\n')
    return dict(counts)
