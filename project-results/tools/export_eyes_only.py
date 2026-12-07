"""Package the eyes-only follow-up independently of the original report edition."""

import argparse
from collections import Counter
from datetime import datetime
from hashlib import sha256
from pathlib import Path
from shutil import copytree
from zoneinfo import ZoneInfo

import numpy as np

from build_archive import clean, faceolat, read, salted_labels, write


def export(workspace, evaluated, output, salt):
    faceolat_root = workspace/'work/faceolat'
    subjects = read(faceolat_root/'training-hdr/examples/coverage.json')['split']
    people = salted_labels(subjects, 'F', salt.read_bytes())
    runs = faceolat(people, source_root=faceolat_root, archive=output, include_standalone_eyes=True)
    groups = Counter((row['cohort'], row['task']) for row in runs)
    eyes = [row for row in runs if row['regime'] == 'scratch' and row['arm'] == 'eyes']
    if len(groups) != 6 or set(groups.values()) != {12} or len(eyes) != 6:
        raise ValueError('The supplement must include one standalone eyes-only arm in each FaceOLAT task.')
    scored = Counter(row['cohort'] for row in runs if row['status'] == 'scored')
    for name in ('first-direction.json', 'expanded-direction.json', 'matched-direction-and-hdr.json'):
        source = evaluated/'evaluations'/name
        if source.is_file():
            write(output/'data'/name, clean(read(source), people))
    examples = {}
    for regime in ('frozen', 'scratch'):
        for arm in ('portrait', 'eyes', 'combined'):
            name = f'{regime}/{arm}'
            source = faceolat_root/'training-hdr/runs/hdr'/name/'held-out-example.npz'
            if source.is_file():
                with np.load(source) as maps:
                    examples[name] = {key: maps[key].tolist() for key in ('estimate', 'fov', 'native_fov')}
    if examples:
        write(output/'data/held-out-model-radiance.json.gz', examples, compact=True)
    source = evaluated/'evaluations/becominglit/paired-transfer.json'
    if source.is_file():
        transfer = read(source)
        aliases = salted_labels({row['person'] for row in transfer['exposures']}, 'T', salt.read_bytes())
        fields = ('lamp', 'truth_vector', 'truth_az_el_deg', 'native_samples', 'quality', 'models')
        rows = [{'person': aliases[row['person']], **{k: row[k] for k in fields}}
                for row in transfer['exposures']]
        write(output/'data/becominglit.json', {
            'primary': transfer['primary'], 'summary': clean(transfer['summary'], aliases),
            'exposures': clean(rows, aliases),
        })
    copytree(evaluated/'demos', output/'demos', dirs_exist_ok=True)
    predictions = read(output/'demos/predictions.json')
    status = {
        'snapshot_time': datetime.now(ZoneInfo('America/New_York')).isoformat(timespec='minutes'),
        'lighting_runs': {'planned': len(runs), 'scored': sum(scored.values()), 'by_cohort': dict(scored)},
        'pending': [row for row in runs if row['status'] != 'scored'],
        'demos': {'stills': len(predictions['stills']), 'direction_models': len(predictions['models'])},
    }
    write(output/'data/status.json', status)
    (output/'README.md').write_text(
        '# FaceOLAT eyes-only follow-up\n\n'
        '[Run status](data/status.json) · [Held-out runs](data/faceolat/run-index.json) · '
        '[Portable film gallery](demos/index.html)\n\n'
        'This supplement adds independently reconstructed corneal views as the entire image input '
        'for each standalone benchmark. It retains the published comparison rows. Film outputs '
        'are qualitative predictions and the gallery credits the still providers.\n'
    )
    manifest = []
    for path in sorted(output.rglob('*')):
        relative = path.relative_to(output).as_posix()
        if path.is_file() and relative != 'data/files.json':
            manifest.append({'file': relative, 'bytes': path.stat().st_size,
                             'sha256': sha256(path.read_bytes()).hexdigest()})
    write(output/'data/files.json', manifest)
    print(f'Exported {sum(scored.values())}/{len(runs)} scored arms and the portable demonstration gallery.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace', type=Path, required=True)
    parser.add_argument('--evaluated', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    export(args.workspace, args.evaluated, args.output, args.workspace/'project-results/local/subject-label-key')
