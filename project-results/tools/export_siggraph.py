"""Compile the portable SIGGRAPH edition using a closed list of report inputs."""

import argparse
import importlib.util
import json
from pathlib import Path
from shutil import copy2
import subprocess
import sys
from tempfile import TemporaryDirectory

from build_archive import OUT, ROOT, manifest

REPORT = OUT / 'report'
ARCHIVE = OUT / 'figures'
CANON = ROOT / 'work/scientific-report/siggraph'
QA = CANON.parent / 'qa/archive-siggraph'
PDF_NAME = 'corneal-imaging-siggraph-report.pdf'
TEX_SOURCES = (
    'paper.tex', 'figures.tex', 'extended-methods.tex', 'extended-results.tex',
    'demo-index.tex', 'references.bib', 'acmart.cls', 'acmart.dtx', 'acmart.ins',
    'ACM-Reference-Format.bst', 'ACM-README',
)
GENERATED = ('status.tex', 'tables.tex', 'extended-tables.tex', 'film-table.tex')
NUMERIC = ('camera.png', 'people.png', 'matched.png', 'training.png', 'external.png', 'depth-ambiguity.png',
           'weakfill.png', 'stereo.png', 'sampling.png', 'eyenerf-coverage.png',
           'held-out-model-hdr.png', 'film-catalog-1.png', 'film-catalog-2.png',
           'film-same-exposure-hdr.png', 'film-scene-depth-modes.png')
EYENERF = OUT / 'eyenerf'
EYENERF_FIGURES = ('capture-6-full.png', 'film-comparison.png')


def report_verifier():
    spec = importlib.util.spec_from_file_location('siggraph_build', CANON / 'build.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.verify


def export(expected):
    status = json.loads((OUT / 'data/status.json').read_text())
    completed = status['lighting_runs']['scored']
    if completed != expected:
        raise ValueError(f'Expected {expected} completed runs in the archive, found {completed}.')
    eye_index = json.loads((EYENERF / 'film/index.json').read_text())
    eye_fits = [row for row in eye_index['stills'].values() if row['status'] == 'rendered']
    for name in EYENERF_FIGURES:
        copy2(EYENERF / name, CANON / 'figures' / name)
    subprocess.run([sys.executable, str(CANON / 'build.py')], check=True, cwd=ROOT)
    planned = status['lighting_runs']['planned']
    if f'{completed} of {planned} lighting arms' not in (CANON / 'generated/status.tex').read_text():
        raise ValueError('The workstation report counted a different set of lighting arms than the archive.')
    QA.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='compile-', dir=QA) as tmp:
        stage = Path(tmp)
        rendered = stage / 'compiled'
        rendered.mkdir()
        (stage / 'figures').mkdir()
        (stage / 'generated').mkdir()
        for name in TEX_SOURCES:
            copy2(CANON / name, stage / name)
        for name in GENERATED:
            copy2(CANON / 'generated' / name, stage / 'generated' / name)
        for name in NUMERIC:
            copy2(ARCHIVE / name, stage / 'figures' / name)
        for name in EYENERF_FIGURES:
            copy2(EYENERF / name, stage / 'figures' / name)
        copy2(CANON / 'figures/catadioptric-rays.png', stage / 'figures/catadioptric-rays.png')
        (stage / 'archive-edition.tex').write_text('\\archiveeditiontrue\n')
        with (QA / 'last-build.log').open('w') as log:
            subprocess.run(['/usr/bin/latexmk', '-pdf', '-interaction=nonstopmode', '-halt-on-error',
                            '-file-line-error', f'-outdir={rendered}', 'paper.tex'],
                           cwd=stage, check=True, stdout=log, stderr=subprocess.STDOUT)
        verify = report_verifier()
        pages = verify(rendered / 'paper.pdf', (rendered / 'paper.log').read_text(), source_dir=stage)
        source_paths = sorted(p for p in stage.rglob('*') if p.is_file() and 'compiled' not in p.relative_to(stage).parts)
        for src in source_paths:
            target = REPORT / src.relative_to(stage)
            target.parent.mkdir(parents=True, exist_ok=True)
            copy2(src, target)
        dest = REPORT / PDF_NAME
        temp_pdf = dest.with_suffix('.tmp')
        copy2(rendered / 'paper.pdf', temp_pdf)
        temp_pdf.replace(dest)
        metadata = {
            'edition': 'Archive edition with portable model-output and quantitative figures',
            'completed_lighting_runs': completed,
            'planned_lighting_runs': planned,
            'stills': status['demos']['stills'],
            'direction_checkpoints': status['demos']['direction_models'],
            'eyenerf_film_fits': len(eye_fits),
            'eyenerf_film_titles': len({row['title'] for row in eye_fits}),
            'pages': pages,
            'source_files': [str(p.relative_to(stage)) for p in source_paths],
        }
        (REPORT / 'edition.json').write_text(json.dumps(metadata, indent=2) + '\n')
    local_reports = OUT / 'local/work/scientific-report'
    for source, destination in [
        (CANON / PDF_NAME, local_reports / 'siggraph' / PDF_NAME),
        (CANON.parent / 'corneal-imaging-siggraph-source.zip', local_reports / 'corneal-imaging-siggraph-source.zip'),
    ]:
        destination.parent.mkdir(parents=True, exist_ok=True)
        copy2(source, destination)
    manifest()
    print(f'Archive edition ready at {dest}. A verified build records {completed}/66 scored runs.')


if __name__ == '__main__':
    arg = argparse.ArgumentParser()
    arg.add_argument('--expected', type=int, required=True)
    export(arg.parse_args().expected)
