"""Compile the portable SIGGRAPH edition using a closed list of report inputs."""

import argparse
import importlib.util
import json
import re
from pathlib import Path
from shutil import copy2
import subprocess
import sys
from tempfile import TemporaryDirectory

from build_archive import OUT, ROOT, manifest
from degradation_table import OUTPUT as DEGRADATION_TABLE, SOURCE as DEGRADATION_SOURCE, render_table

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
EYENERF_FIGURES = {
    'capture-6-full.png': 'capture-6-full.png',
    'film-comparison.png': 'film-comparison.png',
    'film-sequence-comparison.png': 'film-sequence/comparison.png',
}
SELECTED_FILM_PANELS = {
    'joan-of-arc-center-rgb.png': 'film/the-passion-of-joan-of-arc--primary/view-2-rgb.png',
    'vivre-sa-vie-center-rgb.png': 'film/vivre-sa-vie--primary/view-2-rgb.png',
    'vivre-sa-vie-center-depth.png': 'film/vivre-sa-vie--primary/view-2-depth.png',
    'persona-center-rgb.png': 'film/persona--backup/view-2-rgb.png',
    'come-and-see-center-depth.png': 'film/come-and-see--primary/view-2-depth.png',
    'apocalypse-now-center-rgb.png': 'film/apocalypse-now--primary/view-2-rgb.png',
    'apocalypse-now-center-depth.png': 'film/apocalypse-now--primary/view-2-depth.png',
}
MAIN_PAGES = 9
REFERENCE_PAGES = 1
REPORT_PAGES = 20
APPENDIX_PAGES = REPORT_PAGES - MAIN_PAGES - REFERENCE_PAGES
APPENDIX_HEADING = re.compile(r'^\s*A\s+Lighting Arm Tables\b', re.M)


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
    sequence = json.loads((EYENERF / 'film-sequence/index.json').read_text())
    for name, source in EYENERF_FIGURES.items():
        copy2(EYENERF / source, CANON / 'figures' / name)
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
        for name, source in EYENERF_FIGURES.items():
            copy2(EYENERF / source, stage / 'figures' / name)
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
            'eyenerf_sequence_frames': len(sequence['shot']['frames']),
            'eyenerf_sequence_budgets': sorted(map(int, sequence['fits'])),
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
    print(f'Archive edition ready at {dest}. A verified build records {completed}/{planned} scored runs.')


def rebuild_portable(expected):
    """Compile the editable archive edition without the workstation media tree."""
    status = json.loads((OUT / 'data/status.json').read_text())
    completed = status['lighting_runs']['scored']
    planned = status['lighting_runs']['planned']
    if (completed, planned) != (expected, expected):
        raise ValueError(f'Expected {expected}/{expected} scored arms; found {completed}/{planned}.')
    dest = REPORT / PDF_NAME
    edition = REPORT / 'edition.json'
    metadata = json.loads(edition.read_text())
    sequence = json.loads((EYENERF / 'film-sequence/index.json').read_text())
    for name, source in (EYENERF_FIGURES | SELECTED_FILM_PANELS).items():
        copy2(EYENERF / source, REPORT / 'figures' / name)
    DEGRADATION_TABLE.write_text(render_table(json.loads(DEGRADATION_SOURCE.read_text())))
    sources = sorted(str(path.relative_to(REPORT)) for path in REPORT.rglob('*')
                     if path.is_file() and path not in {edition, dest})
    with TemporaryDirectory(prefix='rc-portable-siggraph-') as temp:
        command = ['/usr/bin/latexmk', '-pdf', '-interaction=nonstopmode', '-halt-on-error',
                   '-file-line-error', f'-outdir={temp}', 'paper.tex']
        result = subprocess.run(command, cwd=REPORT, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True)
        if result.returncode:
            raise RuntimeError(result.stdout)
        log = (Path(temp) / 'paper.log').read_text()
        problems = [line for line in log.splitlines()
                    if re.search(r'Overfull |undefined (references|citations)|LaTeX Warning: (Reference|Citation)', line)]
        if problems:
            raise ValueError('Portable report layout or references need attention:\n' + '\n'.join(problems))
        pdf = Path(temp) / 'paper.pdf'
        info = subprocess.check_output(['/usr/bin/pdfinfo', str(pdf)], text=True)
        pdf_text = subprocess.check_output(['/usr/bin/pdftotext', '-raw', str(pdf), '-'], text=True)
        words = ' '.join(pdf_text.split())
        demos = status['demos']
        evidence = (f'{completed} of {planned} lighting arms', f'{demos["direction_models"]} direction checkpoints',
                    f'{demos["hdr_models"]} HDR checkpoints', 'Three-input comparison', 'Where performance degrades most',
                    'Supporting Experiments', 'Related Work')
        if any(item not in words for item in evidence):
            raise ValueError(f'Report evidence does not match the portable archive: {evidence}')
        pages = int(re.search(r'^Pages:\s+(\d+)', info, re.M).group(1))
        page_text = pdf_text.split('\f')
        starts = [page for page, text in enumerate(page_text, 1) if APPENDIX_HEADING.search(text)]
        if starts != [MAIN_PAGES + REFERENCE_PAGES + 1] or pages != REPORT_PAGES:
            raise ValueError(f'Expected {MAIN_PAGES} main, {REFERENCE_PAGES} reference, and {APPENDIX_PAGES} appendix pages. '
                             f'Appendix starts on {starts}, total {pages}.')
        main = ' '.join(' '.join(page_text[:MAIN_PAGES]).split())
        for heading in ('Research question (RQ).', 'Sub-RQ 1. Lamp direction', 'Sub-RQ 2. Dense HDR',
                        'Sub-RQ 3. Explicit stereo', 'Sub-RQ 4. Scene reconstruction', 'Transfer test',
                        'Limitations', 'Vary corneal pixel density on the same exposures.'):
            if heading not in main:
                raise ValueError(f'Main report is missing {heading!r}.')
        references = [page for page, text in enumerate(page_text, 1)
                      if re.search(r'^\s*References\s*$', text, re.M)]
        if references != [MAIN_PAGES + 1]:
            raise ValueError(f'Expected the References heading on page {MAIN_PAGES + 1}. Found {references}.')
        staged = dest.with_suffix('.tmp')
        copy2(pdf, staged)
        staged.replace(dest)
        metadata.update(completed_lighting_runs=completed, planned_lighting_runs=planned,
                        stills=demos['stills'], direction_checkpoints=demos['direction_models'],
                        hdr_checkpoints=demos['hdr_models'],
                        eyenerf_film_panels=SELECTED_FILM_PANELS,
                        eyenerf_sequence_frames=len(sequence['shot']['frames']),
                        eyenerf_sequence_budgets=sorted(map(int, sequence['fits'])),
                        pages=pages, main_pages=MAIN_PAGES, reference_pages=REFERENCE_PAGES,
                        appendix_start_page=starts[0], appendix_pages=APPENDIX_PAGES,
                        source_files=sources)
        edition.write_text(json.dumps(metadata, indent=2) + '\n')
    manifest()
    print(f'Rebuilt {metadata["main_pages"]} main, {metadata["reference_pages"]} reference, '
          f'and {metadata["appendix_pages"]} appendix pages '
          f'with {completed}/{planned} scored arms.')

if __name__ == '__main__':
    arg = argparse.ArgumentParser()
    arg.add_argument('--expected', type=int, required=True)
    arg.add_argument('--portable', action='store_true', help='Compile the checked-in editable sources.')
    args = arg.parse_args()
    build = rebuild_portable if args.portable else export
    build(args.expected)
