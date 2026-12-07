"""Validate the portable evidence independently of the original workstation."""

from collections import Counter
from hashlib import sha256
from pathlib import Path
from statistics import mean, median
import gzip
import json
import math
import re
import subprocess

from degradation_table import OUTPUT as DEGRADATION_TABLE, SOURCE as DEGRADATION_SOURCE, render_table
from export_ablation_runs import LEDGER as ABLATION_LEDGER, REFERENCE as ABLATION_REFERENCE, runs as ablation_specs
from export_ablation_runs import score_values, test_statistics

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
DEMO = ROOT / 'demos'
SECRET_URL = re.compile(r'(?i)(?:https?://\S+[?&](?:token|signature|sig|x-amz-signature)=|/home/[^/\s]+/|/mnt/[^/\s]+/|/data/ishayu/)')
FILE_NAMES = set()


def read(path):
    content = gzip.decompress(path.read_bytes()) if path.suffix == '.gz' else path.read_bytes()
    document = content.decode()
    if SECRET_URL.search(document):
        raise ValueError(f'Private path or access URL in {path.relative_to(ROOT)}')
    return json.loads(document)


def checked(path):
    if not path.is_file():
        raise FileNotFoundError(path)
    FILE_NAMES.add(path)
    return path


def report_scores():
    index = read(DATA / 'faceolat/run-index.json')
    status = read(DATA / 'status.json')
    assert len(index) == status['lighting_runs']['planned'] == status['lighting_runs']['scored'] == 72
    assert Counter((r['cohort'], r['task']) for r in index) == {
        ('training-v1', 'direct'): 12, ('training-v1', 'mixed'): 12,
        ('training-full', 'direct'): 12, ('training-full', 'mixed'): 12,
        ('training-hdr', 'direction'): 12, ('training-hdr', 'hdr'): 12,
    }
    eyes_only = [r for r in index if (r['regime'], r['arm']) == ('scratch', 'eyes')]
    assert len(eyes_only) == 6
    for run in eyes_only:
        assert run['status'] == 'scored' and run['saved_epochs'] == 300
        history = read(checked(ROOT / run['history']))
        assert len(history) == history[-1]['epoch'] == 300
    assert Counter(r['status'] for r in index)['scored'] == status['lighting_runs']['scored']
    base = DATA / 'faceolat'
    for folder in sorted(base.glob('*/*/scores.json.gz')):
        data = read(folder)
        cohort, task = folder.relative_to(base).parts[:2]
        rows, score_map = data['rows'], data['scores_by_arm']
        assert rows and all(row['person'].startswith('F') for row in rows)
        planned = {r['regime'] + '/' + r['arm']: r for r in index
                   if r['cohort'] == cohort and r['task'] == task and r['status'] == 'scored'}
        assert set(planned) == set(score_map)
        for arm, metrics in score_map.items():
            saved = read(checked(ROOT / planned[arm]['test_report']))
            assert saved['test_examples'] == len(rows)
            assert all(len(values) == len(rows) for values in metrics.values())
            if cohort == 'training-hdr':
                for key, values in metrics.items():
                    # The training ledger reduces all exposures in float32; Python sums in higher precision.
                    assert math.isclose(mean(values), saved['overall'][key], rel_tol=5e-6, abs_tol=2e-6)
            else:
                assert math.isclose(median(v for r, v in zip(rows, metrics['error_deg'], strict=True)
                                           if r['primary']), saved['median_primary_error_deg'])
    transfer = read(DATA / 'becominglit/paired-transfer.json')
    assert len(transfer['exposures']) == 20
    assert len({row['person'] for row in transfer['exposures']}) == 5
    assert all('frame' not in row and 'capture_sha256' not in row for row in transfer['exposures'])
    table = read(checked(DATA / 'three-input-comparison.json'))
    assert table['inputs'] == ['portrait', 'eyes', 'combined']
    assert table['regimes'] == ['frozen', 'scratch'] and len(table['metrics']) == 12
    for row in table['metrics']:
        for regime in table['regimes']:
            assert set(row['values'][regime]) == set(table['inputs'])
            assert all(math.isfinite(value) for value in row['values'][regime].values())
    example = read(checked(DATA / 'figure_inputs/held-out-model-radiance.json.gz'))
    assert set(example) == {f'{regime}/{arm}' for regime in table['regimes'] for arm in table['inputs']}
    return status


def verify_person_gains(gains, saved):
    assert gains == saved['person_median_gain_deg']
    assert saved['people'] == len(gains)
    assert saved['people_improved'] == sum(gain > 0 for gain in gains.values())
    assert math.isclose(saved['mean_person_median_gain_deg'], mean(gains.values()), abs_tol=1e-12)


def paired_gain(rows, indices, alternative, original, saved):
    by_person = {}
    for i in indices:
        by_person.setdefault(rows[i]['person'], []).append(original[i] - alternative[i])
    assert saved['examples'] == len(indices)
    verify_person_gains({person: median(values) for person, values in by_person.items()}, saved)


def paired_control_scores(rows, errors, scopes, results):
    assert set(errors) == {'portrait', 'raw_fusion', 'corneal_fusion'}
    assert all(len(values) == len(rows) and all(0 <= value <= 180 for value in values) for values in errors.values())
    assert scopes.keys() == results.keys()
    for name, indices in scopes.items():
        result = results[name]
        for arm, values in errors.items():
            assert math.isclose(result['median_error_deg'][arm], median(values[i] for i in indices))
        for key, saved in result['paired_gain_deg'].items():
            alternative, original = key.split('_vs_')
            paired_gain(rows, indices, errors[alternative], errors[original], saved)


def representation_controls():
    root = DATA / 'faceolat/training-full'
    raw = root / 'raw-camera-control.json.gz'
    if not raw.is_file():
        return
    control = read(checked(raw))
    reference = checked(root / 'direct/scores.json.gz')
    digest = sha256(reference.read_bytes()).hexdigest()
    assert control['reference_sha256'] == digest
    baseline = read(reference)
    rows = baseline['rows']
    errors = {
        'portrait': baseline['scores_by_arm']['frozen/portrait']['error_deg'],
        'corneal_fusion': baseline['scores_by_arm']['frozen/combined']['error_deg'],
        'raw_fusion': control['raw_fusion_error_deg'],
    }
    primary = [i for i, row in enumerate(rows) if row['primary']]
    scopes = {'primary': primary, 'alternate': [i for i, row in enumerate(rows) if not row['primary']],
              'primary_confirmation': [i for i in primary if rows[i]['confirmation']]}
    paired_control_scores(rows, errors, scopes, control['results'])
    if 'primary_support' in control:
        support = control['primary_support']
        counts = support['eyes_with_support']
        assert support['criterion_deg'] == 12 and len(counts) == len(primary)
        assert set(counts) == {0, 1, 2}
        for n in (0, 1, 2):
            indices = [i for i, count in zip(primary, counts, strict=True) if count == n]
            paired_gain(rows, indices, errors['corneal_fusion'], errors['raw_fusion'],
                        support['corneal_over_raw'][str(n)])

    repeats = root / 'representation-seeds.json.gz'
    seed_results = {}
    if repeats.is_file():
        repeated = read(checked(repeats))
        assert repeated['reference_sha256'] == digest
        seed_results = repeated['seeds']
        for seed, record in seed_results.items():
            assert all(protocol['seed'] == int(seed) for protocol in record['protocols'].values())
            paired_control_scores(rows, record['scores_deg'], scopes, record['results'])
        if 'portrait_replay' in repeated:
            replay = repeated['portrait_replay']
            values = replay['scores_deg']
            assert replay['seed'] == 607 and replay['protocol']['mode'] == 'portrait'
            assert len(values) == len(rows) and all(0 <= value <= 180 for value in values)
            assert math.isclose(replay['median_primary_error_deg'], median(values[i] for i in primary))
            absolute_difference = mean(abs(values[i] - errors['portrait'][i]) for i in primary)
            assert math.isclose(replay['mean_absolute_primary_difference_deg'], absolute_difference)
            paired_gain(rows, primary, values, errors['portrait'], replay['paired_primary_gain_deg'])

    for name in ('camera-lamp-sector-holdout.json.gz', 'camera-lamp-negative-sector-holdout.json.gz'):
        sector = root / name
        if not sector.is_file():
            continue
        holdout = read(checked(sector))
        assert holdout['reference_sha256'] == digest
        lamps = set(holdout['protocol']['withheld_lamps'])
        subset = [rows[i] for i in primary]
        masks = {'held_out_lamps': [i for i, row in enumerate(subset) if row['lamp'] in lamps],
                 'seen_lamps': [i for i, row in enumerate(subset) if row['lamp'] not in lamps]}
        paired_control_scores(subset, holdout['scores_deg'], masks, holdout['results'])
        if 'arm_protocols' in holdout:
            protocols = holdout['arm_protocols']
            assert protocols.keys() == holdout['scores_deg'].keys()
            assert all(run['plan'] == holdout['plan_signature'] and run['regime'] == 'frozen'
                       for run in protocols.values())
            assert protocols['portrait']['mode'] == 'portrait'
            assert protocols['raw_fusion'] == protocols['corneal_fusion']
        if 'shuffle' in holdout:
            shuffled = holdout['shuffle']
            if 'arm_protocols' in holdout:
                assert shuffled['protocol'] == protocols['corneal_fusion']
            values = shuffled['scores_deg']
            assert len(values) == len(subset) and all(0 <= value <= 180 for value in values)
            for label, indices in masks.items():
                saved = shuffled['results'][label]
                assert math.isclose(saved['median_error_deg'], median(values[i] for i in indices))
                paired_gain(subset, indices, holdout['scores_deg']['corneal_fusion'], values, saved['ordered_gain'])
            if 'ordered_gain_unseen_minus_seen' in shuffled:
                results = shuffled['results']
                unseen = results['held_out_lamps']['ordered_gain']['person_median_gain_deg']
                seen = results['seen_lamps']['ordered_gain']['person_median_gain_deg']
                assert unseen.keys() == seen.keys()
                verify_person_gains({person: gain - seen[person] for person, gain in unseen.items()},
                                    shuffled['ordered_gain_unseen_minus_seen'])

    primary_rows = [rows[i] for i in primary]
    primary_indices = range(len(primary_rows))
    portrait = [errors['portrait'][i] for i in primary]
    corneal = [errors['corneal_fusion'][i] for i in primary]
    raw_scores = [errors['raw_fusion'][i] for i in primary]
    shuffle = root / 'angular-shuffle-control.json.gz'
    shuffle_scores = None
    if shuffle.is_file():
        shuffled = read(checked(shuffle))
        assert shuffled['reference_sha256'] == digest
        shuffle_scores = shuffled['shuffled_fusion_error_deg']
        assert len(shuffle_scores) == len(primary) and all(0 <= value <= 180 for value in shuffle_scores)
        assert math.isclose(shuffled['median_shuffled_fusion_error_deg'], median(shuffle_scores))
        paired_gain(primary_rows, primary_indices, corneal, shuffle_scores, shuffled['corneal_over_shuffled'])
        paired_gain(primary_rows, primary_indices, shuffle_scores, portrait, shuffled['shuffled_over_portrait'])
        paired_gain(primary_rows, primary_indices, raw_scores, shuffle_scores, shuffled['raw_over_shuffled'])
        if 'seed_608' in shuffled:
            shuffle_repeat = shuffled['seed_608']
            values = shuffle_repeat['scores_deg']
            assert shuffle_repeat['protocol']['seed'] == 608
            assert len(values) == len(primary) and all(0 <= value <= 180 for value in values)
            assert math.isclose(shuffle_repeat['median_error_deg'], median(values))
            repeated_corneal = seed_results['608']['scores_deg']['corneal_fusion']
            paired_gain(primary_rows, primary_indices, [repeated_corneal[i] for i in primary], values,
                        shuffle_repeat['corneal_over_shuffled'])

    masks = root / 'angular-mask-control.json.gz'
    if masks.is_file():
        assert shuffle_scores is not None
        control = read(checked(masks))
        assert control['reference_sha256'] == digest
        values = control['mask_error_deg']
        assert len(values) == len(primary) and all(0 <= value <= 180 for value in values)
        assert math.isclose(control['median_mask_error_deg'], median(values))
        paired_gain(primary_rows, primary_indices, values, portrait, control['mask_over_portrait'])
        paired_gain(primary_rows, primary_indices, corneal, values, control['corneal_over_mask'])
        paired_gain(primary_rows, primary_indices, shuffle_scores, values, control['shuffled_over_mask'])


def ablation_runs():
    ledger = read(checked(ABLATION_LEDGER))
    reference = checked(ABLATION_REFERENCE)
    assert ledger['reference_sha256'] == sha256(reference.read_bytes()).hexdigest()
    rows = read(reference)['rows']
    primary = [row for row in rows if row['primary']]
    records = ledger['runs']
    specs = list(ablation_specs())
    assert set(records) == {run.name for run in specs}
    packages = {}
    for run in specs:
        record = records[run.name]
        assert record['seed'] == run.seed and record['primary_only'] == run.primary_only
        assert record['scores'] == run.score_source
        if run.package not in packages:
            package = read(checked(ABLATION_LEDGER.parent / run.score_source['file']))
            assert package['reference_sha256'] == ledger['reference_sha256']
            packages[run.package] = package
        scores = score_values(packages[run.package], run)
        protocol = record['protocol']
        history = record['validation_history']
        assert protocol['task'] == 'direct' and protocol['regime'] == 'frozen'
        assert protocol['phases'] == [['base', 20, 0.0003]]
        assert [row['epoch'] for row in history] == list(range(1, 21))
        assert all(row['phase'] == 'base' and row['microbatch'] == protocol['micro']
                   and 0 <= row['val_sh_mse'] < math.inf and 0 < row['seconds'] < math.inf for row in history)
        assert record['selected_epoch'] == min(history, key=lambda row: row['val_sh_mse'])['epoch']
        test = record['test_report']
        assert test['task'] == 'direct' and 0 <= test['unresolved'] <= len(scores)
        expected = test_statistics(primary if run.primary_only else rows, scores)
        assert all(test[key] == value for key, value in expected.items()), run.name
    print(f'Verified {len(records)} scored ablation runs and their validation histories.')


def sensitivity_controls():
    calibration = DATA / 'faceolat/training-full/limbus-prior-control.json.gz'
    if calibration.is_file():
        result = read(checked(calibration))
        source = checked(DATA / 'faceolat/training-full/direct/scores.json.gz')
        assert result['reference_sha256'] == sha256(source.read_bytes()).hexdigest()
        reference = read(source)
        indices = [i for i, row in enumerate(reference['rows']) if row['primary']]
        prior = result['limbus_prior_error_deg']
        assert len(indices) == len(prior) == result['attempted']
        assert sum(error is not None for error in prior) == result['scored']
        assert all(error is None or 0 <= error <= 180 for error in prior)
        portrait = reference['scores_by_arm']['frozen/portrait']['error_deg']
        corneal = reference['scores_by_arm']['frozen/combined']['error_deg']
        estimates = {'portrait': [portrait[i] for i in indices],
                     'calibrated': [corneal[i] for i in indices],
                     'limbus_prior_with_fallback': [portrait[i] if e is None else e
                                                    for i, e in zip(indices, prior, strict=True)]}
        for label, values in estimates.items():
            assert math.isclose(result['median_deg'][label], median(values))

    optical = DATA / 'faceolat/training-full/optical-limbus-prior.json.gz'
    if optical.is_file():
        result = read(checked(optical))
        source = checked(DATA / 'faceolat/training-full/direct/scores.json.gz')
        assert result['reference_sha256'] == sha256(source.read_bytes()).hexdigest()
        rows = read(source)['rows']
        scores = result['scores']
        assert result['attempted_eye_exposures'] == 2 * sum(row['primary'] for row in rows)
        assert result['scored_eye_glints'] == len(scores) == len({(s['case_index'], s['eye']) for s in scores})
        assert all(s['eye'] in (0, 1) and 0 <= s['case_index'] < len(rows) and rows[s['case_index']]['primary']
                   for s in scores)
        for label in ('limbus_prior', 'calibrated'):
            assert math.isclose(result[f'{label}_median_deg'], median(s[f'{label}_deg'] for s in scores))

    hdr = DATA / 'faceolat/training-hdr/hdr-represented-energy-quartiles.json'
    if hdr.is_file():
        result = read(checked(hdr))
        source = checked(DATA / 'faceolat/training-hdr/hdr/scores.json.gz')
        assert result['reference_sha256'] == sha256(source.read_bytes()).hexdigest()
        rows = read(source)['rows']
        assert result['examples'] == len(rows)
        assert result['people'] == len({row['person'] for row in rows})
        boundaries = (-math.inf, *result['cutpoints'], math.inf)
        for quartile, (lo, hi) in enumerate(zip(boundaries, boundaries[1:]), 1):
            values = [row['represented_energy'] for row in rows if lo <= row['represented_energy'] < hi]
            for regime in ('frozen', 'scratch'):
                saved = result['results'][regime][f'quartile_{quartile}']
                assert saved['examples'] == len(values)
                assert math.isclose(saved['median_represented_fraction'], median(values))

    raw_transfer = DATA / 'becominglit/raw-camera-control.json'
    if raw_transfer.is_file():
        result = read(checked(raw_transfer))
        source = checked(DATA / 'becominglit/paired-transfer.json')
        assert result['reference_sha256'] == sha256(source.read_bytes()).hexdigest()
        reference = read(source)
        rows = reference['exposures']
        records = result['scores']
        assert len(records) == len(rows) == result['matched_exposures']
        raw_by_person = {}
        for row, record in zip(rows, records, strict=True):
            assert row['exposure'] == record['exposure'] and row['person'] == record['person']
            raw_by_person.setdefault(row['person'], []).append(record['raw_fusion_error_deg'])
        estimates = result['person_weighted_mean_error_deg']
        baseline = reference['summary']['training-full/frozen']['subject_weighted_mean_deg']
        assert len(raw_by_person) == result['people']
        assert math.isclose(estimates['raw_fusion'], mean(mean(values) for values in raw_by_person.values()))
        assert math.isclose(estimates['portrait'], baseline['portrait'])
        assert math.isclose(estimates['corneal_fusion'], baseline['combined'])


def demo_assets(status):
    manifest = read(DEMO / 'predictions.json')
    film = manifest['stills']
    assert len(film) == status['demos']['stills'] == 24
    assert len(manifest['models']) == status['demos']['direction_models'] == 60
    hdr = {mode for row in film.values() for mode in row['hdr']}
    assert len(hdr) == status['demos']['hdr_models'] == 12
    tasks = {key.rsplit('/', 2)[0] for key in manifest['models']}
    for regime in ('frozen', 'scratch'):
        for arm in ('portrait', 'eyes', 'combined'):
            mode = f'{regime}/{arm}'
            eligible = 24 if arm == 'portrait' else 19
            assert sum(mode in row['hdr'] for row in film.values()) == 19
            for task in tasks:
                key = f'{task}/{mode}'
                assert sum(key in row['directions'] for row in film.values()) == eligible
    assert sum(len(row['directions']) for row in film.values()) == status['demos']['direction_predictions']
    assert sum(len(row['hdr']) for row in film.values()) == status['demos']['hdr_maps']
    assert sum(len(row['scene']) for row in film.values()) == status['demos']['scene_maps']
    for still in film.values():
        for location in still['hdr'].values():
            model = DEMO / location
            for exposure in (-4, -2, 0, 2, 4):
                checked(model / f'ev{exposure:+}.png')
            radiance = read(checked(model / 'radiance.json.gz'))
            assert (radiance['width'], radiance['height']) == (128, 64)
            assert len(radiance['data']) == 64 and all(len(row) == 128 for row in radiance['data'])
            assert all(len(p) == 4 and 0. <= p[3] <= 1. for row in radiance['data'] for p in row)
        for model in still['scene'].values():
            location = DEMO / model['folder']
            checked(location / 'depth.png')
            data = read(checked(location / 'depth.json.gz'))
            assert len(data['depth_m']) == len(data['support'])
            assert all(len(z) == len(m) for z, m in zip(data['depth_m'], data['support'], strict=True))


def eyenerf_assets():
    folder = ROOT / 'eyenerf'
    if not (folder / 'README.md').is_file():
        return
    capture = read(checked(folder / 'capture-6.json'))
    assert capture['full_run']['checkpoint_step'] + 1 == capture['full_run']['training_steps'] == 30000
    for name in ('capture-6-full.png', 'capture-6-ablations.png'):
        assert sha256(checked(folder / name).read_bytes()).hexdigest() == capture['figures'][name]
    film = folder / 'film'
    index = read(checked(film / 'index.json'))
    gallery = read(DEMO / 'predictions.json')['stills']
    assert index['depth_opacity_threshold'] == 0.5
    assert index['stills'].keys() == gallery.keys()
    expected = {'index.json'}

    def verify_fit(fit):
        assert 0 < fit['rays_per_step'] <= fit['requested_rays_per_step']
        assert len(fit['camera_to_worlds']) == len(fit['views']) == 3
        for view in fit['views']:
            assert 0 <= view['depth_visible_fraction'] <= 1
            assert 0 <= view['rgb_p99_8bit'] <= 255
            for kind in ('rgb', 'depth'):
                path = (film / view[kind]).resolve()
                assert path.is_relative_to(film.resolve()) and path.suffix == '.png'
                assert view[kind] not in expected
                assert sha256(checked(path).read_bytes()).hexdigest() == view[f'{kind}_sha256']
                expected.add(view[kind])

    for key, fit in index['stills'].items():
        assert all(fit[field] == gallery[key][field] for field in ('title', 'native_samples', 'source_credit'))
        if fit['status'] == 'rendered':
            verify_fit(fit)
        else:
            assert fit['status'] == 'unavailable' and fit['reason']
    for fit in index['diagnostics'].values():
        source = index['stills'][fit['still_key']]
        assert fit['source_sha256'] == source['source_sha256']
        verify_fit(fit)
    assert expected == {p.relative_to(film).as_posix() for p in film.rglob('*') if p.is_file()}


def files():
    for row in read(DATA / 'files.json'):
        p = checked(ROOT / row['file'])
        assert p.stat().st_size == row['bytes']
        assert sha256(p.read_bytes()).hexdigest() == row['sha256']
        if p.suffix in ('.json', '.gz'):
            read(p)
    assert len([p for p in (ROOT / 'figures').glob('*.png')]) == 15
    print(f'Checked {len(FILE_NAMES):,} named archive files.')


def eyenerf_sequence_assets():
    folder = ROOT / 'eyenerf/film-sequence'
    index = read(checked(folder / 'index.json'))
    count = len(index['shot']['frames'])
    assert index['depth_opacity_threshold'] == 0.5
    assert index['shot']['anchor'] in index['shot']['frames']
    assert len(index['virtual_camera']['camera_to_worlds']) == 3
    expected = {'comparison.png'}
    for budget in index['fits'].values():
        assert set(budget) == {'single-frame', 'sequence'}
        for arm, images in budget.items():
            sampling = images['sampling']
            assert sampling['effective_rays_per_step'] == index['training_protocol']['rays_per_step']
            assert len(sampling['post_erosion_samples']) == (2 if arm == 'single-frame' else 2 * count)
            assert 0 <= images['depth_visible_fraction'] <= 1
            assert 0 <= images['fraction_of_supported_depth_below_near_threshold'] <= 1
            expected.update(images[k] for k in ('center_rgb', 'center_depth'))
    assert index['asset_sha256'].keys() == expected
    assert {p.relative_to(folder).as_posix() for p in folder.rglob('*') if p.is_file()} == expected | {'index.json'}
    for name, digest in index['asset_sha256'].items():
        assert sha256(checked(folder / name).read_bytes()).hexdigest() == digest
    return index


def report_edition(status):
    folder = ROOT / 'report'
    metadata = folder / 'edition.json'
    if not metadata.exists():
        return
    record = read(metadata)
    runs = status['lighting_runs']
    assert record['completed_lighting_runs'] == runs['scored']
    assert record['planned_lighting_runs'] == runs['planned'] == 72
    assert record['stills'] == status['demos']['stills'] == 24
    assert record['direction_checkpoints'] == status['demos']['direction_models'] == 60
    assert record['hdr_checkpoints'] == status['demos']['hdr_models'] == 12
    if 'eyenerf_film_fits' in record:
        eye = ROOT / 'eyenerf'
        index = read(eye / 'film/index.json')
        fits = [row for row in index['stills'].values() if row['status'] == 'rendered']
        assert record['eyenerf_film_fits'] == len(fits)
        assert record['eyenerf_film_titles'] == len({row['title'] for row in fits})
        for name in ('capture-6-full.png', 'film-comparison.png'):
            assert checked(folder / 'figures' / name).read_bytes() == checked(eye / name).read_bytes()
        for name, source in record.get('eyenerf_film_panels', {}).items():
            assert checked(folder / 'figures' / name).read_bytes() == checked(eye / source).read_bytes()
    pdf_name = 'corneal-imaging-siggraph-report.pdf'
    expected = set(record['source_files']) | {metadata.name, pdf_name}
    assert expected == {str(p.relative_to(folder)) for p in folder.rglob('*') if p.is_file()}
    pdf = checked(folder / pdf_name)
    info = subprocess.run(['/usr/bin/pdfinfo', str(pdf)], check=True, capture_output=True, text=True).stdout
    extracted = subprocess.run(['/usr/bin/pdftotext', '-raw', str(pdf), '-'], check=True,
                               capture_output=True, text=True).stdout
    pages = int(re.search(r'^Pages:\s+(\d+)', info, re.M).group(1))
    assert pages == record['pages']
    text = ' '.join(extracted.split())
    assert f'{runs["scored"]} of {runs["planned"]} lighting arms' in text
    assert '60 direction checkpoints' in text and '12 HDR checkpoints' in text
    assert 'Three-input comparison' in text
    assert 'complete film demonstration roster' in text.lower()
    if 'appendix_pages' in record:
        starts = [page for page, content in enumerate(extracted.split('\f'), 1)
                  if re.search(r'^\s*A\s+Lighting Arm Tables\b', content, re.M)]
        assert starts == [record['appendix_start_page']]
        assert record['appendix_pages'] == pages - starts[0] + 1
        if 'reference_pages' in record:
            assert record['main_pages'] in (9, 10) and record['reference_pages'] == 1
            reference_page = record['main_pages'] + 1
            assert starts == [reference_page + record['reference_pages']]
            assert pages == 20
            sections = extracted.split('\f')
            assert re.search(r'^\s*References\s*$', sections[reference_page - 1], re.M)
            main = ' '.join(' '.join(sections[:record['main_pages']]).split())
            assert all(heading in main for heading in
                       ('Limitations', 'Vary corneal pixel density on the same exposures.'))
            assert 'Related Work' in text and 'Supporting Experiments' in text
        elif 'main_pages' in record:
            assert record['main_pages'] == starts[0] - 1 == 8
            assert record['appendix_pages'] == 8
            main = ' '.join(' '.join(extracted.split('\f')[:record['main_pages']]).split())
            assert all(heading in main for heading in
                       ('Limitations', 'Vary corneal pixel density on the same exposures.', 'References'))
            assert 'Supporting Experiments' in text
        else:
            assert 1 <= record['appendix_pages'] <= 8
        assert checked(DEGRADATION_TABLE).read_text() == render_table(read(DEGRADATION_SOURCE))
        assert 'Where performance degrades most' in text
    else:
        assert pages >= 20
    if 'eyenerf_film_fits' in record:
        assert any(heading in text for heading in ('Sub-RQ 4. Scene reconstruction',
                                                  'RQ5 Novel-view scene rendering from corneal reflections'))
        assert f"rendered {record['eyenerf_film_fits']} of the {record['stills']} stills" in text
    if 'eyenerf_sequence_frames' in record:
        sequence = eyenerf_sequence_assets()
        assert record['eyenerf_sequence_frames'] == len(sequence['shot']['frames'])
        assert record['eyenerf_sequence_budgets'] == sorted(map(int, sequence['fits']))
        assert checked(folder / 'figures/film-sequence-comparison.png').read_bytes() == checked(
            ROOT / 'eyenerf/film-sequence/comparison.png').read_bytes()
        assert 'Matched film-sequence pilot' in text
        for budget in sequence['fits'].values():
            for fit in budget.values():
                assert f"{fit['depth_visible_fraction']:.1%}" in extracted


if __name__ == '__main__':
    info = report_scores()
    representation_controls()
    ablation_runs()
    sensitivity_controls()
    demo_assets(info)
    eyenerf_assets()
    report_edition(info)
    files()
    print(info['lighting_runs'], info['demos'])
