"""Pool held-out predictions and compare LightMatch input variants by subject."""

import numpy as np
import torch

from reverse_cinematography.io import read_json, write_json
from reverse_cinematography.sphere import angular
from scripts.lightmatch_fusion_audit import PairedTokenInputs
from scripts.lightmatch_paired_audit import CHANNELS, ROOT, LightingHead, lamp_estimate, predict


def scores(errors):
    return {'pairs': len(errors), 'median_deg': float(np.median(errors)),
            'mean_deg': float(np.mean(errors)), 'within_15deg': float(np.mean(errors <= 15))}


def difference(candidate, reference, subjects):
    rng = np.random.default_rng(0)
    people = np.unique(subjects)
    groups = [np.flatnonzero(subjects == person) for person in people]
    resampled = rng.integers(len(groups), size=(800, len(groups)))
    samples = [np.concatenate([groups[i] for i in sample]) for sample in resampled]
    deltas = [np.median(candidate[indices]) - np.median(reference[indices]) for indices in samples]
    return {'median_difference_deg': float(np.median(candidate) - np.median(reference)),
            'subject_bootstrap_95_deg': np.quantile(deltas, [.025, .975]).tolist()}


def main():
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('high')
    rows = read_json(ROOT / 'data' / 'labels.json')
    features = {name: np.load(ROOT / f'features-{name}' / 'pairs.npy', mmap_mode='r') for name in CHANNELS}
    variants = {**features, **{f'portrait-plus-{name}': PairedTokenInputs(features['portrait'], features[name])
                              for name in ('registered', 'shuffled')}}
    report = {'models': {}, 'contrasts': {}}
    results = {}
    subjects = []
    test_rows = []
    head = LightingHead().cuda()
    for name, embedding in variants.items():
        results[name] = {}
        report['models'][name] = {}
        budget_paths = {'4': ROOT / 'runs', '20': ROOT / 'runs'}
        extended = ROOT / 'long-fit'
        if all((extended / name / fold / 'best-through-60.pt').is_file() for fold in ('fold-0', 'fold-1')):
            budget_paths['60'] = extended
        for budget, directory_root in budget_paths.items():
            errors, realized_errors, epochs = [], [], []
            unresolved = 0
            for fold in ('fold-0', 'fold-1'):
                directory = directory_root / name / fold
                test = np.array(read_json(directory / 'split.json')['test'])
                bundle = torch.load(directory / f'best-through-{budget}.pt', map_location='cpu', weights_only=True)
                epochs.append(bundle['epoch'])
                head.load_state_dict(bundle['weights'])
                sh = predict(head, embedding, test)
                delta, null = lamp_estimate(sh)
                unresolved += null
                captures = [rows[i] for i in test]
                if name == 'portrait' and budget == '4':
                    test_rows.extend(captures)
                    subjects.extend(row['person'] for row in captures)
                errors.extend(angular(delta, np.array([row['continuous'] for row in captures])))
                realized_errors.extend(angular(delta, np.array([row['realized'] for row in captures])))
            results[name][budget] = np.array(errors)
            report['models'][name][budget] = {**scores(results[name][budget]), 'selected_epochs': epochs,
                                               'realized_median_deg': float(np.median(realized_errors)),
                                               'zero_difference_count': unresolved}
    for label, candidate, reference in [('registration', 'registered', 'nominal'),
                                        ('eye_order', 'registered', 'shuffled'),
                                        ('extra_eyes', 'portrait-plus-registered', 'portrait'),
                                        ('fusion_order', 'portrait-plus-registered', 'portrait-plus-shuffled')]:
        report['contrasts'][label] = difference(results[candidate]['20'], results[reference]['20'], np.array(subjects))
    most_frequent_guess = np.array([0., 0., 1.])
    report['frontal_guess'] = scores(angular(most_frequent_guess, np.array([row['continuous'] for row in test_rows])))
    supported = [row for row in test_rows if all(error is not None for error in row['glint_errors'].values())]
    report['optical'] = {'coverage': len(supported) / len(test_rows),
                         **{name: scores(np.array([row['glint_errors'][name] for row in supported]))
                            for name in ('nominal', 'registered')}}
    report['lamp_discretization'] = scores(angular(np.array([row['continuous'] for row in test_rows]),
                                                  np.array([row['realized'] for row in test_rows])))
    write_json(ROOT / 'benchmark.json', report)


if __name__ == '__main__':
    main()
