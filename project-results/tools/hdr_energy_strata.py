"""Compare matched HDR input effects across quartiles of represented rig energy."""

from collections import defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


DIRECTORY = Path(__file__).resolve().parents[1] / 'data' / 'faceolat' / 'training-hdr'
METRICS = ('brightest_direction_error_deg', 'log_map_mae', 'log_probe_mae')


def summarize(document):
    rows = document['rows']
    fraction = np.asarray([row['represented_energy'] for row in rows])
    people = np.asarray([row['person'] for row in rows])
    identities = sorted(set(people))
    cutpoints = np.quantile(fraction, [.25, .50, .75])
    quartiles = np.searchsorted(cutpoints, fraction, side='right')
    boot = np.random.default_rng(6034).integers(len(identities), size=(5000, len(identities)))
    effects = defaultdict(dict)

    def interval(values):
        lower, upper = np.quantile(values[boot].mean(axis=1), [.025, .975], axis=0)
        return {name: {'gain': float(gain), 'bootstrap_95': [float(lo), float(hi)]}
                for name, gain, lo, hi in zip(METRICS, values.mean(0), lower, upper, strict=True)}

    for regime in ('frozen', 'scratch'):
        arms = document['scores_by_arm']
        portrait, fusion = arms[f'{regime}/portrait'], arms[f'{regime}/combined']
        gains = np.column_stack([np.asarray(portrait[metric]) - fusion[metric] for metric in METRICS])
        by_person = []
        for group in range(4):
            mask = quartiles == group
            grouped = [gains[mask & (people == person)] for person in identities]
            if any(not len(person_gains) for person_gains in grouped):
                raise ValueError('Each quartile must include every held-out person')
            values = np.stack([person_gains.mean(0) for person_gains in grouped])
            by_person.append(values)
            effects[regime][f'quartile_{group + 1}'] = {
                'examples': int(mask.sum()), 'median_represented_fraction': float(np.median(fraction[mask])),
                'paired_gains': interval(values),
            }
        effects[regime]['highest_minus_lowest_quartile'] = interval(by_person[-1] - by_person[0])

    return {'cutpoints': cutpoints.tolist(), 'people': len(identities), 'examples': len(rows),
            'statistic': 'mean of per-person paired means; positive favors fusion; 5000 person bootstrap draws',
            'results': effects}


if __name__ == '__main__':
    source = DIRECTORY / 'hdr' / 'scores.json.gz'
    with gzip.open(source, 'rt') as stream:
        result = summarize(json.load(stream))
    result['reference_sha256'] = sha256(source.read_bytes()).hexdigest()
    (DIRECTORY / 'hdr-represented-energy-quartiles.json').write_text(
        json.dumps(result, indent=2, allow_nan=False) + '\n')
