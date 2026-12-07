"""Summarize direction error and 15-degree accuracy across matched inputs."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from reverse_cinematography.io import read_json, write_json


SETTINGS = {
    'held-out-people': 'New people',
    'held-out-people-and-lamps': 'New people and lamps',
    'held-out-people-and-expression': 'New people and expression',
    'synthetic-source-holdout': 'New source photographs',
}
MODEL_NAMES = {'frozen-dinov3': 'Frozen DINOv3', 'scratch': 'From scratch',
               'frozen-dinov3-small': 'Frozen\nViT-S/16', 'scratch-small': 'Scratch\nViT-S/16',
               'frozen-dinov3-large': 'Frozen\nViT-L/16', 'scratch-large': 'Scratch\nViT-L/16'}
INPUT_NAMES = {'cornea': 'Corneal rays', 'full': 'Full portrait', 'combined': 'Both combined'}
COLORS = {'cornea': '#21877a', 'full': '#5277ad', 'combined': '#bd5f35'}
METRICS = {'mae': 'Mean angular error (°)', 'within_15': 'Within 15° (%)'}


def summarize(payload):
    labels = payload['labels']
    people = np.array([row.get('person', row.get('source')) for row in labels])
    members = [people == key for key in np.unique(people)]
    bootstrap = np.random.default_rng(112).integers(len(members), size=(20_000, len(members)))
    summary = {'frames': len(labels), 'groups': len(members), 'models': {}}
    for name, conditions in payload['scores'].items():
        output = summary['models'][name] = {'inputs': {}}
        per_group = {}
        for condition, values in conditions.items():
            values = np.asarray(values, dtype=float)
            if values.ndim != 2 or values.shape[1] != len(labels) or not np.isfinite(values).all():
                raise ValueError('Invalid held-out error array')
            angles = np.stack([values[:, group].mean(axis=1) for group in members])
            successes = np.stack([(values[:, group] <= 15).mean(axis=1) for group in members])
            output['inputs'][condition] = {'mae': float(angles.mean()),
                                           'within_15': float(100 * successes.mean()),
                                           'seed_mae': angles.mean(axis=0).tolist()}
            per_group[condition] = angles.mean(axis=1)
        if {'combined', 'full'} <= per_group.keys():
            deltas = per_group['combined'] - per_group['full']
            output['combined_minus_full'] = {'mean': float(deltas.mean()),
                                             'improved': int((deltas < 0).sum()),
                                             'interval': np.quantile(deltas[bootstrap].mean(axis=1), [.025, .975]).tolist()}
    return summary


def plot(title, summary, output):
    plt.rcParams.update({'font.size': 13, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(len(METRICS), len(summary), figsize=(6 * len(summary), 7.4), sharey='row', squeeze=False)
    fig.subplots_adjust(left=.10, right=.985, top=.79, bottom=.115, wspace=.10, hspace=.16)
    shown = tuple(name for name in INPUT_NAMES if any(name in model['inputs'] for report in summary.values()
                                                    for model in report['models'].values()))
    max_error = max(values['mae'] for report in summary.values()
                    for model in report['models'].values() for values in model['inputs'].values())
    for col, (setting, report) in enumerate(summary.items()):
        axes[0, col].set_title(SETTINGS[setting], fontsize=17, weight='semibold', pad=13)
        names = tuple(report['models'])
        xs = np.arange(len(names))
        for row, (key, label) in enumerate(METRICS.items()):
            ax = axes[row, col]
            for index, condition in enumerate(shown):
                values = [report['models'][name]['inputs'].get(condition, {}).get(key, np.nan) for name in names]
                bars = ax.bar(xs + (index - (len(shown) - 1) / 2) * .23, values, width=.21,
                              color=COLORS[condition], label=INPUT_NAMES[condition])
                ax.bar_label(bars, labels=[f'{value:.1f}' if np.isfinite(value) else '' for value in values],
                             padding=3, fontsize=11)
            ax.set_xticks(xs, [MODEL_NAMES[name] for name in names] if row else [])
            ax.set_ylim(0, max_error * 1.15 if key == 'mae' else 112)
            if col == 0:
                ax.set_ylabel(label, fontsize=14)
            ax.grid(axis='y', alpha=.22)
            ax.set_axisbelow(True)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(.5, .937), ncols=len(shown), frameon=False, fontsize=14)
    fig.suptitle(title, y=.982, fontsize=23, weight='semibold')
    fig.savefig(output, dpi=152, facecolor='white')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('title')
    parser.add_argument('--larger', type=Path)
    parser.add_argument('--larger-scratch', type=Path)
    args = parser.parse_args()
    summary = {}
    for setting in SETTINGS:
        path = args.runs / setting / 'test.json'
        if path.is_file():
            payload = read_json(path)
            if args.larger is not None:
                payload['scores'] = {f'{name}-small': scores for name, scores in payload['scores'].items()}
                for run in (args.larger, args.larger_scratch):
                    if run is None:
                        continue
                    extra = run / setting / 'test.json'
                    if extra.is_file():
                        scores = read_json(extra)
                        if scores['labels'] != payload['labels']:
                            raise ValueError(f'Test portraits differ in {extra}')
                        payload['scores'].update({f'{name}-large': values for name, values in scores['scores'].items()})
            summary[setting] = summarize(payload)
    if not summary:
        parser.error('no completed settings')
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / 'summary.json', summary)
    plot(args.title, summary, args.output / 'comparison.png')


if __name__ == '__main__':
    main()
