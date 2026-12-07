"""Regenerate the shareable figures from the archived figure inputs."""

from pathlib import Path
import gzip
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np

OUT = Path(__file__).resolve().parent
DATA = OUT.parent / 'data/figure_inputs'

BLUE, ORANGE, GREY, INK = '#215987', '#AB4A30', '#8A94A1', '#182735'
plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.titlesize': 11.5,
    'axes.titleweight': 'bold', 'axes.labelsize': 10, 'xtick.labelsize': 9,
    'ytick.labelsize': 9, 'legend.fontsize': 9, 'axes.edgecolor': GREY,
    'axes.labelcolor': INK, 'xtick.color': INK, 'ytick.color': INK, 'text.color': INK,
    'axes.spines.top': False, 'axes.spines.right': False, 'grid.color': '#DCE4EA',
})


def read(path):
    text = gzip.decompress(path.read_bytes()).decode() if path.suffix == '.gz' else path.read_text()
    return json.loads(text)


def save(fig, name):
    fig.savefig(OUT / f'{name}.png', dpi=250, facecolor='white')
    plt.close(fig)


def coefficients(ax, y, estimates, labels=None):
    for row, (value, low, high) in zip(y, estimates, strict=True):
        color = BLUE if value >= 0 else ORANGE
        ax.errorbar(value, row, xerr=[[value-low], [high-value]],
                    color=color, capsize=3, fmt='o', markersize=5, lw=1.6, zorder=3)
    ax.axvline(0, color=GREY, linewidth=1.1)
    if labels is not None:
        ax.set_yticks(y, labels)
    ax.grid(axis='x')
    ax.set_ylim(len(y) - .5, -.5)
    ax.xaxis.set_major_locator(MaxNLocator(5))


def camera():
    data = read(DATA / 'camera-and-people.json')
    cohorts = [
        ('Primary Cam06', 'primary'), ('Alternate cameras pooled', 'separate_camera'),
        ('Cam08', 'camera_Cam08'), ('Cam38', 'camera_Cam38'), ('Cam39', 'camera_Cam39'),
        ('New people · primary', 'new_people_primary'), ('New people · alternate', 'new_people_separate_camera'),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.50), sharey=True, sharex=True)
    for i, (ax, (task, title)) in enumerate(zip(axes, [
        ('direct', 'Measured lamp'), ('mixed', 'Added lamp under ambient'),
    ], strict=True)):
        rows = data[f'{task}/frozen']['combined']
        estimates = [(rows[k]['mean_person_median_gain_deg'], *rows[k]['person_bootstrap_95_deg']) for _, k in cohorts]
        coefficients(ax, range(len(cohorts)), estimates, [a for a, _ in cohorts] if i == 0 else None)
        ax.set(title=title, xlim=(-13, 8), xlabel='Paired gain (degrees)')
    fig.subplots_adjust(left=.28, right=.98, bottom=.17, top=.85, wspace=.15)
    save(fig, 'camera')


def people():
    by_cam = read(DATA / 'camera-and-people.json')['direct/frozen']['combined']
    main = by_cam['primary']['person_median_gain_deg']
    order = sorted(main, key=main.get, reverse=True)
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.52), sharey=True, sharex=True)
    for ax, title, name in zip(axes, ['Primary Cam06', 'Alternate cameras pooled'], ['primary', 'separate_camera'], strict=True):
        values = by_cam[name]['person_median_gain_deg']
        for i, person in enumerate(order):
            if person in values:
                value = values[person]
                color = BLUE if value >= 0 else ORANGE
                ax.hlines(i, 0, value, color=color, lw=1.3)
                ax.scatter(value, i, s=12, color=color)
        ax.set(title=title, xlabel='Paired median gain (degrees)', xlim=(-7, 20), ylim=(20.8, -.8))
        ax.axvline(0, color=GREY, linewidth=.9)
        ax.grid(axis='x')
    axes[0].set_yticks(range(0, 21, 2), order[::2])
    axes[0].set_ylabel('FaceOLAT identity')
    fig.subplots_adjust(left=.105, right=.99, bottom=.16, top=.86, wspace=.12)
    save(fig, 'people')


def matched():
    scores = read(DATA / 'matched-scores.json')['input_gains_over_portrait']
    metrics = [
        ('direction', 'brightest_direction_error_deg', 'Direction head gain (degrees)', (-13, 8)),
        ('hdr', 'log_map_mae', 'Log RGB map MAE gain', (-.07, .04)),
        ('hdr', 'log_probe_mae', 'Log probe MAE gain', (-.18, .065)),
    ]
    frozen = [
        ('combined', 'Independent fusion'), ('simple-combined', 'Fixed-depth fusion'),
        ('epipolar-combined', 'Epipolar fusion'), ('matched-combined', 'Matched fusion'),
        ('eyes', 'Independent eyes'), ('simple-eyes', 'Fixed-depth eyes'),
        ('epipolar-eyes', 'Epipolar eyes'), ('matched-eyes', 'Matched eyes'),
    ]
    fig, axes = plt.subplots(3, 2, figsize=(7.6, 7.5), sharey='row')
    for i, (task, metric, label, limits) in enumerate(metrics):
        for j, regime in enumerate(('frozen', 'scratch')):
            ax = axes[i, j]
            positions, v = zip(*[(position, scores[task][regime][key]['overall'][metric])
                                 for position, (key, _) in enumerate(frozen)
                                 if key in scores[task][regime]], strict=True)
            estimates = [(a['mean_gain'], *a['bootstrap_95']) for a in v]
            coefficients(ax, positions, estimates)
            ax.set(xlabel=label, xlim=limits, ylim=(7.6, -.6))
            if j == 0:
                ax.set_yticks(range(len(frozen)), [lab for _, lab in frozen])
            elif 'eyes' not in scores[task][regime]:
                ax.text(.04, .08, 'Eyes-only score unavailable', color=INK, fontsize=8.4, transform=ax.transAxes)
    for ax, title in zip(axes[0], ['Frozen DINOv3', 'Standalone DeiT'], strict=True):
        ax.set_title(title, pad=9)
    fig.subplots_adjust(left=.24, right=.987, top=.93, bottom=.078, hspace=.53, wspace=.14)
    save(fig, 'matched')


def training():
    data = read(DATA / 'training.json')
    fig, axes = plt.subplots(2, 2, figsize=(7.6, 5.45), sharey='row')
    for i, (task, label) in enumerate([
        ('direction', 'Validation angle (degrees)'), ('hdr', 'Weighted HDR validation loss'),
    ]):
        for j, regime in enumerate(('frozen', 'scratch')):
            ax = axes[i, j]
            for arm, name, color in [('portrait', 'Portrait only', GREY), ('eyes', 'Eyes only', ORANGE),
                                     ('combined', 'Portrait + eyes', BLUE)]:
                history = data.get(f'{task}/{regime}/{arm}')
                if not history:
                    continue
                values = [row['objective'] for row in history]
                epochs = [row['epoch'] for row in history]
                best = min(history, key=lambda row: row['objective'])
                ax.plot(epochs, values, lw=1.45, color=color, label=name)
                ax.scatter(best['epoch'], best['objective'], s=27, marker='o', color=color, zorder=4)
            ax.grid(axis='y')
            ax.set(xlabel='Epoch')
            if j == 0:
                ax.set_ylabel(label)
            if i == 0:
                ax.set_title('Frozen DINOv3' if j == 0 else 'Standalone DeiT')
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=len(labels), bbox_to_anchor=(.53, .005), frameon=False)
    fig.subplots_adjust(left=.13, right=.99, top=.91, bottom=.17, hspace=.41, wspace=.13)
    save(fig, 'training')


def external():
    s = read(DATA / 'becominglit.json')['summary']
    groups = [(regime, label) for regime, label in (
        ('training-full/frozen', 'Expanded frozen'), ('training-full/scratch', 'Expanded standalone'),
        ('training-v1/frozen', 'First cohort frozen'), ('training-v1/scratch', 'First cohort standalone'),
    ) if regime in s]
    fig, axes = plt.subplots(1, len(groups), figsize=(2.65 * len(groups), 2.8), sharey=True, squeeze=False)
    for ax, (regime, label) in zip(axes[0], groups, strict=True):
        group = s[regime]
        means = group['subject_weighted_mean_deg']
        inputs = [(mode, label) for mode, label in (('portrait', 'Portrait'), ('eyes', 'Eyes only'),
                                                     ('combined', 'Fusion')) if mode in means]
        bins = range(len(inputs))
        for p in group['per_person'].values():
            ax.plot(bins, [p[f'{mode}_deg'] for mode, _ in inputs],
                    color=BLUE if p['portrait_deg'] > p['combined_deg'] else ORANGE, alpha=.6,
                    marker='o', lw=1.1, markersize=3)
        ax.plot(bins, [means[mode] for mode, _ in inputs], marker='s',
                color=INK, linewidth=2.4, markersize=4)
        ax.set(title=label, xlim=(-.15, len(inputs) - .85))
        ax.set_xticks(bins, [label for _, label in inputs])
        ax.grid(axis='y')
    axes[0, 0].set_ylabel('Mean error (degrees)')
    fig.text(.5, .042, 'Blue favors fusion   •   Orange favors portrait   •   Dark line is the mean',
             ha='center', fontsize=9, color=INK)
    fig.subplots_adjust(left=.095, right=.985, top=.83, bottom=.21, wspace=.16)
    save(fig, 'external')


def weakfill():
    a = read(DATA / 'weak-fill.json')['per_fold_at_matched_false_alarms']
    modes = [('portrait', 'Portrait', '#506878'), ('portrait-raw', '+ raw eyes', '#A9B6C4'),
             ('portrait-rays', '+ traced rays', BLUE), ('rays', 'Rays only', ORANGE)]
    fig, ax = plt.subplots(figsize=(7.6, 2.75))
    for j, (key, label, color) in enumerate(modes):
        vals = [b[key]['joint sources'] for b in a.values()]
        ax.bar([i + .18*(j-1.5) for i in range(len(vals))], vals, .17, label=label, color=color, zorder=3)
    ax.set_xticks(range(len(a)), [f'Fold {key}' for key in a])
    ax.set(ylabel='Joint recovery', ylim=(0, .38))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(axis='y')
    ax.legend(loc='lower center', bbox_to_anchor=(.5, 1.03), frameon=False, ncol=4)
    fig.subplots_adjust(left=.11, right=.98, top=.78, bottom=.15)
    save(fig, 'weakfill')


def sampling():
    fig, axes = plt.subplots(2, 1, figsize=(7.6, 4.6))
    ax, bx = axes
    raw = read(DATA / 'sampling.json')
    polar = [raw['polar'][n] for n in ('1', '2', '4', '8', '16')]
    counts = [r['within_tolerance'] for r in polar]
    sensitivity = [round(raw['eyenerf'][n]['one_pixel_ray_change_median_deg'], 2)
                   for n in ('1', '2', '4', '8')]
    ax.bar(range(5), counts, color=BLUE, width=.6, zorder=3)
    ax.set(title='POLAR glint detection', xlabel='Downsampled crop width (pixels)', ylabel='Glints recovered', ylim=(0, 15))
    ax.set_xticks(range(5), [r['width_per_eye_crop_px'] for r in polar])
    ax.set_yticks([0, 4, 8, 12, 14])
    for i, v in enumerate(counts):
        ax.text(i, v + .22, str(v), ha='center', va='bottom', fontsize=8.8)
    bx.plot(range(4), sensitivity, color=ORANGE, lw=2, marker='o')
    bx.set(title='EyeNeRF ray sensitivity', xlabel='Linear sampling scale', ylabel='Ray shift (degrees)', ylim=(0, 5.35))
    bx.set_xticks(range(4), ['Native', 'Half', 'Quarter', 'Eighth'])
    for item in axes:
        item.grid(axis='y')
    fig.subplots_adjust(left=.12, right=.969, bottom=.115, top=.92, hspace=.65)
    save(fig, 'sampling')


def stereo():
    a = read(DATA / 'stereo.json')['by_person']
    fig, ax = plt.subplots(figsize=(7.6, 2.8))
    markers = [
        ('independent_rgb_coordinates_deg', 'Direction rank', '#506878', 'o'),
        ('paper_curve_gate_then_direction', 'Epipolar shortlist + direction rank', BLUE, 's'),
    ]
    first, second = [[v['summary'][key]['rank_at_most_3'] for v in a.values()]
                     for key, label, color, marker in markers]
    ax.vlines(range(len(a)), first, second, color=GREY, linewidth=1.5)
    for y, (_, label, color, marker) in zip((first, second), markers, strict=True):
        ax.scatter(range(len(a)), y, color=color, label=label, marker=marker, s=25, zorder=3)
    ax.set_xticks(range(len(a)), list(a))
    ax.set(xlabel='POLAR identity', ylabel='Top-three matching rate', ylim=(.43, 1.03))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(axis='y')
    ax.legend(loc='lower center', bbox_to_anchor=(.5, 1.035), frameon=False, ncol=2)
    fig.subplots_adjust(left=.12, right=.98, top=.82, bottom=.20)
    save(fig, 'stereo')


def depth_pair():
    data = read(DATA / 'depth-ambiguity-test-pair.json.gz')
    samples = np.asarray(data['rgb'], dtype=np.uint8)
    np.testing.assert_array_equal(samples[0, :4], samples[1, :4])
    fig, axes = plt.subplots(2, 2, figsize=(5.6, 5.5))
    for row, label in enumerate(('Near case', 'Far case')):
        for col, (first, title) in enumerate(((0, 'Image-left RGB'), (4, 'Image-right RGB'))):
            ax = axes[row, col]
            ax.imshow(samples[row, first:first + 3].transpose(1, 2, 0))
            if row == 0:
                ax.set_title(title)
            if col == 0:
                ax.set_ylabel(label)
            ax.set_xticks([])
            ax.set_yticks([])
    fig.subplots_adjust(left=.12, right=.98, bottom=.02, top=.93, wspace=.10, hspace=.10)
    save(fig, 'depth-ambiguity')


def model_hdr():
    samples = read(DATA / 'held-out-model-radiance.json.gz')
    inputs = (('portrait', 'Portrait only'), ('eyes', 'Eyes only'), ('combined', 'Portrait + eyes'))
    regimes = (('frozen', 'Frozen DINOv3'), ('scratch', 'Standalone DeiT'))
    fig, axes = plt.subplots(2, 3, figsize=(9.8, 4.3))
    for i, (regime, title) in enumerate(regimes):
        for j, (mode, label) in enumerate(inputs):
            ax = axes[i, j]
            sample = samples[f'{regime}/{mode}']
            raw = np.asarray(sample['estimate']) * .18
            alpha = np.asarray(sample['fov'])[..., None]
            tone = np.clip((raw / (1 + raw)) ** (1 / 2.2), 0., 1.)
            ax.imshow(tone * alpha + (1 - alpha) * .94, interpolation='nearest')
            if i == 0:
                ax.set(title=label)
            if j == 0:
                ax.text(-.07, .5, title, transform=ax.transAxes, ha='right', va='center',
                        rotation=90, fontsize=10)
            ax.set_axis_off()
    fig.subplots_adjust(left=.08, right=.987, top=.91, bottom=.04, wspace=.12, hspace=.13)
    save(fig, 'held-out-model-hdr')


if __name__ == '__main__':
    for figure in (camera, people, matched, training, external, weakfill, sampling, stereo, depth_pair, model_hdr):
        figure()
