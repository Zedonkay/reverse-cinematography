"""Create the expanded paper's figures from portable result and demo data."""

import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from PIL import Image

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
DEMO = ROOT / 'demos'
BG = '#182735'
NAVY = '#183954'
TEAL = '#247d74'


def save(fig, name):
    fig.savefig(OUT / f'{name}.png', dpi=230, facecolor='white')
    plt.close(fig)


def eye_coverage():
    values = json.loads((ROOT / 'data/figure_inputs/eyenerf-stereo-coverage.json').read_text())
    fig, axes = plt.subplots(2, 1, figsize=(7.65, 4.7), sharex=True)
    markers = range(1, len(values) + 1)
    for i, (label, color) in enumerate([('Image-left eye', NAVY), ('Image-right eye', TEAL)]):
        axes[0].plot(markers, [row['native_samples'][i] for row in values], '.-', color=color,
                     linewidth=.8, label=label)
    for key, label, color in [('epipolar', 'Paper epipolar', NAVY), ('simple', 'Fixed-depth', TEAL)]:
        axes[1].plot(markers, [row['overlap'][key] for row in values], '.-', color=color,
                     linewidth=.8, label=label)
    axes[0].set_ylabel('Native samples')
    axes[1].set(ylabel='Shared raster support', xlabel='Staged capture index')
    axes[1].yaxis.set_major_formatter(PercentFormatter(1))
    for ax in axes:
        ax.grid(axis='y', color='#e1e7ea')
        ax.spines[['right', 'top']].set_visible(False)
        ax.legend(frameon=False, fontsize=8, loc='upper right')
    fig.subplots_adjust(top=.96, bottom=.12, left=.13, right=.98, hspace=.20)
    save(fig, 'eyenerf-coverage')


def preview(ax, filename, label):
    if filename:
        with Image.open(filename) as src:
            rgba = src.convert('RGBA')
            art = Image.alpha_composite(Image.new('RGBA', rgba.size, BG), rgba)
            ax.imshow(art, interpolation='nearest')
    else:
        ax.text(.5, .5, 'Unavailable', transform=ax.transAxes, ha='center', va='center',
                fontsize=8, color='#647584')
    ax.set_title(label, fontsize=8, color=BG, pad=2)
    ax.set_axis_off()


def hdr(shot, mode):
    folder = shot['hdr'].get(mode)
    return DEMO / folder / 'ev+0.png' if folder else None


def depth(shot, mode):
    result = shot['scene'].get(mode)
    return DEMO / result['folder'] / 'depth.png' if result else None


def display_name(shot):
    role = {'New selection': 'replacement', 'primary': 'primary', 'backup': 'backup'}
    return f"{shot['title']}  ·  {role.get(shot['role'], shot['role'].lower())}"


def film_catalog(ordered):
    for number in range(2):
        fig = plt.figure(figsize=(7.65, 7.75))
        grid = fig.add_gridspec(4, 3, left=.02, right=.98, bottom=.025, top=.99, hspace=.32, wspace=.12)
        for i, shot in enumerate(ordered[number * 12:(number + 1) * 12]):
            cell = grid[i // 3, i % 3].subgridspec(2, 2, height_ratios=(.25, 1.), hspace=.15, wspace=.10)
            heading = fig.add_subplot(cell[0, :])
            heading.set_axis_off()
            heading.text(.5, .50, display_name(shot), transform=heading.transAxes, ha='center',
                         va='center', fontsize=8.5, color=BG, fontweight='bold')
            preview(fig.add_subplot(cell[1, 0]), hdr(shot, 'frozen/combined'), 'HDR')
            preview(fig.add_subplot(cell[1, 1]), depth(shot, 'all'), 'Depth')
        save(fig, f'film-catalog-{number + 1}')


def representative(film):
    examples = [film[k] for k in ('in-the-mood-for-love--primary', 'apocalypse-now--primary')]
    inputs = (('portrait', 'Portrait only'), ('eyes', 'Eyes only'), ('combined', 'Portrait + eyes'))
    regimes = (('frozen', 'Frozen DINOv3'), ('scratch', 'Standalone DeiT'))
    fig, axes = plt.subplots(4, 3, figsize=(9.35, 7.35))
    for i, shot in enumerate(examples):
        for j, (regime, title) in enumerate(regimes):
            for k, (mode, label) in enumerate(inputs):
                ax = axes[2 * i + j, k]
                preview(ax, hdr(shot, f'{regime}/{mode}'), label if i == j == 0 else '')
                if k == 0:
                    ax.text(-.04, .5, title, transform=ax.transAxes, ha='right', va='center',
                            fontsize=9, color=BG)
        axes[2 * i, 1].text(.5, 1.36 if i == 0 else 1.11, shot['title'],
                            transform=axes[2 * i, 1].transAxes, ha='center', va='bottom',
                            fontsize=11, fontweight='semibold', color=BG)
    fig.subplots_adjust(left=.14, right=.99, top=.88, bottom=.025, hspace=.30, wspace=.12)
    save(fig, 'film-same-exposure-hdr')

    fig, axes = plt.subplots(2, 3, figsize=(7.65, 4.8))
    shot = examples[1]
    for ax, (mode, label) in zip(axes.flat, [
        ('left', 'One eye'), ('independent', 'Independent eyes'), ('simple', 'Fixed depth'),
        ('epipolar', 'Epipolar RGB'), ('all', 'All and noncentral cost'), ('sweep', 'Physical sweep'),
    ], strict=True):
        preview(ax, depth(shot, mode), label)
    fig.subplots_adjust(left=.055, right=.97, top=.91, bottom=.045, hspace=.26, wspace=.18)
    save(fig, 'film-scene-depth-modes')


def render():
    film = json.loads((DEMO / 'predictions.json').read_text())['stills']
    ordered = sorted(film.values(), key=lambda row: (row['title'].casefold(), row['role'] == 'Backup'))
    if len(ordered) != 24:
        raise ValueError('Expected 24 film stills for the two-page contact sheet.')
    eye_coverage()
    film_catalog(ordered)
    representative(film)


if __name__ == '__main__':
    render()
