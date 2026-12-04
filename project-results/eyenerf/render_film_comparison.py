"""Assemble the report's EyeNeRF film comparison from archived output PNGs."""

import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from PIL import Image


HERE = Path(__file__).resolve().parent
FILM = HERE / 'film'
EXAMPLES = {
    'the-passion-of-joan-of-arc--primary': 'The Passion of\nJoan of Arc',
    'apocalypse-now--primary': 'Apocalypse Now',
    'in-the-mood-for-love--primary': 'In the Mood for Love',
}


def main():
    stills = json.loads((FILM / 'index.json').read_text())['stills']
    fig, axes = plt.subplots(2, len(EXAMPLES), figsize=(10, 5.7))
    fig.subplots_adjust(left=.095, right=.99, bottom=.08, top=.86, wspace=.055, hspace=.045)
    for column, (key, title) in enumerate(EXAMPLES.items()):
        view = stills[key]['views'][1]
        fraction = view['depth_visible_fraction']
        axes[0, column].set_title(title, fontsize=14, pad=8, y=1.01)
        for row, kind in enumerate(('rgb', 'depth')):
            axis = axes[row, column]
            with Image.open(FILM / view[kind]) as source:
                axis.imshow(source, interpolation='nearest')
            axis.set_facecolor('#EDEAE4')
            axis.set_xticks([])
            axis.set_yticks([])
            for spine in axis.spines.values():
                spine.set_color('#B7B3A9')
                spine.set_linewidth(.65)
        axes[1, column].set_xlabel(f'{fraction:.1%} displayed depth', fontsize=12, labelpad=8)
        if not fraction:
            axes[1, column].text(.5, .52, 'No displayed depth', transform=axes[1, column].transAxes,
                                 ha='center', va='center', fontsize=12, color='#464C55')
    axes[0, 0].set_ylabel('Scene RGB', fontsize=14, labelpad=10)
    axes[1, 0].set_ylabel('Estimated depth', fontsize=14, labelpad=10)
    fig.savefig(HERE / 'film-comparison.png', dpi=220)
    plt.close(fig)


if __name__ == '__main__':
    main()
