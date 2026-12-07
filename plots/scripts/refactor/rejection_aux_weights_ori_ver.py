"""Export the auxiliary-loss weight scan with larger type."""

from pathlib import Path
import sys

import matplotlib

matplotlib.use('Agg')
from matplotlib import pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from figure_runtime import checked_input
from figures import auxiliary_loss_ori_pair as original
from paper_style import publication_style
from pipeline_common import FIGURE, read_json, sha


def draw(payload, figure_name):
    plt.rcdefaults()
    fig, options = original.draw(payload)
    publication_style(fig, figure_name)
    for ax in fig.axes:
        ax.title.set_fontsize(15)
        ax.set_xlabel('Origin / Pair Weights', fontsize=12)
        ax.yaxis.label.set_fontsize(13)
        ax.tick_params(axis='x', labelsize=9.5)
        ax.tick_params(axis='y', labelsize=12)

    legend, = fig.legends
    handles, _ = fig.axes[0].get_legend_handles_labels()
    labels = [text.get_text() for text in legend.get_texts()]
    legend.remove()
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(.5, .99),
               ncols=len(labels), frameon=False, fontsize=14)
    return fig, options


def render(output_dir=FIGURE / 'refactor'):
    entry, source = checked_input(original.FIGURE_ID, original.KIND)
    if sha(source) != entry['sha256']:
        raise ValueError(f'Prepared data do not match the catalog: {source}')
    payload = read_json(source)['payload']
    fig, options = draw(payload, entry['output'])
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
        stem = output_dir / 'rejection_aux_weights_ori_ver'
        fig.savefig(stem.with_suffix('.png'), **options)
        with matplotlib.rc_context({'pdf.fonttype': 42}):
            fig.savefig(stem.with_suffix('.pdf'))
    finally:
        plt.close(fig)


if __name__ == '__main__':
    render()
