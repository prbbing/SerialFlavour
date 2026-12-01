"""Export the vertex-count figure with larger type and a shorter x-axis label."""

from pathlib import Path
import sys

import matplotlib

matplotlib.use('Agg')
from matplotlib import pyplot as plt

scripts = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(scripts), str(scripts / 'statistics_update')]
import discriminant_vs_vertices_with_pair_and_jet_fractions as original
from figure_runtime import checked_input
from paper_style import publication_style
from pipeline_common import FIGURE, read_json, sha


def draw(payload, figure_name):
    plt.rcdefaults()
    fig, options = original.draw(payload)
    publication_style(fig, figure_name)
    panels, fraction_axes = fig.axes[:6], fig.axes[6:]
    for ax, fraction_ax in zip(panels, fraction_axes, strict=True):
        ax.set_xlabel('Truth secondary vertices', fontsize=12)
        ax.title.set_fontsize(15)
        ax.yaxis.label.set_fontsize(12)
        ax.tick_params(labelsize=11)
        fraction_ax.yaxis.label.set_fontsize(12)
        fraction_ax.tick_params(axis='y', labelsize=11)
        for annotation in fraction_ax.texts:
            annotation.set_fontsize(8.5)

    legend, = fig.legends
    handles, _ = panels[0].get_legend_handles_labels()
    labels = [text.get_text() for text in legend.get_texts()]
    legend.remove()
    fig.legend(handles, labels, loc='outside upper center', ncols=len(labels) // 2,
               fontsize=12, frameon=False)
    return fig, options


def render(output_dir=FIGURE / 'refactor'):
    entry, source = checked_input(original.FIGURE_ID, original.KIND)
    if sha(source) != entry['sha256']:
        raise ValueError(f'Prepared data do not match the catalog: {source}')
    payload = read_json(source)['payload']
    fig, options = draw(payload, entry['output'])
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
        stem = output_dir / 'discriminant_vs_vertices_3m_75_25_with_jet_fractions'
        fig.savefig(stem.with_suffix('.png'), dpi=300, **options)
        with matplotlib.rc_context({'pdf.fonttype': 42}):
            fig.savefig(stem.with_suffix('.pdf'), **options)
    finally:
        plt.close(fig)


if __name__ == '__main__':
    render()
