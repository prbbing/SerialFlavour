"""Export the 1M/5M six-working-point comparison without DNN-pair."""

from pathlib import Path
import sys

import matplotlib

matplotlib.use('Agg')
from matplotlib import pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from figure_runtime import checked_input
from figures import overlay_1m_5m_six_working_points as original
from paper_style import publication_style
from pipeline_common import FIGURE, PAIR_99, read_json, sha


def draw(payload, figure_name):
    plt.rcdefaults()
    full, _ = original.draw(payload)
    limits = [ax.get_ylim() for ax in full.axes]
    plt.close(full)

    models = [model for model in payload['models'] if model != PAIR_99]
    rows = [row for row in payload['rows'] if row['source_model'] != PAIR_99]
    fig, options = original.draw({**payload, 'models': models, 'rows': rows})
    publication_style(fig, figure_name)
    fig.subplots_adjust(top=.88)
    for ax, ylim in zip(fig.axes, limits, strict=True):
        ax.set_ylim(ylim)
        ax.title.set_fontsize(17)
        ax.xaxis.label.set_fontsize(14)
        ax.yaxis.label.set_fontsize(14)
        ax.tick_params(axis='x', labelsize=11)
        ax.tick_params(axis='y', labelsize=13.5)

    model_legend, size_legend = fig.legends
    for legend, y, fontsize in ((model_legend, .988, 16), (size_legend, .94, 13)):
        handles = legend.legend_handles
        labels = [text.get_text() for text in legend.get_texts()]
        legend.remove()
        fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(.5, y),
                   ncols=len(labels), frameon=False, fontsize=fontsize, columnspacing=1.7)
    return fig, options


def render(output_dir=FIGURE / 'refactor'):
    entry, source = checked_input(original.FIGURE_ID + '_with_pair_99', original.KIND)
    if sha(source) != entry['sha256']:
        raise ValueError(f'Prepared data do not match the catalog: {source}')
    payload = read_json(source)['payload']
    fig, options = draw(payload, entry['output'])
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
        stem = output_dir / Path(__file__).stem
        fig.savefig(stem.with_suffix('.png'), **options)
        with matplotlib.rc_context({'pdf.fonttype': 42}):
            fig.savefig(stem.with_suffix('.pdf'))
    finally:
        plt.close(fig)


if __name__ == '__main__':
    render()
