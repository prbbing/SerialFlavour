"""Export the 3M training-data reuse figure with the 122k reference only."""

from pathlib import Path
import sys

import matplotlib

matplotlib.use('Agg')
from matplotlib import pyplot as plt

scripts = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(scripts), str(scripts / 'statistics_update')]
from figure_runtime import checked_input
import overlay_3m_width_scan_training_reuse_light_ori_pair_10pct as original
from paper_style import publication_style
from pipeline_common import FIGURE, read_json, sha


def draw(payload, figure_name, *, working_points=original.WORKING_POINTS, recipes=(original.MODEL,)):
    plt.rcdefaults()
    full, _ = original.draw(payload, working_points=working_points, recipes=recipes)
    # Keep the paper figure's scale after filtering the width references.
    limits = [ax.get_ylim() for ax in full.axes]
    plt.close(full)

    references = [row for row in payload['reference_lines'] if row['parameter_label'] == '122k']
    fig, options = original.draw({**payload, 'reference_lines': references},
                                 working_points=working_points, recipes=recipes)
    publication_style(fig, figure_name)
    for ax, ylim in zip(fig.axes, limits, strict=True):
        ax.set_ylim(ylim)
        ax.title.set_fontsize(16)
        ax.xaxis.label.set_fontsize(14)
        ax.yaxis.label.set_fontsize(14)
        ax.tick_params(axis='x', labelsize=11)
        ax.tick_params(axis='y', labelsize=13)

    model_legend, protocol_legend, width_legend = fig.legends
    width_legend.remove()
    for legend, y, fontsize in ((model_legend, .99, 15), (protocol_legend, .925, 14)):
        handles = legend.legend_handles
        labels = [text.get_text() for text in legend.get_texts()]
        legend.remove()
        fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(.5, y),
                   ncols=len(labels), frameon=False, fontsize=fontsize,
                   columnspacing=1.8, handlelength=2.6)
    return fig, options


def render(output_dir=FIGURE / 'refactor'):
    entry, source = checked_input(original.FIGURE_ID, original.KIND)
    if sha(source) != entry['sha256']:
        raise ValueError(f'Prepared data do not match the catalog: {source}')
    payload = read_json(source)['payload']
    fig, options = draw(payload, entry['output'])
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
        stem = output_dir / 'wp_rejection_3m_width_scan_3wp_light_training_reuse_100_0_10pct'
        fig.savefig(stem.with_suffix('.png'), **options)
        with matplotlib.rc_context({'pdf.fonttype': 42}):
            fig.savefig(stem.with_suffix('.pdf'))
    finally:
        plt.close(fig)


if __name__ == '__main__':
    render()
