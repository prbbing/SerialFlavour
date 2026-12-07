"""Export the refactored 3M allocation figure as PNG and vector PDF."""

from pathlib import Path
import sys

import matplotlib

matplotlib.use('Agg')
from matplotlib import pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from figure_runtime import checked_input
from figures import overlay_3m_width_scan_six_working_points as original
from paper_style import publication_style
from pipeline_common import FIGURE, read_json, sha


def draw(payload, figure_name):
    plt.rcdefaults()
    full, _ = original.draw(payload)
    # The removed reference lines contributed to the original axis limits.
    limits = [ax.get_ylim() for ax in full.axes]
    plt.close(full)

    references = [row for row in payload['reference_lines'] if row['parameter_label'] == '122k']
    fig, options = original.draw({**payload, 'reference_lines': references})
    publication_style(fig, figure_name)
    for ax, ylim in zip(fig.axes, limits, strict=True):
        ax.set_ylim(ylim)
        ax.title.set_fontsize(17)
        ax.xaxis.label.set_fontsize(14)
        ax.yaxis.label.set_fontsize(14)
        ax.tick_params(axis='x', labelsize=11)
        ax.tick_params(axis='y', labelsize=13.5)
        ax.grid(axis='y', linewidth=0.5)

    main_legend, reference_legend = fig.legends
    handles = main_legend.legend_handles
    labels = [text.get_text() for text in main_legend.get_texts()]
    main_legend.remove()
    reference_legend.remove()
    fig.legend(handles=handles, labels=labels, loc='upper center',
               bbox_to_anchor=(.5, .988), ncols=len(labels), frameon=False,
               fontsize=16, columnspacing=1.7)
    return fig, options


def render(output_dir=FIGURE / 'refactor'):
    entry, source = checked_input(original.FIGURE_ID + '_with_pair_99', original.KIND)
    if sha(source) != entry['sha256']:
        raise ValueError(f'Prepared data do not match the catalog: {source}')
    payload = read_json(source)['payload']
    fig, options = draw(payload, entry['output'])
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
        stem = output_dir / 'wp_rejection_3m_width_scan_6wp'
        fig.savefig(stem.with_suffix('.png'), **options)
        with matplotlib.rc_context({'pdf.fonttype': 42}):
            fig.savefig(stem.with_suffix('.pdf'))
    finally:
        plt.close(fig)


if __name__ == '__main__':
    render()
