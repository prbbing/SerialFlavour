"""Export the light-jet working points with DNN-ori-pair and DNN-graph."""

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

SOURCE_FIGURE_ID = original.FIGURE_ID + '_with_pair_99_and_graph_107'
WORKING_POINTS = original.WORKING_POINTS[:3]
GRAPH = 'DNN-graph'
MODELS = ('Parallel', 'DNN-ori-pair', GRAPH)


def draw(payload, figure_name):
    keys = {key for key, _ in WORKING_POINTS}
    rows = [r for r in payload['rows'] if r['working_point'] in keys and r['source_model'] in MODELS]
    graph_rows = [r for r in rows if r['source_model'] == GRAPH]
    expected = {(wp, a) for wp in keys for a in range(50, 100, 5)}
    if len(graph_rows) != len(expected) or {(r['working_point'], r['a_percent']) for r in graph_rows} != expected:
        raise ValueError('Expected DNN-graph results for all ten allocations at all three working points')

    references = [r for r in payload['reference_lines'] if r['working_point'] in keys]
    plot_data = {**payload, 'rows': rows, 'reference_lines': references, 'models': MODELS}

    plt.rcdefaults()
    fig, options = original.draw(plot_data, working_points=WORKING_POINTS)
    publication_style(fig, figure_name)
    fig.set_size_inches(18, 7.2)
    fig.subplots_adjust(top=.82, bottom=.19)
    for ax in fig.axes:
        ax.title.set_fontsize(17)
        ax.xaxis.label.set_fontsize(14)
        ax.yaxis.label.set_fontsize(14)
        ax.tick_params(axis='x', labelsize=11)
        ax.tick_params(axis='y', labelsize=13.5)
        ax.grid(axis='y', linewidth=.5)

    main_legend, reference_legend = fig.legends
    for legend, y, fontsize in ((main_legend, .988, 16), (reference_legend, .92, 13)):
        handles = legend.legend_handles
        labels = [text.get_text() for text in legend.get_texts()]
        legend.remove()
        fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(.5, y),
                   ncols=len(labels), frameon=False, fontsize=fontsize, columnspacing=1.7)
    return fig, options


def render(output_dir=FIGURE / 'refactor'):
    entry, source = checked_input(SOURCE_FIGURE_ID, original.KIND)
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
