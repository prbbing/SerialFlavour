"""Export the 1M and 5M disjoint allocation scan through 5/95."""

from math import isfinite
from pathlib import Path

import matplotlib
from matplotlib.lines import Line2D
import numpy as np

from wp_rejection_1m_5m_6wp import (
    FIGURE, checked_input, original, plt, publication_style, read_json, sha,
)
from figures import overlay_3m_width_scan_six_working_points as full_scan
from figures.overlay_1m_5m import E1V2, _select_wp
from pipeline_common import WIDTH_REFERENCE_STYLE


ALLOCATIONS = list(range(100, 0, -5))
RECIPES = {'F1': 'F1_embed', 'F3': 'F3_embed_aux'}
MODELS = ['Parallel', *RECIPES]


def prepare_data():
    entry, source = checked_input(original.FIGURE_ID + '_with_pair_99', original.KIND)
    if sha(source) != entry['sha256']:
        raise ValueError(f'Prepared data do not match the catalog: {source}')
    saved = read_json(source)['payload']
    rows = [row for row in saved['rows'] if row['source_model'] in MODELS]
    for size in saved['sizes']:
        for a in (percent for percent in ALLOCATIONS if percent < 50):
            run = E1V2 / f'experiment1_ex_v2_p122k_n{size}m_a{a:03d}_b{100-a:03d}'
            summaries = {}
            for model, recipe in RECIPES.items():
                path = run / 'evaluation' / recipe / 'rejection_comparison_parallel_seed_mean.json'
                summary = read_json(path)
                aggregation = summary['definition']['seed_aggregation']
                if '5 Parallel seeds' not in aggregation or '5 downstream seeds' not in aggregation:
                    raise ValueError(f'Unexpected seed aggregation in {path}')
                summaries[model] = summary
            for key, label in original.ALL_WORKING_POINTS:
                cells = {model: _select_wp(summary, key) for model, summary in summaries.items()}
                upstream = [(cell['parallel_rejection'], cell['parallel_rejection_sample_sd'])
                            for cell in cells.values()]
                np.testing.assert_allclose(upstream[1:], [upstream[0]], rtol=1e-12,
                                           err_msg=f'Upstream mismatch in {run.name}, {key}')
                values = {'Parallel': upstream[0]}
                values.update({model: (cell['dnn_rejection'], cell['dnn_rejection_sample_sd'])
                               for model, cell in cells.items()})
                for model, (mean, sample_sd) in values.items():
                    if not all(map(isfinite, (mean, sample_sd))) or mean < 1 or sample_sd < 0:
                        raise ValueError(f'Invalid rejection in {run.name}, {key}, {model}')
                    rows.append(dict(total_m=size, working_point=key, label=label,
                                     a_percent=a, b_percent=100-a, allocation=f'{a}/{100-a}',
                                     source_model=model, n_upstream_seeds=5,
                                     mean=mean, sample_sd=sample_sd))
    return dict(sizes=saved['sizes'], rows=rows, fits=[], models=MODELS,
                model_styles=original.MODEL_STYLE, allocations=ALLOCATIONS), entry['output']


def render(output_dir=FIGURE / 'refactor'):
    payload, figure_name = prepare_data()
    fig, options = full_scan.draw(payload, working_points=original.ALL_WORKING_POINTS)
    try:
        publication_style(fig, figure_name)
        fig.subplots_adjust(top=.88)
        colour, dash = WIDTH_REFERENCE_STYLE['122k']
        for ax, (key, _) in zip(fig.axes, original.ALL_WORKING_POINTS, strict=True):
            for row in payload['rows']:
                if (row['working_point'], row['source_model'], row['a_percent']) == (key, 'Parallel', 100):
                    ax.axhline(row['mean'], color=colour, linestyle=dash, linewidth=1.4,
                               dash_capstyle='round', alpha=.90, zorder=2)
            ax.set_xticks(range(0, 21, 2), [f'{a}/{100-a}' for a in range(100, -1, -10)],
                          rotation=45, ha='right')
            ax.set_xticks(range(1, 20, 2), minor=True)
            ax.set_xlim(-.5, 20.5)
            ax.title.set_fontsize(17)
            ax.xaxis.label.set_fontsize(14)
            ax.yaxis.label.set_fontsize(14)
            ax.tick_params(axis='x', labelsize=11)
            ax.tick_params(axis='x', which='minor', length=2)
            ax.tick_params(axis='y', labelsize=13.5)
            ax.grid(axis='y', linewidth=.5)

        model_legend, size_legend = fig.legends
        reference = Line2D([], [], color=colour, linestyle=dash, linewidth=1.4,
                           label='100/0 Transformer references')
        for legend, y, fontsize, extra in ((model_legend, .988, 16, []),
                                           (size_legend, .94, 13, [reference])):
            handles = [*legend.legend_handles, *extra]
            labels = [text.get_text() for text in legend.get_texts()]
            labels.extend(handle.get_label() for handle in extra)
            legend.remove()
            fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(.5, y),
                       ncols=len(labels), frameon=False, fontsize=fontsize, columnspacing=1.7)

        output_dir.mkdir(parents=True, exist_ok=True)
        stem = output_dir / Path(__file__).stem
        fig.savefig(stem.with_suffix('.png'), **options)
        with matplotlib.rc_context({'pdf.fonttype': 42}):
            fig.savefig(stem.with_suffix('.pdf'))
    finally:
        plt.close(fig)


if __name__ == '__main__':
    render()
