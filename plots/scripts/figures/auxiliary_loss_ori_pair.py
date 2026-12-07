"""Independent DNN-ori-pair/upstream comparison for the E3 auxiliary-loss weight scan."""
from itertools import product
from pathlib import Path
import math
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipeline_common import REPO, SEEDS, WORKING_POINTS, read_json
from pipeline_common import MODEL_COLORS, UPSTREAM_FIT_COLOR
from figure_runtime import run_cli

import numpy as np

FIGURE_ID = 'ori_pair_absolute_rejection_sorted_by_upstream'
KIND = 'e3'

# ======================================================================
# 1. Data preparation: validate saved summaries; no plotting or evaluation.
# ======================================================================

def prepare_data(results_dir=None):
    """Build the paper's loss grid directly from canonical five-seed evaluation summaries."""
    from figures.overlay_1m_5m import _select_wp

    root = Path(results_dir) if results_dir is not None else REPO / 'local/results/parallel_refine_e3_v2'
    config_dir = REPO / 'configs/parallel_refine/experiments/loss_grid_scan'
    configs = sorted(config_dir.glob('*.json'))
    grid = set(product((.2, .5, 1., 1.5), repeat=2))
    fields = {
        'upstream_rejection': 'parallel_rejection',
        'upstream_sample_sd': 'parallel_rejection_sample_sd',
        'ori_pair_rejection': 'dnn_rejection',
        'ori_pair_sample_sd': 'dnn_rejection_sample_sd',
    }
    sources, weights, study_rows = [], set(), []
    for path in configs:
        config = read_json(path)
        losses = config['overrides']['parallel']['loss_weights']
        weight = (losses['origin'], losses['pair'])
        if weight not in grid or weight in weights:
            raise ValueError(f'Unexpected loss weights in {path}')
        weights.add(weight)
        experiment = config['experiment']['name']
        summary_path = (root / experiment / 'evaluation' / 'DNN-ori-pair'
                        / 'rejection_comparison_parallel_seed_mean.json')
        summary = read_json(summary_path)
        if 'mean over 5 Parallel seeds' not in summary['definition']['seed_aggregation']:
            raise ValueError(f'Expected a five-upstream-seed summary: {summary_path}')
        sources.extend((path, summary_path))
        study_rows.append((experiment, *weight, summary))
    if weights != grid:
        raise ValueError('Expected the complete 16-point auxiliary loss grid')

    panels = []
    for key, label in WORKING_POINTS:
        rows = []
        for experiment, origin, pair, summary in study_rows:
            cell = _select_wp(summary, key)
            values = {field: cell[saved_field] for field, saved_field in fields.items()}
            for field, value in values.items():
                if value is None or not math.isfinite(value) or value < 0 or (not field.endswith('_sd') and value == 0):
                    raise ValueError(f'{experiment}: invalid {field} at {key}')
            rows.append(dict(working_point=key, experiment=experiment, origin_weight=origin,
                             pair_weight=pair, **values))
        rows.sort(key=lambda row: (row['upstream_rejection'], row['origin_weight'], row['pair_weight']))
        for rank, row in enumerate(rows, start=1):
            row['rank'] = rank
        panels.append(dict(key=key, label=label, rows=rows,
                           upstream_max_reference=rows[-1]['upstream_rejection']))
    return dict(
        panels=panels, recipe='DNN-ori-pair',
        sort_definition='ascending upstream rejection independently at each working point; ties ordered by origin/pair weights',
        upstream_seeds=SEEDS, downstream_seed_count_per_upstream=5,
        uncertainty='Sample SD (ddof=1) across five upstream-seed group means; '
                    'each downstream group averages five downstream seeds.',
    ), sources


# ======================================================================
# 2. Drawing: consume only prepared data; match the existing DNN-graph-2layer figure.
# ======================================================================

def draw(data):
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                         'axes.unicode_minus': False, 'savefig.facecolor': 'white'})
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 7.2))
    fig.subplots_adjust(left=.065, right=.98, bottom=.25, top=.77, wspace=.26)
    for index, (panel, ax) in enumerate(zip(data['panels'], axes)):
        rows = panel['rows']; x = np.arange(len(rows))
        up = [r['upstream_rejection'] for r in rows]; down = [r['ori_pair_rejection'] for r in rows]
        ax.axhline(panel['upstream_max_reference'], color=UPSTREAM_FIT_COLOR, linestyle='-.', linewidth=1.3, label='Maximum upstream mean')
        ax.set_box_aspect(1)
        ax.errorbar(x, up, yerr=[r['upstream_sample_sd'] for r in rows], capsize=3, elinewidth=1, capthick=1,
                    color=MODEL_COLORS['Parallel'], marker='o', markersize=4.5, linewidth=1.8, label='Upstream Parallel')
        ax.errorbar(x, down, yerr=[r['ori_pair_sample_sd'] for r in rows], capsize=3, elinewidth=1, capthick=1,
                    color=MODEL_COLORS['DNN-ori-pair'], marker='s', markersize=4.5, linewidth=1.8, label='Downstream DNN-ori-pair')
        ax.set_title(f'({chr(97+index)}) {panel["label"]}', fontsize=11)
        ax.set_xticks(x, [f'{r["origin_weight"]:.1f}/{r["pair_weight"]:.1f}' for r in rows], rotation=50, ha='right', fontsize=8)
        ax.set_xlabel('Origin / pair weights (upstream R ascending)', fontsize=9); ax.set_ylabel('Rejection', fontsize=10)
        ax.grid(axis='y', color='#dce2e8', linewidth=.7); ax.spines[['top', 'right']].set_visible(False)
        bounds = [r[field]+sign*r[sd] for r in rows for sign in [-1, 1]
                  for field, sd in [('upstream_rejection', 'upstream_sample_sd'), ('ori_pair_rejection', 'ori_pair_sample_sd')]]
        low, high = min(bounds), max(bounds); pad = (high-low)*.15
        ax.set_ylim(low-pad, high+pad)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(.5, .9), ncol=3, frameon=False, fontsize=10)
    return fig, {'dpi': 300}


if __name__ == '__main__':
    run_cli(FIGURE_ID, KIND, prepare_data, draw)
