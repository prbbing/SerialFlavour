"""Add DNN-ori-pair-104 to a separate copy of the E3 loss-weight figure."""
from math import isclose, isfinite

from _figure_cli import run_cli
import auxiliary_loss_ori_pair as original
from figures.overlay_1m_5m import _select_wp, refiner_evaluation
from pipeline_common import refiner_output_id
from pipeline_common import MODEL_COLORS, ORI_PAIR_104, ORI_PAIR_104_SUFFIX, REPO, read_json

FIGURE_ID = original.FIGURE_ID + '_with_ori_pair_104'


def prepare_data():
    data, sources = original.prepare_data()
    root = REPO / 'local/results/parallel_refine_e3_v2'
    summaries = {}
    for panel in data['panels']:
        key = panel['key']
        for row in panel['rows']:
            experiment = row['experiment']
            if experiment not in summaries:
                if (row['origin_weight'], row['pair_weight']) == (.5, 1.5):
                    evaluation = refiner_evaluation(3, 75, ORI_PAIR_104_SUFFIX)
                else:
                    evaluation = root / f'{experiment}_{ORI_PAIR_104_SUFFIX}' / 'evaluation'
                path = evaluation / refiner_output_id(ORI_PAIR_104) / 'rejection_comparison_parallel_seed_mean.json'
                summary = read_json(path)
                if 'mean over 5 Parallel seeds' not in summary['definition']['seed_aggregation']:
                    raise ValueError(f'Expected a five-upstream-seed summary: {path}')
                summaries[experiment] = summary
                sources.append(path)
            cell = _select_wp(summaries[experiment], key)
            if not (isclose(row['upstream_rejection'], cell['parallel_rejection'], rel_tol=1e-12)
                    and isclose(row['upstream_sample_sd'], cell['parallel_rejection_sample_sd'], rel_tol=1e-12)):
                raise ValueError(f'{experiment}: 104-feature upstream baseline differs at {key}')
            mean, sd = cell['dnn_rejection'], cell['dnn_rejection_sample_sd']
            if not (isfinite(mean) and mean > 0 and isfinite(sd) and sd >= 0):
                raise ValueError(f'{experiment}: invalid 104-feature rejection at {key}')
            row.update(f3_104_rejection=mean, f3_104_sample_sd=sd)
    return data, sources


def draw(data):
    fig, options = original.draw(data)
    for panel, ax in zip(data['panels'], fig.axes):
        rows = panel['rows']
        ax.errorbar(range(len(rows)), [r['f3_104_rejection'] for r in rows],
                    yerr=[r['f3_104_sample_sd'] for r in rows], capsize=3, elinewidth=1,
                    capthick=1, color=MODEL_COLORS[ORI_PAIR_104], marker='D',
                    markersize=4.5, linewidth=1.8, label=ORI_PAIR_104)
        fields = [('upstream_rejection', 'upstream_sample_sd'), ('f3_rejection', 'f3_sample_sd'),
                  ('f3_104_rejection', 'f3_104_sample_sd')]
        low = min(r[mean] - r[sd] for r in rows for mean, sd in fields)
        high = max(r[mean] + r[sd] for r in rows for mean, sd in fields)
        pad = .15 * (high - low)
        ax.set_ylim(low - pad, high + pad)
    fig.legends[0].remove()
    handles, labels = fig.axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(.5, .9),
               ncol=len(handles), frameon=False, fontsize=10)
    return fig, options


if __name__ == '__main__':
    run_cli(FIGURE_ID, original.KIND, prepare_data, draw)
