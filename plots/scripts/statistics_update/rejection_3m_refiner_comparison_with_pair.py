"""Add DNN-pair and its paired rejection ratios to the paper's 75/25 figure."""
from _figure_cli import pair_first_legend, run_cli

import numpy as np

from figure_runtime import checked_input
from figures import rejection_3m_refiner_comparison as original
from figures.overlay_1m_5m import refiner_evaluation
from pipeline_common import refiner_output_id
from pipeline_common import MODEL_COLORS, PAIR_99, PAIR_99_SUFFIX, SEEDS, SPECS, read_json

FIGURE_ID = original.FIGURE_ID + '_with_pair_99'


def curve_rows(summary, signal, background, x):
    rows = sorted((row for row in summary['curves']
                   if row['signal'] == signal and row['background'] == background),
                  key=lambda row: row['target_signal_efficiency'])
    np.testing.assert_allclose([row['target_signal_efficiency'] for row in rows],
                               x, rtol=0, atol=1e-12)
    return rows


def prepare_data():
    _, source = checked_input(original.FIGURE_ID, original.KIND)
    data = read_json(source)['payload']
    if data['version'] != 'own_upstream' or data['upstream_seeds'] != SEEDS:
        raise ValueError('Expected the original 75/25 baseline and upstream seeds 1–5')
    folder = refiner_evaluation(3, 75, PAIR_99_SUFFIX)
    paths = [folder / f'parallel_seed{seed}' / refiner_output_id(PAIR_99) / 'rejection_comparison_dnn_seed_mean.json'
             for seed in SEEDS]
    groups = [read_json(path) for path in paths]
    for path, group in zip(paths, groups, strict=True):
        if 'mean over 5 downstream seeds' not in group['definition']['seed_aggregation']:
            raise ValueError(f'Expected a five-downstream-seed summary: {path}')
    aggregate_path = folder / refiner_output_id(PAIR_99) / 'rejection_comparison_parallel_seed_mean.json'
    aggregate = read_json(aggregate_path)
    if 'mean over 5 Parallel seeds' not in aggregate['definition']['seed_aggregation']:
        raise ValueError(f'Expected a five-upstream-seed summary: {aggregate_path}')

    for panel, (_, _, signal, background, _, _) in zip(data['panels'], SPECS, strict=True):
        baseline, = (curve for curve in panel['curves'] if curve['model'] == 'Transformer')
        x = baseline['x']
        denominator = np.array([baseline['per_upstream_seed_baseline'][str(seed)] for seed in SEEDS])
        seed_rows = [curve_rows(group, signal, background, x) for group in groups]
        rejection = np.array([[row['dnn_rejection'] for row in rows] for rows in seed_rows])
        native = np.array([[row['parallel_rejection'] for row in rows] for rows in seed_rows])
        combined = curve_rows(aggregate, signal, background, x)
        for field, values in [('dnn_rejection', rejection), ('parallel_rejection', native)]:
            np.testing.assert_allclose(values.mean(axis=0), [row[field] for row in combined], rtol=1e-12)
            np.testing.assert_allclose(values.std(axis=0, ddof=1),
                                       [row[field + '_sample_sd'] for row in combined],
                                       rtol=1e-12, atol=1e-12)
        if not (np.isfinite(rejection).all() and np.isfinite(denominator).all()
                and np.min(rejection) >= 1 and np.min(denominator) >= 1):
            raise ValueError(f'Invalid rejection for {signal}/{background}')
        ratio = rejection / denominator
        panel['pair_99'] = dict(
            x=x, mean=rejection.mean(axis=0).tolist(), sd=rejection.std(axis=0, ddof=1).tolist(),
            ratio=ratio.mean(axis=0).tolist(), ratio_sd=ratio.std(axis=0, ddof=1).tolist(),
            per_upstream_seed_rejection=dict(zip(map(str, SEEDS), rejection.tolist())),
            per_upstream_seed_baseline=baseline['per_upstream_seed_baseline'],
        )
        panel['curves'] = [curve for curve in panel['curves'] if curve['model'] != 'DNN-pair-no-statistics']
    data['models'] = [PAIR_99 if model == 'DNN-pair-no-statistics' else model for model in data['models']]
    data['pair_99_ratio_definition'] = (
        'Mean and sample SD of ratios to the original 75/25 Transformer, paired by upstream seed.')
    return data, [source, *paths, aggregate_path]


def draw(data):
    fig, options = original.draw(data)
    color = MODEL_COLORS[PAIR_99]
    for panel, top, bottom in zip(data['panels'], fig.axes[::2], fig.axes[1::2], strict=True):
        curve = panel['pair_99']
        x, mean, sd, ratio, ratio_sd = [np.asarray(curve[key]) for key in ('x', 'mean', 'sd', 'ratio', 'ratio_sd')]
        top.plot(x, mean, color=color, ls='--', lw=1.8, label=PAIR_99)
        top.fill_between(x, np.maximum(1, mean - sd), mean + sd, color=color, alpha=.10)
        bottom.plot(x, ratio, color=color, ls='--', lw=1.7)
        bottom.fill_between(x, ratio - ratio_sd, ratio + ratio_sd, color=color, alpha=.10)
        bottom.set_ylim(0.8, 1.2)
    fig.legends[0].remove()
    handles, labels = pair_first_legend(fig.axes[0], PAIR_99, 'DNN-ori-pair')
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(.5, .895),
               ncol=len(labels), frameon=False)
    return fig, options


if __name__ == '__main__':
    run_cli(FIGURE_ID, original.KIND, prepare_data, draw)
