"""Overlay the fixed 100/0 training-data reuse scan at three light-jet working points."""
from functools import partial
from math import isfinite

import overlay_3m_width_scan_training_reuse_light as reference
from figures.overlay_1m_5m import _select_wp
from overlay_3m_width_scan_training_reuse import AGGREGATE
from pipeline_common import refiner_output_id
from pipeline_common import REPO, SEEDS, WORKING_POINTS, read_json
from training_reuse_variants import draw, prepare_disjoint_data

FIGURE_ID = 'wp_rejection_3m_width_scan_3wp_light_training_reuse_100_0'
RESULTS = REPO / 'local/results/parallel_refine_e1_ex_v2'
SCAN = 'experiment1_ex_v2_p122k_n3m_a100_b000_reuse_scan_v2'


def prepare_data():
    data, sources = prepare_disjoint_data(reference.SELECTED_RECIPES, WORKING_POINTS)
    baseline = {}
    for percent in range(5, 51, 5):
        for model, recipe in reference.SELECTED_RECIPES.items():
            path = RESULTS / f'{SCAN}_r{percent:03d}' / 'evaluation' / refiner_output_id(recipe) / AGGREGATE
            summary = read_json(path)
            if 'mean over 5 Parallel seeds' not in summary['definition']['seed_aggregation']:
                raise ValueError(f'Expected a five-upstream-seed summary: {path}')
            sources.append(path)
            for wp, label in WORKING_POINTS:
                cell = _select_wp(summary, wp)
                mean, sample_sd = cell['dnn_rejection'], cell['dnn_rejection_sample_sd']
                if not (isfinite(mean) and mean >= 1 and isfinite(sample_sd) and sample_sd >= 0):
                    raise ValueError(f'Invalid rejection at {wp}: {path}')
                paired = dict(mean=cell['parallel_rejection'],
                              sample_sd=cell['parallel_rejection_sample_sd'])
                if baseline.setdefault(wp, paired) != paired:
                    raise ValueError(f'Reuse scans disagree on the 100/0 baseline at {wp}: {path}')
                data['reused'].append(dict(
                    total_m=3, working_point=wp, label=label, source_model=model, recipe=recipe,
                    a_percent=100, b_percent=0, reuse_percent=percent, mean=mean, sample_sd=sample_sd,
                    n_upstream_seeds=len(SEEDS)))
    data['reuse_baseline'] = baseline
    data['caption'] += (
        ' Dashed curves use 5% to 50% of the training data of the fixed 100/0 Transformer. '
        'Crosses mark the paired 100/0 Transformer baseline reported by the reuse evaluations.')
    return data, sources


if __name__ == '__main__':
    reference.run_cli(
        FIGURE_ID, reference.KIND, prepare_data,
        partial(draw, recipes=reference.SELECTED_RECIPES,
                working_points=WORKING_POINTS, fixed_upstream_reuse=True))
