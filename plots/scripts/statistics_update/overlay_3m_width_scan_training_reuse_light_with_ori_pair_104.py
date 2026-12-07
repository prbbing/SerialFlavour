"""Add the available disjoint-B DNN-ori-pair-104 curve to the 3M allocation comparison."""
from functools import partial
from math import isclose, isfinite

from _figure_cli import run_cli
import overlay_3m_width_scan_training_reuse_light as original
from figures.overlay_1m_5m import _select_wp, refiner_evaluation
from overlay_3m_width_scan_training_reuse import AGGREGATE, ALLOCATIONS
from pipeline_common import refiner_output_id
from pipeline_common import ORI_PAIR_104, ORI_PAIR_104_SUFFIX, SEEDS, WORKING_POINTS, read_json
from training_reuse_variants import draw

FIGURE_ID = original.FIGURE_ID + '_with_ori_pair_104'
RECIPES = {**original.SELECTED_RECIPES, ORI_PAIR_104: ORI_PAIR_104}


def prepare_data(model=ORI_PAIR_104, suffix=ORI_PAIR_104_SUFFIX):
    data, sources = original.prepare_data(recipes=original.SELECTED_RECIPES,
                                          working_points=WORKING_POINTS, include_100_0_reuse=False)
    add_disjoint_recipe(data, sources, model, suffix)
    return data, sources


def add_disjoint_recipe(data, sources, model, suffix):
    upstream = {(r['a_percent'], r['working_point']): r for r in data['upstream']}
    for allocation in ALLOCATIONS[1:]:
        path = refiner_evaluation(3, allocation, suffix) / refiner_output_id(model) / AGGREGATE
        summary = read_json(path)
        if 'mean over 5 Parallel seeds' not in summary['definition']['seed_aggregation']:
            raise ValueError(f'Expected a five-upstream-seed summary: {path}')
        sources.append(path)
        for key, label in WORKING_POINTS:
            cell = _select_wp(summary, key)
            baseline = upstream[allocation, key]
            if not (isclose(baseline['mean'], cell['parallel_rejection'], rel_tol=1e-12)
                    and isclose(baseline['sample_sd'], cell['parallel_rejection_sample_sd'], rel_tol=1e-12)):
                raise ValueError(f'{model} upstream baseline differs at {allocation}/{100-allocation}, {key}')
            mean, sd = cell['dnn_rejection'], cell['dnn_rejection_sample_sd']
            if not (isfinite(mean) and mean >= 1 and isfinite(sd) and sd >= 0):
                raise ValueError(f'Invalid {model} rejection at {key}: {path}')
            data['disjoint'].append(dict(total_m=3, working_point=key, label=label,
                a_percent=allocation, b_percent=100-allocation, source_model=model,
                recipe=model, n_upstream_seeds=len(SEEDS), mean=mean, sample_sd=sd))
    if data['reused']:
        data['caption'] += f' {model} results are available for disjoint B training.'


if __name__ == '__main__':
    run_cli(FIGURE_ID, original.KIND, prepare_data,
            partial(draw, recipes=RECIPES, working_points=WORKING_POINTS))
