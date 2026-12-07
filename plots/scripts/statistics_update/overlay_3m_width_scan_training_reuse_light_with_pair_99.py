"""Compare the pair-statistics ablations across the 3M disjoint B allocations."""
from functools import partial

from _figure_cli import run_cli
import overlay_3m_width_scan_training_reuse_light as original
from overlay_3m_width_scan_training_reuse_light_with_ori_pair_104 import add_disjoint_recipe
from pipeline_common import PAIR_99, PAIR_99_SUFFIX, WORKING_POINTS
from training_reuse_variants import draw, prepare_disjoint_data

FIGURE_ID = original.FIGURE_ID + '_with_pair_99'
BASE_RECIPES = original.SELECTED_RECIPES
RECIPES = {'DNN-embed': BASE_RECIPES['DNN-embed'], PAIR_99: PAIR_99, 'DNN-ori-pair': BASE_RECIPES['DNN-ori-pair']}


def prepare_data():
    data, sources = prepare_disjoint_data(BASE_RECIPES, WORKING_POINTS)
    add_disjoint_recipe(data, sources, PAIR_99, PAIR_99_SUFFIX)
    return data, sources


if __name__ == '__main__':
    run_cli(FIGURE_ID, original.KIND, prepare_data,
            partial(draw, recipes=RECIPES, working_points=WORKING_POINTS,
                    marker_overrides={PAIR_99: ('v', .20)}))
