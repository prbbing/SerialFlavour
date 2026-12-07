"""Plot the measured 3M disjoint and fixed-100/0 reuse curves through 0/100."""
from math import isclose, isfinite

from _figure_cli import run_cli
from figures.overlay_1m_5m import _select_wp
from overlay_3m_width_scan_training_reuse_light_100_0_with_graph_107 import (
    BASE, GRAPH, KIND, RECIPES, WORKING_POINTS, prepare_data as prepare_reference,
)
from pipeline_common import refiner_output_id
from pipeline_common import SEEDS, read_json


FIGURE_ID = BASE.FIGURE_ID + '_full_range_with_graph_107'


def prepare_data():
    data, sources = prepare_reference()
    for percent in range(55, 101, 5):
        for model, recipe in BASE.reference.SELECTED_RECIPES.items():
            path = BASE.RESULTS / f'{BASE.SCAN}_r{percent:03d}' / 'evaluation' / refiner_output_id(recipe) / BASE.AGGREGATE
            summary = read_json(path)
            if 'mean over 5 Parallel seeds' not in summary['definition']['seed_aggregation']:
                raise ValueError(f'Expected a five-upstream-seed summary: {path}')
            sources.append(path)
            for wp, label in WORKING_POINTS:
                cell = _select_wp(summary, wp)
                baseline = data['reuse_baseline'][wp]
                if not all(isclose(cell[key], baseline[stat], rel_tol=1e-12) for key, stat in (
                        ('parallel_rejection', 'mean'), ('parallel_rejection_sample_sd', 'sample_sd'))):
                    raise ValueError(f'Fixed 100/0 Transformer baseline differs at {wp}: {path}')
                mean, sd = cell['dnn_rejection'], cell['dnn_rejection_sample_sd']
                if not (isfinite(mean) and mean >= 1 and isfinite(sd) and sd >= 0):
                    raise ValueError(f'Invalid rejection or sample SD at {wp}: {path}')
                data['reused'].append(dict(
                    total_m=3, working_point=wp, label=label, source_model=model, recipe=recipe,
                    a_percent=100, b_percent=0, reuse_percent=percent, mean=mean, sample_sd=sd,
                    n_upstream_seeds=len(SEEDS)))

    data['caption'] = (
        'Light-jet rejection at three working points for the 3M training pool. '
        'Solid refiner curves use disjoint B training data from 95/5 through 50/50. '
        'Dashed curves use the right-hand percentage of the fixed 100/0 Transformer training set. '
        'DNN-embed and DNN-ori-pair (107) cover 5% to 100% reuse, and DNN-graph covers 5% to 50%. '
        'The upstream quadratic fit spans the measured upstream allocations. '
        'Error bars show sample SD across five upstream seeds after averaging downstream seeds within each.')
    return data, sources


def draw(data):
    fig, save_options = BASE.draw(
        data, recipes=RECIPES, working_points=WORKING_POINTS, fixed_upstream_reuse=True,
        show_reuse_baseline=False, marker_overrides={GRAPH: ('D', .22)},
        model_labels={'DNN-ori-pair': 'DNN-ori-pair (107)', GRAPH: 'DNN-graph (107)'})
    fig.set_size_inches(21, 7.2)
    labels = [f'{100-percent}/{percent}' for percent in range(0, 101, 5)]
    for axis in fig.axes:
        axis.set_xlim(-.60, 20.56)
        axis.set_xticks(range(len(labels)), labels, rotation=45, ha='right', fontsize=8.5)
        axis.set_xlabel('Upstream/Downstream allocation')
        axis.set_box_aspect(.88)
    for legend in fig.legends:
        for label in legend.get_texts():
            if label.get_text() == 'Reused 100/0 Transformer training data':
                label.set_text('Fixed 100/0 Transformer reuse (right-hand %)')
    fig.subplots_adjust(bottom=.18, top=.80)
    return fig, save_options


if __name__ == '__main__':
    run_cli(FIGURE_ID, KIND, prepare_data, draw)
