"""Add DNN-graph to the disjoint-B and fixed-100/0 reuse curves."""
from functools import partial

from _figure_cli import run_cli
from _graph_107_data import AGGREGATE, GRAPH, SUFFIX, disjoint_rows, working_point_rows
from figure_runtime import checked_input
from figures import overlay_3m_width_scan_training_reuse_light_100_0 as BASE
from pipeline_common import refiner_output_id
from pipeline_common import read_json

FIGURE_ID = BASE.FIGURE_ID + '_with_graph_107'
REFERENCE_ID = BASE.FIGURE_ID + '_without_reuse_baseline'
KIND = BASE.reference.KIND
WORKING_POINTS = BASE.WORKING_POINTS
RECIPES = {**BASE.reference.SELECTED_RECIPES, GRAPH: GRAPH}


def prepare_data():
    _, source = checked_input(REFERENCE_ID, KIND)
    data = read_json(source)['payload']
    graph_rows, sources = disjoint_rows(data['upstream'], WORKING_POINTS)
    data['disjoint'].extend(graph_rows)
    for percent in range(5, 51, 5):
        path = (BASE.RESULTS / f'{BASE.SCAN}_r{percent:03d}_{SUFFIX}'
                / 'evaluation' / refiner_output_id(GRAPH) / AGGREGATE)
        sources.append(path)
        for row in working_point_rows(path, WORKING_POINTS, data['reuse_baseline']):
            data['reused'].append(dict(row, a_percent=100, b_percent=0, reuse_percent=percent))
    data['caption'] += ' DNN-graph is shown for both downstream-training protocols.'
    return data, [source, *sources]


if __name__ == '__main__':
    run_cli(FIGURE_ID, KIND, prepare_data,
            partial(BASE.draw, recipes=RECIPES, working_points=WORKING_POINTS,
                    fixed_upstream_reuse=True, show_reuse_baseline=False,
                    marker_overrides={GRAPH: ('D', .22)}))
