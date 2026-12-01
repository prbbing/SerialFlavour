"""Add DNN-graph-107 to the six-working-point 3M allocation scan."""
from _figure_cli import run_cli
from _graph_107_data import GRAPH, disjoint_rows
from figure_runtime import checked_input
import overlay_3m_width_scan_six_working_points_with_pair_99 as reference
from pipeline_common import read_json

FIGURE_ID = reference.FIGURE_ID + '_and_graph_107'


def prepare_data():
    _, source = checked_input(reference.FIGURE_ID, reference.original.KIND)
    data = read_json(source)['payload']
    upstream = [row for row in data['rows'] if row['source_model'] == 'Parallel']
    graph_rows, sources = disjoint_rows(upstream, reference.original.WORKING_POINTS)
    data['rows'].extend(graph_rows)
    data['models'].append(GRAPH)
    data['model_styles'][GRAPH] = {'marker': 'D', 'offset': .34}
    data['caption'] += (' DNN-graph-107 uses the disjoint B allocation. Its points show absolute '
                        'rejection from the graph evaluation, with the paired upstream recorded separately.')
    return data, [source, *sources]


if __name__ == '__main__':
    run_cli(FIGURE_ID, reference.original.KIND, prepare_data, reference.original.draw)
