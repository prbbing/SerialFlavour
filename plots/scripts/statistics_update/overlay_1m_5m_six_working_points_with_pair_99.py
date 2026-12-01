"""Plot the 1M and 5M allocation scans with DNN-pair-99 and DNN-graph-107."""
from _figure_cli import run_cli
from _graph_107_data import GRAPH, disjoint_rows
from _pair_99_data import add_pair_99
from figure_runtime import checked_input
from figures import overlay_1m_5m_six_working_points as original
from pipeline_common import DEFAULT_GRAPH_REFINER, read_json

FIGURE_ID = original.FIGURE_ID + '_with_pair_99'


def prepare_data():
    _, source = checked_input(original.FIGURE_ID, original.KIND)
    data = read_json(source)['payload']
    data, sources = add_pair_99(data, [source], original.ALL_WORKING_POINTS, original.MODEL_STYLE)
    data['rows'] = [row for row in data['rows'] if row['source_model'] != DEFAULT_GRAPH_REFINER]
    upstream = [row for row in data['rows'] if row['source_model'] == 'Parallel']
    for size in data['sizes']:
        rows, graph_sources = disjoint_rows(upstream, original.ALL_WORKING_POINTS, total_m=size)
        data['rows'].extend(rows)
        sources.extend(graph_sources)
    index = data['models'].index(DEFAULT_GRAPH_REFINER)
    data['models'][index] = GRAPH
    data['model_styles'][GRAPH] = data['model_styles'].pop(DEFAULT_GRAPH_REFINER)
    data['caption'] += (' The DNN-graph curves use the 107-feature refiner trained on disjoint B data. '
                        'The plotted graph values are absolute rejection from its own evaluations.')
    return data, sources


if __name__ == '__main__':
    run_cli(FIGURE_ID, original.KIND, prepare_data, original.draw)
