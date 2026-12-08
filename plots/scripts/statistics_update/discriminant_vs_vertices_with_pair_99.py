"""Add the 99-input DNN-pair to the 3M 75/25 figure with DNN-graph."""
from functools import partial

from _figure_cli import run_cli

import discriminant_vs_vertices_with_graph_107 as graph_figure
from figure_runtime import checked_input
from figures import discriminant_vs_vertices as original
from pipeline_common import MODEL_COLORS, PAIR_99, read_json, sha


FIGURE_ID = graph_figure.FIGURE_ID + '_and_pair_99'
MODELS = ('DNN-embed', PAIR_99, 'DNN-ori-pair', graph_figure.GRAPH)
STYLES = {**graph_figure.STYLES, PAIR_99: (MODEL_COLORS[PAIR_99], 'P')}


def prepare_data():
    entry, reference = checked_input(graph_figure.FIGURE_ID, original.KIND)
    if sha(reference) != entry['sha256']:
        raise ValueError('The DNN-graph figure input differs from the prepared catalog')
    data = read_json(reference)['payload']
    counts, overall, _, sources = original.prepare_vertex_refiners((PAIR_99,))
    for key, frame, per_seed_key, group in (
        ('summary', counts, 'supplementary_per_seed', ['feature', 'count', 'flavour', 'tag']),
        ('overall', overall, 'supplementary_overall_per_seed', ['flavour', 'tag']),
    ):
        if not (frame.groupby(group).n_jets.nunique() == 1).all():
            raise ValueError(f'Jet counts vary by upstream seed for {key}')
        if not frame.mean_delta.notna().equals(frame.n_jets.gt(0)):
            raise ValueError(f'Invalid empty bins for {key}')
        summary = frame.groupby(group, as_index=False).agg(
            mean=('mean_delta', 'mean'), sd=('mean_delta', 'std'),
            n_seeds=('mean_delta', 'count'), n_jets=('n_jets', 'first'),
        )
        expected_counts = {tuple(row[field] for field in group): row['n_jets']
                           for row in data[key] if row['model'] == graph_figure.GRAPH}
        actual_counts = {tuple(row[field] for field in group): row['n_jets']
                         for row in summary.to_dict('records')}
        if expected_counts != actual_counts:
            raise ValueError(f'DNN-pair jet counts differ from the existing figure for {key}')
        summary['model'] = PAIR_99
        data[key].extend(original.finite_records(summary))
        data[per_seed_key].extend(original.finite_records(frame))
    data['models'].insert(data['models'].index('DNN-ori-pair'), PAIR_99)
    data['pair_99_baseline'] = 'Exact original 75/25 Transformer predictions matched by upstream seed.'
    return data, [reference, *sources]


if __name__ == '__main__':
    run_cli(FIGURE_ID, original.KIND, prepare_data,
            partial(original.draw, models=MODELS, styles=STYLES))
