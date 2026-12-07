"""Replace DNN-graph-104 with DNN-graph in the 3M 75/25 vertex figure."""
from functools import partial

from _figure_cli import run_cli

import pandas as pd

from figure_runtime import checked_input
from figures import discriminant_vs_vertices as original
from pipeline_common import MODEL_COLORS, SEEDS, read_json, sha
from _graph_107_data import GRAPH, SUFFIX

FIGURE_ID = original.FIGURE_ID + '_with_graph_107'
LEGACY_GRAPH = 'DNN-graph-104'
MODELS = tuple(GRAPH if model == LEGACY_GRAPH else model for model in original.DISPLAY_MODELS)
STYLES = {**original.STYLES, GRAPH: (MODEL_COLORS[GRAPH], original.STYLES[LEGACY_GRAPH][1])}
FEATURES = original.E1V2 / 'probe_substructure/tables/jet_level_features.npz'
SOURCE = (original.E1V2 / f'{original.EXPERIMENT}_{SUFFIX}' / 'analysis'
          / 'discriminant_by_vertices_seed_mean.json')


def replace_graph(data, key, old_rows, incoming, group):
    frame = pd.DataFrame(incoming)
    if set(frame['model']) != {GRAPH} or frame.duplicated([*group, 'upstream_seed']).any():
        raise ValueError(f'Unexpected graph records for {key}')
    if not frame.groupby(group).upstream_seed.apply(set).map(lambda seeds: seeds == set(SEEDS)).all():
        raise ValueError(f'Incomplete set of upstream seeds for {key}')
    counts = frame.groupby(group).n_jets
    if not (counts.nunique() == 1).all():
        raise ValueError(f'Jet counts vary by upstream seed for {key}')
    if not frame.mean_delta.notna().equals(frame.n_jets.gt(0)):
        raise ValueError(f'Invalid empty bins for {key}')
    summary = frame.groupby(group, as_index=False).agg(
        mean=('mean_delta', 'mean'), sd=('mean_delta', 'std'),
        n_seeds=('mean_delta', 'count'), n_jets=('n_jets', 'first'))
    expected_counts = {tuple(row[field] for field in group): row['n_jets']
                       for row in old_rows if row['model'] == LEGACY_GRAPH}
    actual_counts = {tuple(row[field] for field in group): row['n_jets']
                     for row in summary.to_dict('records')}
    if expected_counts != actual_counts:
        raise ValueError(f'Graph-107 bin counts disagree with the original figure for {key}')
    summary['model'] = GRAPH
    data[key] = [row for row in old_rows if row['model'] != LEGACY_GRAPH]
    data[key].extend(original.finite_records(summary))


def prepare_data():
    _, reference = checked_input(original.FIGURE_ID, original.KIND)
    data = read_json(reference)['payload']
    results = read_json(SOURCE)
    if (results['split'] != 'y_test' or results['feature'] != data['feature']
            or results['feature_sha256'] != sha(FEATURES)
            or results['upstream_seeds'] != SEEDS or results['downstream_seeds'] != SEEDS):
        raise ValueError('The graph-107 summary does not match the reference Y-test selection')
    for key, source_key, per_seed_key, group in (
        ('summary', 'rows', 'supplementary_per_seed', ['feature', 'count', 'flavour', 'tag']),
        ('overall', 'overall', 'supplementary_overall_per_seed', ['flavour', 'tag']),
    ):
        incoming = results[source_key]
        replace_graph(data, key, data[key], incoming, group)
        data[per_seed_key] = [row for row in data[per_seed_key] if row['model'] != LEGACY_GRAPH] + incoming
    data['models'] = [GRAPH if model == LEGACY_GRAPH else model for model in data['models']]
    data['graph107_baseline'] = 'Original 75/25 Transformer matched by upstream seed and feature-cache hashes.'
    return data, [reference, FEATURES, SOURCE]


if __name__ == '__main__':
    run_cli(FIGURE_ID, original.KIND, prepare_data,
            partial(original.draw, models=MODELS, styles=STYLES))
