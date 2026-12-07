"""Render the six-working-point 3M disjoint allocation scan through 5/95."""

from pathlib import Path
import sys

import matplotlib

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np

from refactor.overlay_3m_width_scan_122k_only import draw, original, plt
from figure_runtime import checked_input, read_prepared_payload
from pipeline_common import refiner_output_id
from pipeline_common import FIGURE, read_json, sha


STEM = 'wp_rejection_3m_width_scan_6wp_100_0_to_5_95'
ALLOCATIONS = list(range(100, 4, -5))
RECIPES = (
    ('DNN-embed', 'DNN-embed'), ('DNN-origin', 'DNN-origin'),
    ('DNN-pair', 'DNN-pair'), ('DNN-ori-pair', 'DNN-ori-pair'),
)


def result_summary(a, recipe):
    folder = original.E1V2 / f'experiment1_ex_v2_p122k_n3m_a{a:03d}_b{100-a:03d}'
    path = folder / 'evaluation' / refiner_output_id(recipe) / 'rejection_comparison_parallel_seed_mean.json'
    summary = read_json(path)
    aggregation = summary['definition']['seed_aggregation']
    if '5 Parallel seeds' not in aggregation or '5 downstream seeds' not in aggregation:
        raise ValueError(f'Unexpected seed aggregation in {path}')
    return summary


def prepare_data():
    entry, source = checked_input(original.FIGURE_ID + '_with_pair_99', original.KIND)
    if sha(source) != entry['sha256']:
        raise ValueError(f'Prepared data do not match the catalog: {source}')
    payload = read_json(source)['payload']
    payload['allocations'] = ALLOCATIONS

    for a in (percent for percent in ALLOCATIONS if percent < 50):
        summaries = {model: result_summary(a, recipe) for model, recipe in RECIPES}
        for key, label in original.WORKING_POINTS:
            cells = {model: original._select_working_point(summary, key)
                     for model, summary in summaries.items()}
            upstream = np.array([(cell['parallel_rejection'], cell['parallel_rejection_sample_sd'])
                                 for cell in cells.values()], dtype=float)
            np.testing.assert_allclose(upstream, np.broadcast_to(upstream[0], upstream.shape),
                                       rtol=1e-12, err_msg=f'Upstream mismatch at {a}/{100-a}, {key}')
            base = dict(total_m=3, working_point=key, label=label, a_percent=a,
                        b_percent=100-a, allocation=f'{a}/{100-a}', n_upstream_seeds=5)
            values = [('Parallel', *upstream[0])]
            values.extend((model, cell['dnn_rejection'], cell['dnn_rejection_sample_sd'])
                          for model, cell in cells.items())
            for model, mean, sample_sd in values:
                if not np.isfinite([mean, sample_sd]).all() or mean < 1 or sample_sd < 0:
                    raise ValueError(f'Invalid rejection summary for {model} at {a}/{100-a}, {key}')
                payload['rows'].append(dict(base, source_model=model, mean=float(mean),
                                            sample_sd=float(sample_sd)))

    payload['fits'] = []
    payload.pop('fit_definition', None)
    payload['caption'] = (
        'Six working points at 3M across the disjoint allocation scan. '
        'Lines connect measured means. Error bars show sample SD across upstream seeds. '
        'The dashed line is the 100/0 Transformer reference.'
    )
    return payload, entry['output']


def render(output_dir=FIGURE, *, step=5, stem=STEM):
    prepared = read_prepared_payload(STEM, 'overlay')
    payload, figure_name = prepared['payload'], prepared['source_layout']
    allocations = [a for a in ALLOCATIONS if a % step == 0]
    payload['allocations'] = allocations
    fig, options = draw(payload, figure_name)
    try:
        major, minor, labels = [], [], []
        for index, a in enumerate([*allocations, 0]):
            if a % 10 == 0:
                major.append(index)
                labels.append(f'{a}/{100-a}')
            else:
                minor.append(index)
        for ax in fig.axes:
            ax.set_xticks(major, labels, rotation=45, ha='right')
            ax.set_xticks(minor, minor=True)
            ax.tick_params(axis='x', which='minor', length=2)
            ax.set_xlim(-.5, major[-1] + .5)

        destination = output_dir / f'{stem}.png'
        destination.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(destination, **options)
        with matplotlib.rc_context({'pdf.fonttype': 42}):
            fig.savefig(destination.with_suffix('.pdf'))
        print(destination)
    finally:
        plt.close(fig)


if __name__ == '__main__':
    render()
