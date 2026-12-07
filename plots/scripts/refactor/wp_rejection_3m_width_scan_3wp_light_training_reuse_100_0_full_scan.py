"""Render the full 3M DNN-ori-pair disjoint and fixed-upstream reuse scans."""

from math import isfinite

from pathlib import Path
import sys

import matplotlib

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from figure_runtime import read_prepared_payload
from refactor import wp_rejection_3m_width_scan_3wp_light_training_reuse_100_0_10pct as reference
from refactor.wp_rejection_3m_width_scan_6wp_100_0_to_5_95 import prepare_data as prepare_disjoint
from figures.overlay_1m_5m import _select_wp
from figures.overlay_3m_width_scan_training_reuse_light_100_0 import AGGREGATE, RESULTS, SCAN
from pipeline_common import refiner_output_id
from pipeline_common import FIGURE, SEEDS, read_json


STEM = 'wp_rejection_3m_width_scan_3wp_light_training_reuse_100_0_full_scan'
MODEL = reference.original.MODEL
RECIPE = 'DNN-ori-pair'
WORKING_POINTS = reference.original.WORKING_POINTS


def prepare_data():
    disjoint, _ = prepare_disjoint()
    keys = {key for key, _ in WORKING_POINTS}
    selected = [row for row in disjoint['rows'] if row['working_point'] in keys]
    payload = {
        'upstream': [row for row in selected if row['source_model'] == 'Parallel'],
        'disjoint': [row for row in selected if row['source_model'] == MODEL],
        'reused': [],
        'fits': [],
        'reference_lines': [row for row in disjoint['reference_lines'] if row['working_point'] in keys],
    }
    baseline = {}
    for percent in range(5, 101, 5):
        path = RESULTS / f'{SCAN}_r{percent:03d}' / 'evaluation' / refiner_output_id(RECIPE) / AGGREGATE
        summary = read_json(path)
        aggregation = summary['definition']['seed_aggregation']
        if '5 Parallel seeds' not in aggregation or '5 downstream seeds' not in aggregation:
            raise ValueError(f'Unexpected reuse aggregation in {path}')
        for key, label in WORKING_POINTS:
            cell = _select_wp(summary, key)
            paired = cell['parallel_rejection'], cell['parallel_rejection_sample_sd']
            if baseline.setdefault(key, paired) != paired:
                raise ValueError(f'Fixed 100/0 Transformer baseline differs at {key}: {path}')
            mean, sd = cell['dnn_rejection'], cell['dnn_rejection_sample_sd']
            if not (isfinite(mean) and mean >= 1 and isfinite(sd) and sd >= 0):
                raise ValueError(f'Invalid reuse summary at {key}: {path}')
            payload['reused'].append(dict(
                total_m=3, working_point=key, label=label, source_model=MODEL, recipe=RECIPE,
                a_percent=100, b_percent=0, reuse_percent=percent,
                mean=mean, sample_sd=sd, n_upstream_seeds=len(SEEDS),
            ))
    return payload


def render(output_dir=FIGURE, *, step=5, stem=STEM):
    payload = read_prepared_payload(STEM, 'overlay')['payload']
    for series, percent in (('upstream', 'a_percent'), ('disjoint', 'a_percent'),
                            ('reused', 'reuse_percent')):
        payload[series] = [row for row in payload[series] if row[percent] % step == 0]
    fig, options = reference.draw(payload, f'{stem}.png')
    try:
        for ax in fig.axes:
            ax.title.set_fontsize(17)
            ax.tick_params(axis='y', labelsize=13.5)
            ax.grid(axis='y', linewidth=0.5)
        for label in fig.legends[0].get_texts():
            label.set_fontsize(16)
        destination = output_dir / f'{stem}.png'
        fig.savefig(destination, **options)
        with matplotlib.rc_context({'pdf.fonttype': 42}):
            fig.savefig(destination.with_suffix('.pdf'))
        print(destination)
    finally:
        reference.plt.close(fig)


if __name__ == '__main__':
    render()
