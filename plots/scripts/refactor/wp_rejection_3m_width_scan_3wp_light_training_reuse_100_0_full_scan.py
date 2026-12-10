"""Render the full 3M DNN-ori-pair scans at three or six working points."""

from argparse import ArgumentParser
from math import isfinite

import matplotlib

import wp_rejection_3m_width_scan_3wp_light_training_reuse_100_0_10pct as reference
from wp_rejection_3m_width_scan_6wp_100_0_to_5_95 import prepare_data as prepare_disjoint
from wp_rejection_3m_width_scan_6wp_training_reuse_100_0_10pct import draw as draw_six_wp
from figures.overlay_1m_5m import _select_wp
from figures.overlay_3m_width_scan_six_working_points import WORKING_POINTS as SIX_WORKING_POINTS
from figures.overlay_3m_width_scan_training_reuse_light_100_0 import AGGREGATE, RESULTS, SCAN
from pipeline_common import FIGURE, SEEDS, read_json


STEM = 'wp_rejection_3m_width_scan_3wp_light_training_reuse_100_0_full_scan'
SIX_WP_STEM = 'wp_rejection_3m_width_scan_6wp_training_reuse_100_0_full_scan'
MODEL = reference.original.MODEL
RECIPE = 'F3_embed_aux'
WORKING_POINTS = reference.original.WORKING_POINTS


def prepare_data(working_points=WORKING_POINTS):
    disjoint, _ = prepare_disjoint()
    keys = {key for key, _ in working_points}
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
        path = RESULTS / f'{SCAN}_r{percent:03d}' / 'evaluation' / RECIPE / AGGREGATE
        summary = read_json(path)
        aggregation = summary['definition']['seed_aggregation']
        if '5 Parallel seeds' not in aggregation or '5 downstream seeds' not in aggregation:
            raise ValueError(f'Unexpected reuse aggregation in {path}')
        for key, label in working_points:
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


def render(*, step=5, stem=None, six_working_points=False):
    working_points = SIX_WORKING_POINTS if six_working_points else WORKING_POINTS
    stem = stem or (SIX_WP_STEM if six_working_points else STEM)
    payload = prepare_data(working_points)
    for series, percent in (('upstream', 'a_percent'), ('disjoint', 'a_percent'),
                            ('reused', 'reuse_percent')):
        payload[series] = [row for row in payload[series] if row[percent] % step == 0]
    if six_working_points:
        fig, options = draw_six_wp(payload, stem=stem)
    else:
        fig, options = reference.draw(payload, f'{stem}.png')
    try:
        for ax in fig.axes:
            ax.title.set_fontsize(17)
            ax.tick_params(axis='y', labelsize=13.5)
            ax.grid(axis='y', linewidth=0.5)
        for label in fig.legends[0].get_texts():
            label.set_fontsize(16)
        destination = FIGURE / f'{stem}.png'
        fig.savefig(destination, **options)
        with matplotlib.rc_context({'pdf.fonttype': 42}):
            fig.savefig(destination.with_suffix('.pdf'))
        print(destination)
    finally:
        reference.plt.close(fig)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--six-working-points', action='store_true', help='Include the heavy-jet working points.')
    render(six_working_points=parser.parse_args().six_working_points)
