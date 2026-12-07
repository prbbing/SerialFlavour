"""Extend the 3M, fixed-100/0 training-data reuse plot to all six working points."""

from argparse import ArgumentParser
from math import isfinite

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from refactor import wp_rejection_3m_width_scan_3wp_light_training_reuse_100_0_10pct as light
from figure_runtime import checked_input, read_prepared_payload
from figures import overlay_3m_width_scan_six_working_points as scan
from figures.overlay_3m_width_scan_training_reuse_light_100_0 import AGGREGATE, RESULTS, SCAN
from pipeline_common import refiner_output_id
from pipeline_common import FIGURE, SEEDS, read_json, sha


STEM = 'wp_rejection_3m_width_scan_6wp_training_reuse_100_0_10pct'
LIGHT_WPS = {key for key, _ in light.original.WORKING_POINTS}
HEAVY_WPS = [(key, label) for key, label in scan.WORKING_POINTS if key not in LIGHT_WPS]
MODEL = light.original.MODEL
RECIPE = 'DNN-ori-pair'
EMBED = 'DNN-embed'


def load_payload(figure_id, kind):
    entry, source = checked_input(figure_id, kind)
    if sha(source) != entry['sha256']:
        raise ValueError(f'Prepared data do not match the catalog: {source}')
    return read_json(source)['payload']


def prepare_data(*, include_embed=False):
    payload = load_payload(light.original.FIGURE_ID, light.original.KIND)
    disjoint = load_payload(scan.FIGURE_ID, scan.KIND)
    refiners = [(MODEL, RECIPE, HEAVY_WPS)]
    if include_embed:
        refiners.append((EMBED, 'DNN-embed', scan.WORKING_POINTS))

    disjoint_series = [('upstream', 'Parallel', range(100, 49, -10), HEAVY_WPS)]
    disjoint_series.extend(('disjoint', model, range(90, 49, -10), working_points)
                           for model, _, working_points in refiners)
    for field, model, allocations, working_points in disjoint_series:
        keys = {key for key, _ in working_points}
        rows = [row for row in disjoint['rows'] if row['working_point'] in keys
                and row['source_model'] == model and row['a_percent'] in allocations]
        expected = {(key, a) for key in keys for a in allocations}
        if len(rows) != len(expected) or {(r['working_point'], r['a_percent']) for r in rows} != expected:
            raise ValueError(f'Missing or duplicate points for {model} in {field}')
        payload[field].extend(rows)

    heavy_keys = {key for key, _ in HEAVY_WPS}
    for field in ('fits', 'reference_lines'):
        payload[field].extend(row for row in disjoint[field] if row['working_point'] in heavy_keys)

    reuse_baseline = {}
    for model, recipe, working_points in refiners:
        for percent in range(10, 101, 10):
            path = RESULTS / f'{SCAN}_r{percent:03d}' / 'evaluation' / refiner_output_id(recipe) / AGGREGATE
            summary = read_json(path)
            aggregation = summary['definition']['seed_aggregation']
            if '5 Parallel seeds' not in aggregation or '5 downstream seeds' not in aggregation:
                raise ValueError(f'Unexpected seed aggregation in {path}')
            for key, label in working_points:
                cell = scan._select_working_point(summary, key)
                paired = cell['parallel_rejection'], cell['parallel_rejection_sample_sd']
                if reuse_baseline.setdefault(key, paired) != paired:
                    raise ValueError(f'Fixed 100/0 Transformer baseline differs at {key}: {path}')
                mean, sd = cell['dnn_rejection'], cell['dnn_rejection_sample_sd']
                if not (isfinite(mean) and mean >= 1 and isfinite(sd) and sd >= 0):
                    raise ValueError(f'Invalid rejection summary at {key}: {path}')
                payload['reused'].append(dict(
                    total_m=3, working_point=key, label=label, source_model=model, recipe=recipe,
                    a_percent=100, b_percent=0, reuse_percent=percent, mean=mean, sample_sd=sd,
                    n_upstream_seeds=len(SEEDS),
                ))
    return payload


def draw(payload, *, stem=STEM, recipes=(MODEL,)):
    fig, options = light.draw(payload, f'{stem}.png', working_points=scan.WORKING_POINTS, recipes=recipes)
    row_height = fig.get_figheight()
    fig.set_size_inches(fig.get_figwidth(), 13.3)
    height_ratio = row_height / fig.get_figheight()
    fig.subplots_adjust(top=1 - .20 * height_ratio, bottom=.18 * height_ratio, hspace=.36)
    for legend, y in zip(fig.legends, (.99, .925), strict=True):
        legend.set_bbox_to_anchor((.5, 1 - (1 - y) * height_ratio))
    return fig, options


def render(output_dir=FIGURE / 'refactor', *, include_embed=False):
    stem = f'{STEM}_with_embed' if include_embed else STEM
    recipes = (EMBED, MODEL) if include_embed else (MODEL,)
    payload = read_prepared_payload(stem, 'overlay')['payload']
    fig, options = draw(payload, stem=stem, recipes=recipes)
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
        destination = output_dir / stem
        fig.savefig(destination.with_suffix('.png'), **options)
        with light.matplotlib.rc_context({'pdf.fonttype': 42}):
            fig.savefig(destination.with_suffix('.pdf'))
    finally:
        light.plt.close(fig)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--with-embed', action='store_true', help='Include the DNN-embed refiner.')
    render(include_embed=parser.parse_args().with_embed)
