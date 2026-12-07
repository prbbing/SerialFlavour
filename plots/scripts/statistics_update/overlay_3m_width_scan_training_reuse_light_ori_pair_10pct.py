"""Plot the measured DNN-ori-pair results at every 10-point step."""
from _figure_cli import run_cli
from figure_runtime import checked_input
from overlay_3m_width_scan_training_reuse_light_full_range import (
    BASE, FIGURE_ID as REFERENCE_ID, KIND, WORKING_POINTS,
)
from pipeline_common import read_json, sha


FIGURE_ID = 'wp_rejection_3m_width_scan_3wp_light_training_reuse_100_0_full_range_ori_pair_10pct'
MODEL = 'DNN-ori-pair'
PERCENTS = range(0, 101, 10)
SERIES = (
    ('disjoint', 'b_percent', range(10, 51, 10)),
    ('reused', 'reuse_percent', range(10, 101, 10)),
)


def prepare_data():
    entry, source = checked_input(REFERENCE_ID, KIND)
    if sha(source) != entry['sha256']:
        raise ValueError('The reference figure data differ from the prepared catalog')
    reference = read_json(source)['payload']
    data = {key: reference[key] for key in ('fits', 'reference_lines')}
    data['upstream'] = [row for row in reference['upstream'] if row['a_percent'] in PERCENTS]
    for key, field, percents in SERIES:
        rows = [r for r in reference[key] if r['source_model'] == MODEL and r[field] in percents]
        expected = {(wp, percent) for wp, _ in WORKING_POINTS for percent in percents}
        if len(rows) != len(expected) or {(r['working_point'], r[field]) for r in rows} != expected:
            raise ValueError(f'Missing or duplicate DNN-ori-pair points for {key}')
        data[key] = rows
    return data, [source]


def draw(data, *, working_points=WORKING_POINTS, recipes=(MODEL,)):
    fig, options = BASE.draw(
        data, recipes=recipes, working_points=working_points,
        marker_overrides={'DNN-embed': ('s', .24)},
        fixed_upstream_reuse=True, show_reuse_baseline=False,
    )
    fig.set_size_inches(21, 7.2)
    labels = [f'{100 - percent}/{percent}' for percent in PERCENTS]
    for ax in fig.axes:
        ax.set_xlim(-.60, 20.56)
        ax.set_xticks([percent / 5 for percent in PERCENTS], labels,
                      rotation=45, ha='right', fontsize=8.5)
        ax.set_box_aspect(.88)
    for label in fig.legends[1].get_texts():
        if label.get_text() == 'Reused 100/0 Transformer training data':
            label.set_text('Fixed 100/0 Transformer reuse (right-hand %)')
    fig.subplots_adjust(bottom=.18, top=.80)
    return fig, options


if __name__ == '__main__':
    run_cli(FIGURE_ID, KIND, prepare_data, draw)
