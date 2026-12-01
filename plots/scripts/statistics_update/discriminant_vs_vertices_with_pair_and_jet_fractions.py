"""Show vertex multiplicity fractions behind the 3M 75/25 discriminant curves."""
from _figure_cli import run_cli

import discriminant_vs_vertices_with_pair_99 as pair_figure
from figure_runtime import checked_input
from pipeline_common import PAIR_99, read_json, sha


FIGURE_ID = 'discriminant_vs_vertices_3m_75_25_with_pair_and_jet_fractions'
KIND = pair_figure.original.KIND
BAR_COLOUR = '#DCE1E6'
AXIS_COLOUR = '#56616B'


def prepare_data():
    entry, source = checked_input(pair_figure.FIGURE_ID, KIND)
    if sha(source) != entry['sha256']:
        raise ValueError('The DNN-pair figure input differs from the prepared catalog')
    data = read_json(source)['payload']
    data['jet_fractions'] = []
    for flavour in range(3):
        counts = {row['count']: row['n_jets'] for row in data['summary']
                  if row['model'] == PAIR_99 and row['flavour'] == flavour and row['tag'] == 'b'}
        total, = (row['n_jets'] for row in data['overall']
                  if row['model'] == PAIR_99 and row['flavour'] == flavour and row['tag'] == 'b')
        if total <= 0 or sum(counts.values()) != total or set(counts) != set(range(data['limit'] + 1)):
            raise ValueError(f'Vertex counts do not cover the complete Y-test sample for flavour {flavour}')
        data['jet_fractions'].append([
            dict(count=count, n_jets=n_jets, fraction=n_jets / total)
            for count, n_jets in sorted(counts.items())
        ])
    return data, [source]


def draw(data):
    from matplotlib.ticker import PercentFormatter

    fig, options = pair_figure.original.draw(
        {**data, 'quantiles': []}, models=pair_figure.MODELS, styles=pair_figure.STYLES,
    )
    fig.set_size_inches(14, 9)
    for index, ax in enumerate(fig.axes.copy()):
        is_right_column = index % 2 == 1
        if is_right_column:
            direction = '+' if index // 2 == 1 else '-'
            ax.set_title(ax.get_title().replace('$D_c$', rf'${direction}\Delta D_c$'))
            ax.set_ylabel('')
        fractions = data['jet_fractions'][index // 2]
        counts = [bin_['count'] for bin_ in fractions]
        heights = [bin_['fraction'] for bin_ in fractions]
        ax.set_xlim(-0.5, data['limit'] + 0.5)
        right = ax.twinx()
        right.set_zorder(ax.get_zorder() - 1)
        ax.patch.set_visible(False)
        right.bar(counts, heights, width=0.72, color=BAR_COLOUR)
        right.set(ylim=(0, 1), yticks=[0, 0.25, 0.5, 0.75, 1],
                  ylabel='Jet fraction within flavour' if is_right_column else '')
        right.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
        right.yaxis.label.set_color(AXIS_COLOUR)
        right.tick_params(axis='y', colors=AXIS_COLOUR)
        for count, height in zip(counts, heights):
            inside_bar = 0.1 <= height <= 0.55 or height > 0.9
            right.annotate(f'{height:.2%}' if height >= .01 else f'{height * 100:.2g}%',
                           (count, height), xytext=(0, -14 if inside_bar else 3),
                           textcoords='offset points', ha='center',
                           va='top' if inside_bar else 'bottom', fontsize=7,
                           color=AXIS_COLOUR, zorder=5)
    return fig, options


if __name__ == '__main__':
    run_cli(FIGURE_ID, KIND, prepare_data, draw)
