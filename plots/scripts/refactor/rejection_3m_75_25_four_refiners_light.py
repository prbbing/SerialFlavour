"""Export the paper's 3M 75/25 light-jet rejection and ratio curves."""

from pathlib import Path
import sys

import matplotlib
import numpy as np

matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.ticker import FormatStrFormatter

scripts = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(scripts), str(scripts / 'statistics_update')]
from _figure_cli import pair_first_legend
from figure_runtime import checked_input
from figures.rejection_3m_own_f1_f2_f3 import KIND
from pipeline_common import FIGURE, PAIR_99, SPECS, display_name, read_json, sha
import rejection_3m_own_f1_f2_f3_with_pair_99 as rejection


def render(output_dir=FIGURE / 'refactor'):
    entry, source = checked_input(rejection.FIGURE_ID, KIND)
    if sha(source) != entry['sha256']:
        raise ValueError(f'Prepared data do not match the catalog: {source}')
    data = read_json(source)['payload']
    panels = [panel for panel, (title, _, _, background, _, _) in
              zip(data['panels'], SPECS, strict=True)
              if panel['title'] == title and background == 'light-jet']
    if len(panels) != 2:
        raise ValueError('Expected the b-tagging and c-tagging light-jet panels')

    plt.rcdefaults()
    fig, _ = rejection.draw({**data, 'panels': panels})
    try:
        fig.set_size_inches(11.6, 5.8)
        layout = fig.add_gridspec(1, 2, left=.085, right=.98, top=.84, bottom=.14, wspace=.18)
        tops, ratios = fig.axes[::2], fig.axes[1::2]
        handles, labels = pair_first_legend(tops[0], PAIR_99, 'F3')
        for index, (panel, top, ratio) in enumerate(zip(panels, tops, ratios, strict=True)):
            stack = layout[0, index].subgridspec(2, 1, height_ratios=(3.21, 1), hspace=.16)
            top.set_subplotspec(stack[0])
            ratio.set_subplotspec(stack[1])
            if index > 0:
                top.set_ylabel('')
                ratio.set_ylabel('')
            else:
                ratio.set_ylabel('ratio')
            top.title.set_fontsize(16)
            ratio.set_xticks(np.linspace(panel['lo'], panel['hi'], 9 if panel['signal'] == 'b-jet' else 7))
            ratio.xaxis.set_major_formatter(FormatStrFormatter('%.2f'))
            ratio.set_yticks([.8, 1., 1.2])
            ratio.yaxis.set_major_formatter(FormatStrFormatter('%.1f'))
            for axis in (top, ratio):
                axis.tick_params(labelsize=12)
                axis.xaxis.label.set_fontsize(13)
                axis.yaxis.label.set_fontsize(13)
            ratio.tick_params(axis='y', labelsize=13)
            ratio.tick_params(axis='x', pad=6)

        fig.legends[0].remove()
        fig.legend(handles, [display_name(label) for label in labels], loc='upper center',
                   bbox_to_anchor=(.5, .985), ncols=len(labels), frameon=False, fontsize=15,
                   borderaxespad=.15, borderpad=.2, columnspacing=1.45, handlelength=1.8)

        output_dir.mkdir(parents=True, exist_ok=True)
        stem = output_dir / 'rejection_3m_75_25_four_refiners_light'
        fig.savefig(stem.with_suffix('.png'), dpi=300, facecolor='white')
        with matplotlib.rc_context({'pdf.fonttype': 42}):
            fig.savefig(stem.with_suffix('.pdf'), facecolor='white')
    finally:
        plt.close(fig)


if __name__ == '__main__':
    render()
