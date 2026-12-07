"""Render the light-rejection parameter-budget comparison for the paper."""

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from figures.light_rejection_parameter_budget_bars import load_groups, Y_MINIMA
from pipeline_common import FIGURE, MODEL_COLORS, display_name


PANEL_TITLES = ('b/light 70%', 'b/light 85%', 'c/light 30%')
Y_TICK_STEPS = (50, 5, 10)
TEXT_COLOR = '#293744'
REFINER_COLORS = {
    'DNN-embed': MODEL_COLORS['DNN-embed'],
    'DNN-ori-pair': MODEL_COLORS['DNN-ori-pair'],
    'DNN-graph': MODEL_COLORS['DNN-graph'],
}
TRANSFORMER_STYLES = {
    0: {'facecolor': MODEL_COLORS['Transformer'], 'edgecolor': 'none'},
    2: {'facecolor': '#D8D8D8', 'edgecolor': '#858585'},
    3: {'facecolor': '#F1F1F1', 'edgecolor': '#636363', 'hatch': '///'},
}
BAR_WIDTH = .78


def space_value_labels(fig, panels):
    """Stagger close labels vertically while keeping them centered over their bars."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    pixels_per_point = renderer.points_to_pixels(1)
    gap = pixels_per_point * 1.5
    for labels in panels:
        measured = [(label, label.get_window_extent(renderer)) for label in labels]
        placed = []
        for label, box in sorted(measured, key=lambda item: item[1].y0):
            nearby = [other.y1 + gap for other in placed
                      if box.x0 < other.x1 + gap and box.x1 > other.x0 - gap]
            shift = max([box.y0, *nearby]) - box.y0
            label.set_position((0, label.get_position()[1] + shift / pixels_per_point))
            placed.append(box.translated(0, shift))


def draw(groups, *, landscape=False):
    if landscape:
        height, bottom, top, panel_space = 5.9, .103, .84, .35
        legend_rows = (.973, .922)
        legend_sizes = (9, 9)
        group_rule_y, group_label_y = -.20, -.238
        y_headroom = .30
        title_location = 'left'
        title_size = 11.5
        x_tick_size, y_tick_size = 10, 10.5
        group_size, value_size = 10, 9.5
    else:
        height, bottom, top, panel_space = 8.2, .087, .856, .30
        legend_rows = (.972, .925)
        legend_sizes = (12.5, 11)
        group_rule_y, group_label_y = -.135, -.162
        y_headroom = .22
        title_location = 'center'
        title_size = 15
        x_tick_size, y_tick_size = 11.5, 12.5
        group_size, value_size = 12, 10.5
    fig, axes = plt.subplots(3, 1, figsize=(7.2, height), sharex=True)
    fig.subplots_adjust(left=.113, right=.981, top=top, bottom=bottom, hspace=panel_space)
    fig.supylabel('Light-jet rejection', x=.036, y=(bottom + top) / 2, fontsize=title_size)

    refiners = [Patch(facecolor=color, label=f'{display_name(name)} (75/25)')
                for name, color in REFINER_COLORS.items()]
    controls = [
        Patch(**TRANSFORMER_STYLES[0], label='122k Transformer'),
        Patch(**TRANSFORMER_STYLES[2], label='Wider Transformer (100/0)'),
        Patch(**TRANSFORMER_STYLES[3], label='Enhanced jet head (100/0)'),
    ]
    for handles, y, fontsize in zip((refiners, controls), legend_rows, legend_sizes, strict=True):
        fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.5, y),
                   ncols=len(handles), frameon=False, fontsize=fontsize, columnspacing=1.15,
                   handlelength=1.55, handletextpad=.55, borderpad=0, borderaxespad=0)

    panels = []
    for index, (ax, title, lower, tick_step) in enumerate(
        zip(axes, PANEL_TITLES, Y_MINIMA, Y_TICK_STEPS, strict=True)
    ):
        positions, ticks, bounds = [], [], []
        labels = []
        start = 0
        for name, bars in groups:
            spacing = 1.18 if name == '122k baseline' else 1
            for offset, (tick, kind, values) in enumerate(bars):
                x = start + offset * spacing
                average, sd = values[index]
                style = ({'facecolor': REFINER_COLORS[name], 'edgecolor': 'none'}
                         if kind == 1 else TRANSFORMER_STYLES[kind])
                ax.bar(x, average, width=BAR_WIDTH, linewidth=.75, yerr=sd, capsize=2.4, **style,
                       error_kw={'ecolor': TEXT_COLOR, 'elinewidth': .85, 'capthick': .85})
                labels.append(ax.annotate(f'{average:.2f}', (x, average + sd), xytext=(0, 3),
                                          textcoords='offset points', ha='center', va='bottom',
                                          fontsize=value_size))
                positions.append(x)
                ticks.append(tick)
                bounds.extend((average - sd, average + sd))

            end = start + (len(bars) - 1) * spacing
            if ax is axes[-1]:
                ax.plot((start - BAR_WIDTH / 2, end + BAR_WIDTH / 2), (group_rule_y, group_rule_y),
                        transform=ax.get_xaxis_transform(), clip_on=False, color='#C5CDD4', lw=.6)
                ax.text((start + end) / 2, group_label_y, display_name(name), ha='center', va='top',
                        fontsize=group_size, transform=ax.get_xaxis_transform())
            start = end + 1.95

        if min(bounds) < lower:
            raise ValueError(f'Lower y-limit clips an error bar for {title}')
        upper = max(bounds)
        ax.set_ylim(lower, upper + (upper - lower) * y_headroom)
        ax.set_title(title, loc=title_location, fontsize=title_size, pad=7)
        ax.tick_params(axis='x', labelsize=x_tick_size, length=0, pad=5)
        ax.tick_params(axis='y', labelsize=y_tick_size, length=3, width=.7)
        ax.yaxis.set_major_locator(MultipleLocator(tick_step))
        ax.grid(axis='y', color='#E5E9ED', linewidth=.5)
        ax.set_axisbelow(True)
        if ax is axes[-1]:
            ax.set_xlim(-.76, positions[-1] + .76)
            ax.set_xticks(positions, ticks)
        panels.append(labels)

    space_value_labels(fig, panels)
    return fig


def render(output_dir=FIGURE / 'refactor', *, landscape=False):
    output_dir.mkdir(parents=True, exist_ok=True)
    name = 'light_rejection_capacity_comparison' if landscape else Path(__file__).stem
    stem = output_dir / name
    with plt.rc_context({'font.family': 'DejaVu Sans', 'text.color': TEXT_COLOR,
                         'axes.labelcolor': TEXT_COLOR, 'axes.spines.top': False,
                         'axes.spines.right': False, 'savefig.facecolor': 'white',
                         'pdf.fonttype': 42, 'hatch.linewidth': .65}):
        fig = draw(load_groups(), landscape=landscape)
        try:
            fig.savefig(stem.with_suffix('.pdf'))
            fig.savefig(stem.with_suffix('.png'), dpi=300)
        finally:
            plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--landscape', action='store_true', help='Export an additional wide version.')
    render(landscape=parser.parse_args().landscape)
