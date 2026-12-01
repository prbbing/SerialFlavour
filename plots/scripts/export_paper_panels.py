"""Redraw the six result figures in the paper as individual vector PDFs."""

import argparse
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
import sys

import matplotlib

matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.figure import Figure

from figure_runtime import checked_input
from figures import overlay_1m_5m_six_working_points as overlay_1m_5m
from figures import overlay_3m_width_scan_six_working_points as overlay_3m
from figures import rejection_3m_own_f1_f2_f3, upstream_f3_sorted
from paper_style import publication_style
from pipeline_common import FIGURE, PREPARED, figure_filename, read_json, sha

sys.path.insert(0, str(Path(__file__).resolve().parent / 'statistics_update'))
import discriminant_vs_vertices_with_pair_and_jet_fractions as vertices
import overlay_3m_width_scan_training_reuse_light_ori_pair_10pct as reuse
import rejection_3m_own_f1_f2_f3_with_pair_99 as rejection


@dataclass(frozen=True)
class PaperFigure:
    stem: str
    data_id: str
    kind: str
    draw: Callable[[dict], tuple[Figure, dict]]
    panels: tuple[str, ...]
    legends: tuple[str, ...]
    axes_layout: str = 'single'


def working_point_names(working_points):
    return tuple(key for key, _ in working_points)


def draw_vertices(data):
    fig, options = vertices.draw(data)
    # Restore the shared labels on both sides for standalone panels.
    for index, (left, right) in enumerate(zip(fig.axes[:6], fig.axes[6:], strict=True)):
        if index % 2:
            direction = '+' if index // 2 == 1 else '-'
            left.set_ylabel(rf'Mean favourable change (${direction}\Delta D_c$)')
        right.set_ylabel('Jet fraction within flavour')
    return fig, options


# The names in main.tex and its included sections are stable paper asset names.
# The source IDs below select the numerical versions actually shown in those PNGs.
PAPER_FIGURES = (
    PaperFigure(
        'wp_rejection_3m_width_scan_6wp', overlay_3m.FIGURE_ID + '_with_pair_99',
        overlay_3m.KIND, overlay_3m.draw, working_point_names(overlay_3m.WORKING_POINTS),
        ('legend_models', 'legend_transformer_widths'),
    ),
    PaperFigure(
        'serialflavour-rejection-1x4', rejection.FIGURE_ID, rejection_3m_own_f1_f2_f3.KIND,
        rejection.draw, ('b_c', 'b_light', 'c_b', 'c_light'), ('legend_models',), 'stacked',
    ),
    PaperFigure(
        'rejection_aux_weights_ori_ver', upstream_f3_sorted.FIGURE_ID, upstream_f3_sorted.KIND,
        upstream_f3_sorted.draw, working_point_names(reuse.WORKING_POINTS), ('legend_series',),
    ),
    PaperFigure(
        'wp_rejection_3m_width_scan_3wp_light_training_reuse_100_0_10pct',
        reuse.FIGURE_ID, reuse.KIND, reuse.draw, working_point_names(reuse.WORKING_POINTS),
        ('legend_models', 'legend_training_protocols', 'legend_transformer_widths'),
    ),
    PaperFigure(
        'discriminant_vs_vertices_3m_75_25_with_pair_and_jet_fractions',
        vertices.FIGURE_ID, vertices.KIND, draw_vertices,
        tuple(f'{flavour}_jets_D{tag}' for flavour in ('b', 'c', 'light') for tag in ('b', 'c')),
        ('legend_models',), 'twinned',
    ),
    PaperFigure(
        'wp_rejection_1m_5m_6wp', overlay_1m_5m.FIGURE_ID + '_with_pair_99',
        overlay_1m_5m.KIND, overlay_1m_5m.draw,
        working_point_names(overlay_1m_5m.ALL_WORKING_POINTS), ('legend_models', 'legend_data_sizes'),
    ),
)


def panel_axes(fig, spec):
    count = len(spec.panels)
    expected = count if spec.axes_layout == 'single' else 2 * count
    if len(fig.axes) != expected:
        raise ValueError(f'{spec.stem}: expected {expected} axes, got {len(fig.axes)}')
    if spec.axes_layout == 'stacked':
        return zip(fig.axes[::2], fig.axes[1::2], strict=True)
    if spec.axes_layout == 'twinned':
        return zip(fig.axes[:count], fig.axes[count:], strict=True)
    return ((ax,) for ax in fig.axes)


def export_figure(spec, data_dir, output_dir):
    entry, source = checked_input(spec.data_id, spec.kind, data_dir)
    if sha(source) != entry['sha256']:
        raise ValueError(f'Prepared data do not match the catalog: {source}')
    envelope = read_json(source)
    if (envelope['schema_version'], envelope['kind'], envelope['figure']) != (
        1, spec.kind, figure_filename(spec.data_id)
    ):
        raise ValueError(f'Unexpected prepared data metadata: {source}')

    plt.rcdefaults()
    plt.rcParams['pdf.fonttype'] = 42
    fig, _ = spec.draw(envelope['payload'])
    try:
        publication_style(fig, entry['output'])
        panels = list(zip(spec.panels, panel_axes(fig, spec), strict=True))
        legends = list(zip(spec.legends, fig.legends, strict=True))
        if any(ax.get_legend() for ax in fig.axes):
            raise ValueError(f'{spec.stem}: unexpected axes-level legend')

        # Finalize the layout while every artist is visible, then isolate each
        # group of live Matplotlib artists before writing it to the PDF backend.
        fig.canvas.draw()
        fig.set_layout_engine('none')
        for _, legend in legends:
            # Follow the figure transform when the PDF backend adjusts the page bounds.
            anchor = legend.get_bbox_to_anchor().transformed(fig.transFigure.inverted())
            legend.set_bbox_to_anchor(anchor, transform=fig.transFigure)
        folder = output_dir / spec.stem
        folder.mkdir(parents=True, exist_ok=True)
        for name, artists in [*panels, *((name, (legend,)) for name, legend in legends)]:
            for artist in (*fig.axes, *fig.legends):
                artist.set_visible(artist in artists)
            fig.savefig(folder / f'{name}.pdf', bbox_inches='tight', pad_inches=.06)
    finally:
        plt.close(fig)

    return len(panels), len(legends)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=PREPARED)
    parser.add_argument('--output-dir', type=Path, default=FIGURE / 'paper_panels')
    parser.add_argument('--figure', action='append', choices=[spec.stem for spec in PAPER_FIGURES],
                        help='Export only this paper asset stem. May be repeated.')
    args = parser.parse_args()
    for spec in PAPER_FIGURES:
        if not args.figure or spec.stem in args.figure:
            panels, legends = export_figure(spec, args.data_dir, args.output_dir)
            print(f'{spec.stem}: {panels} panels and {legends} legends', flush=True)


if __name__ == '__main__':
    main()
