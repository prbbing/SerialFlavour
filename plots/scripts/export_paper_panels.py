"""Export vector panels and one complete legend PDF per paper figure."""

import argparse
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.figure import Figure

from figure_runtime import checked_input
from pipeline_common import FIGURE, PREPARED, figure_filename, read_json, sha
from refactor import discriminant_vs_vertices_3m_75_25_with_pair_and_jet_fractions as vertices
from refactor import overlay_3m_width_scan_122k_only as overlay
from refactor import rejection_3m_75_25_four_refiners_light as rejection
from refactor import rejection_aux_weights_ori_ver as loss_grid
from refactor import wp_rejection_1m_5m_6wp as overlay_1m_5m
from refactor import wp_rejection_3m_width_scan_3wp_light_ori_pair_graph as graph
from refactor import wp_rejection_3m_width_scan_3wp_light_training_reuse_100_0_10pct as reuse


@dataclass(frozen=True)
class PaperFigure:
    stem: str
    data_id: str
    kind: str
    draw: Callable[[dict, str], tuple[Figure, dict]]
    panels: tuple[str, ...]
    axes_layout: str = 'single'


def working_point_names(working_points):
    return tuple(key for key, _ in working_points)


def draw_vertices(data, figure_name):
    fig, options = vertices.draw(data, figure_name)
    # Restore the shared labels on both sides for standalone panels.
    for index, (left, right) in enumerate(zip(fig.axes[:6], fig.axes[6:], strict=True)):
        if index % 2:
            direction = '+' if index // 2 == 1 else '-'
            left.set_ylabel(rf'Mean favourable change (${direction}\Delta D_c$)')
        right.set_ylabel('Jet fraction within flavour')
    return fig, options


def draw_rejection(data, _figure_name, *, light_only):
    fig, options = rejection.draw(data, light_only=light_only)
    for axes in (fig.axes[::2], fig.axes[1::2]):
        reference, *remaining = axes
        for axis in remaining:
            axis.set_ylabel(reference.get_ylabel(), fontsize=reference.yaxis.label.get_fontsize())
    return fig, options


# Match the figures distributed under plots/figure/refactor by stem.
PAPER_FIGURES = (
    PaperFigure(
        'wp_rejection_3m_width_scan_6wp', overlay.original.FIGURE_ID + '_with_pair_99',
        overlay.original.KIND, overlay.draw, working_point_names(overlay.original.WORKING_POINTS),
    ),
    PaperFigure(
        'rejection_3m_75_25_four_refiners_1x4', rejection.rejection.FIGURE_ID, rejection.KIND,
        partial(draw_rejection, light_only=False), ('b_c', 'b_light', 'c_b', 'c_light'), 'stacked',
    ),
    PaperFigure(
        'rejection_3m_75_25_four_refiners_light', rejection.rejection.FIGURE_ID, rejection.KIND,
        partial(draw_rejection, light_only=True), ('b_light', 'c_light'), 'stacked',
    ),
    PaperFigure(
        'rejection_aux_weights_ori_ver', loss_grid.original.FIGURE_ID, loss_grid.original.KIND,
        loss_grid.draw, working_point_names(reuse.original.WORKING_POINTS),
    ),
    PaperFigure(
        'wp_rejection_3m_width_scan_3wp_light_training_reuse_100_0_10pct',
        reuse.original.FIGURE_ID, reuse.original.KIND, reuse.draw,
        working_point_names(reuse.original.WORKING_POINTS),
    ),
    PaperFigure(
        'discriminant_vs_vertices_3m_75_25_with_jet_fractions',
        vertices.original.FIGURE_ID, vertices.original.KIND, draw_vertices,
        tuple(f'{flavour}_jets_D{tag}' for flavour in ('b', 'c', 'light') for tag in ('b', 'c')),
        'twinned',
    ),
    PaperFigure(
        'wp_rejection_3m_width_scan_3wp_light_ori_pair_graph', graph.SOURCE_FIGURE_ID,
        graph.original.KIND, graph.draw, working_point_names(graph.WORKING_POINTS),
    ),
    PaperFigure(
        'wp_rejection_1m_5m_6wp', overlay_1m_5m.original.FIGURE_ID + '_with_pair_99',
        overlay_1m_5m.original.KIND, overlay_1m_5m.draw,
        working_point_names(overlay_1m_5m.original.ALL_WORKING_POINTS),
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

    fig, _ = spec.draw(envelope['payload'], entry['output'])
    try:
        panels = list(zip(spec.panels, panel_axes(fig, spec), strict=True))
        if not fig.legends:
            raise ValueError(f'{spec.stem}: missing figure legend')
        if any(ax.get_legend() for ax in fig.axes):
            raise ValueError(f'{spec.stem}: unexpected axes-level legend')

        # Finalize the layout while every artist is visible, then isolate each
        # group of live Matplotlib artists before writing it to the PDF backend.
        fig.canvas.draw()
        fig.set_layout_engine('none')
        for legend in fig.legends:
            # Follow the figure transform when the PDF backend adjusts the page bounds.
            anchor = legend.get_bbox_to_anchor().transformed(fig.transFigure.inverted())
            legend.set_bbox_to_anchor(anchor, transform=fig.transFigure)
        folder = output_dir / spec.stem
        folder.mkdir(parents=True, exist_ok=True)
        for name, artists in [*panels, ('legend', tuple(fig.legends))]:
            for artist in (*fig.axes, *fig.legends):
                artist.set_visible(artist in artists)
            # Matplotlib's tight bounding box underestimates the rotated math labels.
            padding = .18 if spec.axes_layout == 'twinned' and name != 'legend' else .06
            with plt.rc_context({'pdf.fonttype': 42}):
                fig.savefig(folder / f'{name}.pdf', bbox_inches='tight', pad_inches=padding)
    finally:
        plt.close(fig)

    return len(panels)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=PREPARED)
    parser.add_argument('--output-dir', type=Path, default=FIGURE / 'paper_panels')
    parser.add_argument('--figure', action='append', choices=[spec.stem for spec in PAPER_FIGURES],
                        help='Export only this paper asset stem. May be repeated.')
    args = parser.parse_args()
    for spec in PAPER_FIGURES:
        if not args.figure or spec.stem in args.figure:
            panels = export_figure(spec, args.data_dir, args.output_dir)
            print(f'{spec.stem}: {panels} panels and one legend', flush=True)


if __name__ == '__main__':
    main()
