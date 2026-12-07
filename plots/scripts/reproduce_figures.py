"""Rebuild the figures distributed with SerialFlavour from the prepared data."""

import argparse
from importlib import import_module
from pathlib import Path
import shutil
import subprocess
import sys

from pipeline_common import FIGURE, PREPARED, read_json, sha


SCRIPTS = Path(__file__).resolve().parent
STATS = 'statistics_update'
REUSE = 'wp_rejection_3m_width_scan_3wp_light_training_reuse'

# Each entry keeps the published filename beside the CLI that reads its data.
PLOT_ONLY = {
    'discriminant_vs_vertices_3m_75_25.png': 'discriminant_vs_vertices_with_graph_107',
    'discriminant_vs_vertices_3m_75_25_with_pair_99.png': 'discriminant_vs_vertices_with_pair_99',
    'discriminant_vs_vertices_3m_75_25_with_pair_and_jet_fractions.png':
        'discriminant_vs_vertices_with_pair_and_jet_fractions',
    'rejection_3m_75_25_four_refiners_with_pair_99.png': 'rejection_3m_own_f1_f2_f3_with_pair_99',
    'rejection_aux_weights_ori_ver_with_ori_pair_104.png': 'upstream_f3_sorted_with_ori_pair_104',
    'wp_rejection_1m_5m_6wp_with_pair_99.png': 'overlay_1m_5m_six_working_points_with_pair_99',
    'wp_rejection_3m_width_scan_6wp_with_pair_99.png': 'overlay_3m_width_scan_six_working_points_with_pair_99',
    'wp_rejection_3m_width_scan_6wp_with_pair_99_and_graph_107.png':
        'overlay_3m_width_scan_six_working_points_with_graph_107',
    f'{REUSE}_100_0.png': 'overlay_3m_width_scan_training_reuse_light_100_0',
    f'{REUSE}_100_0_with_graph_107.png': 'overlay_3m_width_scan_training_reuse_light_100_0_with_graph_107',
    f'{REUSE}_100_0_full_range_with_graph_107.png': 'overlay_3m_width_scan_training_reuse_light_full_range',
    f'{REUSE}_100_0_full_range_ori_pair_10pct.png': 'overlay_3m_width_scan_training_reuse_light_ori_pair_10pct',
    f'{REUSE}_embed_ori_ver_with_ori_pair_104.png': 'overlay_3m_width_scan_training_reuse_light_with_ori_pair_104',
    f'{REUSE}_embed_ori_ver_with_pair_99.png': 'overlay_3m_width_scan_training_reuse_light_with_pair_99',
}

REFACTORED = (
    ('discriminant_vs_vertices_3m_75_25_with_jet_fractions',
     'discriminant_vs_vertices_3m_75_25_with_pair_and_jet_fractions', {}),
    ('light_rejection_3m_parameter_budget_bars', 'light_rejection_3m_parameter_budget_bars', {}),
    ('light_rejection_capacity_comparison', 'light_rejection_3m_parameter_budget_bars', {'landscape': True}),
    ('rejection_3m_75_25_four_refiners_light', 'rejection_3m_75_25_four_refiners_light', {}),
    ('rejection_3m_75_25_four_refiners_1x4', 'rejection_3m_75_25_four_refiners_light', {'light_only': False}),
    ('rejection_aux_weights_ori_ver', 'rejection_aux_weights_ori_ver', {}),
    ('wp_rejection_1m_5m_6wp', 'wp_rejection_1m_5m_6wp', {}),
    ('wp_rejection_3m_width_scan_6wp', 'overlay_3m_width_scan_122k_only', {}),
    ('wp_rejection_3m_width_scan_3wp_light_ori_pair_graph', 'wp_rejection_3m_width_scan_3wp_light_ori_pair_graph', {}),
    (f'{REUSE}_100_0_10pct', f'{REUSE}_100_0_10pct', {}),
    ('wp_rejection_3m_width_scan_6wp_training_reuse_100_0_10pct',
     'wp_rejection_3m_width_scan_6wp_training_reuse_100_0_10pct', {}),
    ('wp_rejection_3m_width_scan_6wp_training_reuse_100_0_10pct_with_embed',
     'wp_rejection_3m_width_scan_6wp_training_reuse_100_0_10pct', {'include_embed': True}),
)


def check_inputs():
    entries = read_json(PREPARED / 'catalog.json')['figures']
    for entry in entries:
        path = PREPARED / entry['data_file']
        if sha(path) != entry['sha256']:
            raise ValueError(f'Prepared data do not match the catalog: {path}')
    print(f'Verified {len(entries)} catalogued figure inputs.', flush=True)


def run_plot(script, output_dir, *args):
    subprocess.run([sys.executable, '-B', str(SCRIPTS / script), *args,
                    '--output-dir', str(output_dir)], check=True)


def render_split_reuse(output_dir):
    from figure_runtime import render_one
    from figures.overlay_3m_width_scan_training_reuse_light import (
        FIGURE_ID, KIND, SELECTED_RECIPES, WORKING_POINTS, draw,
    )

    def legacy_labels(data):
        figure, options = draw(data, recipes=SELECTED_RECIPES, working_points=WORKING_POINTS)
        labels = {
            'Disjoint downstream training data': 'Disjoint B training data',
            'Reused upstream training data': 'Reused A training data',
        }
        for legend in figure.legends:
            for text in legend.get_texts():
                if text.get_text() in labels:
                    text.set_text(labels[text.get_text()])
        for axis in figure.axes:
            axis.set_xlabel('A/B data allocation (%)')
        return figure, options

    render_one(FIGURE_ID, KIND, legacy_labels, output_dir=output_dir,
               filename=f'{REUSE}_split_upstream.png')


def render(output_dir, *, render_pipeline=False):
    import matplotlib

    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    from export_paper_panels import PAPER_FIGURES, export_figure
    from refactor import (
        rejection_3m_75_25_four_refiners_light as rejection,
        wp_rejection_3m_width_scan_3wp_light_training_reuse_100_0_full_scan as reuse,
        wp_rejection_3m_width_scan_6wp_100_0_to_5_95 as allocations,
    )

    for filename, module in PLOT_ONLY.items():
        run_plot(f'{STATS}/{module}.py', output_dir, '--plot-only')
        if not (output_dir / filename).is_file():
            raise RuntimeError(f'{module} did not write {filename}')
    run_plot('figures/upstream_f3_sorted.py', output_dir, '--plot-only')
    render_split_reuse(output_dir)
    run_plot('figures/light_rejection_parameter_budget_bars.py', output_dir)
    rejection.render(output_dir, light_only=False, stem='serialflavour-rejection-1x4', pdf=False)
    reuse.render(output_dir)
    reuse.render(output_dir, step=10, stem=f'{REUSE}_100_0_full_scan_10pct')
    allocations.render(output_dir)
    allocations.render(output_dir, step=10, stem='wp_rejection_3m_width_scan_6wp_100_0_to_10_90_10pct')

    for stem, module, options in REFACTORED:
        with plt.rc_context():
            import_module(f'refactor.{module}').render(output_dir / 'refactor', **options)
        for extension in ('png', 'pdf'):
            if not (output_dir / 'refactor' / f'{stem}.{extension}').is_file():
                raise RuntimeError(f'{module} did not write {stem}.{extension}')
    for figure in PAPER_FIGURES:
        with plt.rc_context():
            export_figure(figure, PREPARED, output_dir / 'paper_panels')

    pipeline = f'{STATS}/pipeline_with_pair_statistics.py'
    if render_pipeline:
        run_plot(pipeline, output_dir)
    else:
        shutil.copy2(FIGURE / 'pipeline.png', output_dir / 'pipeline.png')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--check', action='store_true', help='Verify the catalogued input checksums.')
    mode.add_argument('--output-dir', type=Path, help='Write figures to a separate directory.')
    parser.add_argument('--render-pipeline', action='store_true', help='Rasterize the vector schematic using PyMuPDF.')
    args = parser.parse_args()
    check_inputs()
    if args.check:
        return
    directory = args.output_dir.resolve()
    for source in (FIGURE.resolve(), PREPARED.parent.resolve()):
        if directory.is_relative_to(source) or source.is_relative_to(directory):
            parser.error('Select an output directory separate from plots/figure and plots/data.')
    directory.mkdir(parents=True, exist_ok=True)
    render(directory, render_pipeline=args.render_pipeline)

    expected = {p.relative_to(FIGURE) for p in FIGURE.rglob('*') if p.suffix in ('.png', '.pdf')}
    missing = sorted(str(p) for p in expected if not (directory / p).is_file())
    if missing:
        raise RuntimeError(f'Figures missing from reproduction output: {missing}')
    print(f'Produced all {len(expected)} published figure files in {directory}', flush=True)


if __name__ == '__main__':
    main()
