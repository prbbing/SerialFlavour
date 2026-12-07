"""Shared renderer for the statistics updates and the fixed-100/0 reuse scan."""
import numpy as np

from figure_runtime import checked_input
from figures import overlay_3m_width_scan_six_working_points as original
from figures.overlay_3m_width_scan_training_reuse import ALLOCATIONS, KIND, RECIPES, WORKING_POINTS
from pipeline_common import (
    MAP, MODEL_COLORS, ORI_PAIR_104, PAIR_99, SEEDS, UPSTREAM_FIT_COLOR,
    WIDTH_REFERENCE_STYLE, read_json,
)


def prepare_disjoint_data(recipes, working_points):
    _, base_path = checked_input(original.FIGURE_ID, KIND)
    base = read_json(base_path)['payload']
    wp_keys = {key for key, _ in working_points}
    rows = [row for row in base['rows'] if row['working_point'] in wp_keys]
    disjoint = [row for row in rows if row['source_model'] in recipes]
    expected = {(a, wp, model) for a in ALLOCATIONS[1:] for wp in wp_keys for model in recipes}
    if (len(disjoint) != len(expected)
            or {(r['a_percent'], r['working_point'], r['source_model']) for r in disjoint} != expected):
        raise ValueError('The base figure is missing disjoint-B results for the selected models')
    return dict(
        upstream=[r for r in rows if r['source_model'] == 'Parallel'],
        fits=[r for r in base['fits'] if r['working_point'] in wp_keys],
        reference_lines=[r for r in base['reference_lines'] if r['working_point'] in wp_keys],
        disjoint=disjoint, reused=[], upstream_seeds=SEEDS,
        caption=(
            f'{len(working_points)} working points at 3M. Refiner means average downstream seeds within each '
            'upstream seed first. Error bars show sample SD across five upstream seeds. '
            'For 95/5 through 50/50, refiners use disjoint B training data. '
            'The original upstream scan, quadratic fits and 100/0 width '
            'references are shown. Refiner rejection values are taken directly from their evaluations.'
        )), [base_path]


def draw(data, recipes=RECIPES, working_points=WORKING_POINTS, *, marker_overrides=None,
         line_styles=None, model_labels=None, fixed_upstream_reuse=False,
         show_reuse_baseline=True):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11,
                         'text.color': '#293744', 'axes.labelcolor': '#293744'})
    single_row = len(working_points) == 3
    fig, axes = plt.subplots(1 if single_row else 2, 3, figsize=(18, 7.2 if single_row else 13.5))
    models = ('Parallel', *recipes)
    markers = dict(zip(('Parallel', *RECIPES), ('o', 's', '^', 'D')))
    offsets = dict(zip(('Parallel', *RECIPES), (-.32, -.18, .01, .20)))
    markers[ORI_PAIR_104] = 'D'
    offsets[ORI_PAIR_104] = .22
    markers[PAIR_99] = 'D'
    offsets[PAIR_99] = .22
    for model, (marker, offset) in (marker_overrides or {}).items():
        markers[model], offsets[model] = marker, offset
    line_styles = line_styles or {}
    labels = {**MAP, 'Parallel': 'Upstream Transformer', **(model_labels or {})}
    x = np.arange(len(ALLOCATIONS))

    def series(ax, rows, wp, model, *, reused=False):
        selected = [r for r in rows if r['working_point'] == wp and r['source_model'] == model]
        if not selected:
            return
        if reused and fixed_upstream_reuse:
            selected.sort(key=lambda row: row['reuse_percent'])
            x_percent = [row['reuse_percent'] for row in selected]
        else:
            selected.sort(key=lambda row: -row['a_percent'])
            x_percent = [100 - row['a_percent'] for row in selected]
        positions = np.array(x_percent) / 5 + offsets[model]
        if model != 'Parallel':
            positions += .045 if reused else -.045
        color = MODEL_COLORS[model]
        y = [row['mean'] for row in selected]
        sd = [row['sample_sd'] for row in selected]
        bars = ax.errorbar(positions, y, yerr=sd, color=color, marker=markers[model],
                           markerfacecolor='white' if reused or model == 'Parallel' else color,
                           linestyle='none', markersize=4.6, capsize=1.7, elinewidth=.7,
                           zorder=5 if reused else 4)
        for artist in (*bars[1], *bars[2]):
            artist.set_alpha(.26)
        start = int(reused and x_percent[0] == 0 and not fixed_upstream_reuse)
        ax.plot(positions[start:], y[start:], color=color,
                linestyle='--' if reused else line_styles.get(model, '-'),
                linewidth=1.45, zorder=3)

    fit_by_wp = {fit['working_point']: fit for fit in data['fits']}
    for ax, (wp, label) in zip(axes.flat, working_points):
        for reference in data['reference_lines']:
            if reference['working_point'] == wp:
                color, dash = WIDTH_REFERENCE_STYLE[reference['parameter_label']]
                ax.axhline(reference['mean'], color=color, linestyle=dash, linewidth=1.2, zorder=1)
        if wp in fit_by_wp:
            fit = fit_by_wp[wp]['curve']
            ax.plot([(100 - cell['a_percent']) / 5 + offsets['Parallel'] for cell in fit],
                    [cell['fitted_rejection'] for cell in fit], color=UPSTREAM_FIT_COLOR,
                    linewidth=1.8, alpha=.85, zorder=2)
        series(ax, data['upstream'], wp, 'Parallel')
        for model in recipes:
            series(ax, data['disjoint'], wp, model)
            series(ax, data['reused'], wp, model, reused=True)
        ax.set(title=label, ylabel='Rejection', xlim=(-.60, 10.56))
        if fixed_upstream_reuse and show_reuse_baseline:
            baseline = data['reuse_baseline'][wp]
            ax.errorbar(.12, baseline['mean'], yerr=baseline['sample_sd'], color='#454545',
                        marker='x', linestyle='none', markersize=5, capsize=1.7, elinewidth=.7,
                        zorder=5)
        ax.set_xlabel('Upstream/Downstream allocation')
        ax.set_xticks(x, [f'{a}/{100-a}' for a in ALLOCATIONS], rotation=45, ha='right', fontsize=8.5)
        ax.set_axisbelow(True)
        ax.grid(axis='y', color='#E5E9ED', linewidth=.8)
        ax.spines[['top', 'right']].set_visible(False)
        ax.set_box_aspect(1)

    model_handles = [
        Line2D([], [], color=MODEL_COLORS[model], marker=markers[model],
               markerfacecolor='white' if model == 'Parallel' else MODEL_COLORS[model],
               linestyle=line_styles.get(model, '-'), label=labels[model])
        for model in models
    ]
    if fit_by_wp:
        model_handles.append(Line2D([], [], color=UPSTREAM_FIT_COLOR, label='Upstream quadratic fit'))
    protocol_handles = [Line2D([], [], color='#454545', marker='o', label='Disjoint downstream training data')]
    if data['reused']:
        reuse_label = 'Reused upstream training data'
        if fixed_upstream_reuse:
            reuse_label = 'Reused 100/0 Transformer training data'
        elif any(row['a_percent'] == 100 for row in data['reused']):
            reuse_label += ' (25% of upstream training data at 100/0)'
        protocol_handles.append(Line2D([], [], color='#454545', marker='o', markerfacecolor='white',
                                       linestyle='--', label=reuse_label))
    if fixed_upstream_reuse and show_reuse_baseline:
        protocol_handles.append(Line2D([], [], color='#454545', marker='x', linestyle='none',
                                       label='0% reuse baseline'))
    width_handles = [
        Line2D([], [], color=color, linestyle=dash, label=f'100/0 {width}')
        for width, (color, dash) in WIDTH_REFERENCE_STYLE.items()
    ]
    legend_heights = (.996, .944, .892) if single_row else (.996, .963, .930)
    for handles, y in zip((model_handles, protocol_handles, width_handles), legend_heights):
        fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.5, y), ncol=len(handles),
                   frameon=False, columnspacing=1.8, handlelength=2.6)
    fig.subplots_adjust(left=.055, right=.985, top=.820 if single_row else .874,
                        bottom=.15 if single_row else .08, wspace=.24, hspace=.35)
    return fig, {'dpi': 300}
