"""Rejection at fixed working points across disjoint training-data allocations."""

import argparse
import json
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D

from figure_style import (
    ALLOCATION_LABEL, FULL_TRAINING_REFERENCE_STYLE, MODEL_COLORS,
    GRID_STYLE, TEXT_COLOR, flavour_title, save_figure, style_allocation_series, style_line_legend,
)


DATASET_LINESTYLES = {1: "-", 3: "-", 5: ":"}

def draw(data):
    sizes = data["dataset_sizes_millions"]
    model_styles = {model["name"]: model for model in data["models"]}
    allocations = data["upstream_percent"]
    positions = np.arange(len(allocations), dtype=float)
    has_size_comparison = len(sizes) > 1

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "axes.unicode_minus": False,
        "text.color": TEXT_COLOR, "axes.labelcolor": TEXT_COLOR,
    })
    fig, axes = plt.subplots(2, 3, figsize=(20, 15))
    for ax, panel in zip(axes.flat, data["panels"], strict=True):
        for series in panel["series"]:
            model = series["model"]
            color, style = MODEL_COLORS[model], model_styles[model]
            x = positions + style["offset"]
            x[0] = 0
            bars = ax.errorbar(
                x, np.array(series["mean"], dtype=float),
                yerr=np.array(series["sample_sd"], dtype=float),
                color=color, ecolor=color, marker=style["marker"],
                linestyle=DATASET_LINESTYLES[series["dataset_size_millions"]],
                markerfacecolor="white" if model == "Transformer" else color,
                markersize=6, capsize=2, linewidth=2, elinewidth=1, zorder=3,
            )
            style_allocation_series(ax, bars, model)

        for reference in panel["full_training_references"]:
            color, dash = FULL_TRAINING_REFERENCE_STYLE
            ax.axhline(reference, color=color, linestyle=dash,
                       dash_capstyle="round", linewidth=2, alpha=0.90, zorder=2)

        ax.set_box_aspect(1)
        ax.set_title(flavour_title(panel["working_point"]), fontsize=28)
        percentages = range(0, 101, 20)
        ticks = [p // 5 for p in percentages]
        labels = [f"{100 - p}/{p}" for p in percentages]
        ax.set_xticks(ticks, labels, rotation=30, ha="center")
        ax.set_xticks([i for i in range(21) if i not in ticks], minor=True)
        ax.tick_params(axis="x", which="minor", length=2.5, labelbottom=False)
        ax.tick_params(axis="x", labelsize=21, pad=12)
        ax.tick_params(axis="y", labelsize=21)
        ax.set_xlim(-0.5, ticks[-1] + 0.5)
        ax.set_ylim(panel["y_limits"])
        ax.grid(axis="y", **GRID_STYLE)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)

    handles = {
        model: Line2D([], [], color=MODEL_COLORS[model], marker=style["marker"], linestyle="-",
                markerfacecolor="white" if model == "Transformer" else MODEL_COLORS[model],
                label=style["display_name"])
        for model, style in model_styles.items()
    }
    color, dash = FULL_TRAINING_REFERENCE_STYLE
    reference = Line2D([], [], color=color, linestyle=dash,
                       label="100/0 Transformer Reference")
    first_row = [handles["Transformer"], reference]
    second_row = [handle for model, handle in handles.items() if model != "Transformer"]
    if has_size_comparison:
        second_row.extend(
            Line2D([], [], color="#53616E", linestyle=DATASET_LINESTYLES[size],
                   label=f"{size}M")
            for size in sizes
        )

    for row, y in ((first_row, 0.99), (second_row, 0.95)):
        legend = fig.legend(handles=row, loc="upper center", bbox_to_anchor=(0.5, y),
                            ncols=len(row), frameon=False, fontsize=25, columnspacing=1.7)
        style_line_legend(legend)
    top = 0.85
    bottom = 0.15
    fig.subplots_adjust(left=0.08, right=0.98, top=top, bottom=bottom, wspace=0.25, hspace=0.35)
    axes[1, 1].set_xlabel(ALLOCATION_LABEL, fontsize=32, labelpad=20)
    fig.supylabel("Rejection", x=0.025, y=(top + bottom) / 2, fontsize=32)
    return fig


PLOTS_DIR = Path(__file__).resolve().parents[1]
FIGURES = {
    "data_allocation_3m": draw,
    "data_allocation_1m_5m": draw,
}


def render(name, output_dir):
    data_file = PLOTS_DIR / "data" / f"{name}.json"
    data = json.loads(data_file.read_text(encoding="utf-8"))
    with plt.rc_context(plt.rcParamsDefault):
        fig = FIGURES[name](data)
        return save_figure(fig, output_dir / f"{name}.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=PLOTS_DIR / "figure",
                        help="Directory for PNG and PDF files (default: plots/figure)")
    parser.add_argument("--figure", choices=FIGURES, help="Render one figure")
    args = parser.parse_args()
    plt.switch_backend("Agg")
    for name in ([args.figure] if args.figure else FIGURES):
        png = render(name, args.output_dir)
        print(png, png.with_suffix(".pdf"))


if __name__ == "__main__":
    main()
