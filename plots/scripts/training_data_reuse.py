"""Compare disjoint downstream training with reuse of events from a 100/0 Transformer."""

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


# Offsets in 5-percentage-point steps. Centre the three protocols on each tick.
PROTOCOL_OFFSETS = {"upstream": -0.10, "disjoint": 0.00, "reuse": 0.10}


def reuse_positions(percent, protocol):
    percent = np.asarray(percent, dtype=float)
    interior = (percent > 0) & (percent < 100)
    return percent / 5 + interior * PROTOCOL_OFFSETS[protocol]


SIZE_LINES = {1: "-", 5: ":"}
REFERENCE_STYLE = dict(color=FULL_TRAINING_REFERENCE_STYLE[0], linestyle=FULL_TRAINING_REFERENCE_STYLE[1],
                       linewidth=2, dash_capstyle="round", alpha=0.90)


def make_figure():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "axes.unicode_minus": False,
        "text.color": TEXT_COLOR, "axes.labelcolor": TEXT_COLOR,
    })
    fig, axes = plt.subplots(2, 3, figsize=(20, 15))
    top = 0.85
    bottom = 0.15
    fig.subplots_adjust(left=0.08, right=0.98, top=top, bottom=bottom, wspace=0.25, hspace=0.35)
    axes[1, 1].set_xlabel(ALLOCATION_LABEL, fontsize=32, labelpad=20)
    fig.supylabel("Rejection", x=0.025, y=(top + bottom) / 2, fontsize=32)
    return fig, axes


def format_panel(ax, title):
    ax.set_box_aspect(1)
    ax.set_xlim(-0.60, 20.56)
    ax.set_title(flavour_title(title), fontsize=28)
    percentages = range(0, 101, 20)
    ticks = [p / 5 for p in percentages]
    labels = [f"{100 - p}/{p}" for p in percentages]
    ax.set_xticks(ticks, labels, rotation=30, ha="center")
    ax.set_xticks([p / 5 for p in range(0, 101, 5) if p % 20], minor=True)
    ax.tick_params(axis="x", which="minor", length=2.5, labelbottom=False)
    ax.tick_params(axis="x", labelsize=21, pad=12)
    ax.tick_params(axis="y", labelsize=21)
    ax.grid(axis="y", **GRID_STYLE)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


def add_legend(fig, sizes=()):
    # For multiple datasets, line styles encode dataset size and markers encode reuse.
    first_row = [
        Line2D([], [], color=MODEL_COLORS["Transformer"], marker="o", markerfacecolor="white",
               linestyle="-", label="Upstream Transformer"),
        Line2D([], [], label="100/0 Transformer Reference", **REFERENCE_STYLE),
    ]
    color = MODEL_COLORS["DNN-ori-pair"]
    second_row = [
        Line2D([], [], color=color, marker="^", linestyle="-", label="DNN-ori-pair (disjoint)"),
        Line2D([], [], color=color, marker="^", markerfacecolor="white",
               linestyle="-" if sizes else "--",
               label="DNN-ori-pair (reuse)"),
    ]
    second_row.extend(
        Line2D([], [], color="#53616E", linestyle=SIZE_LINES[size], label=f"{size}M")
        for size in sizes
    )
    for row, y in ((first_row, 0.99), (second_row, 0.95)):
        legend = fig.legend(handles=row, loc="upper center", bbox_to_anchor=(0.5, y),
                            ncols=len(row), frameon=False, fontsize=25, columnspacing=1.7)
        style_line_legend(legend)


def draw(data):
    fig, axes = make_figure()
    for ax, panel in zip(axes.flat, data["panels"], strict=True):
        ax.axhline(panel["full_training_reference"], zorder=1, **REFERENCE_STYLE)
        for series in panel["series"]:
            model, protocol = series["model"], series["training_data"]
            reused = protocol == "reused"
            marker = "o" if protocol == "upstream" else "^"
            color = MODEL_COLORS[model]
            x = reuse_positions(series["downstream_percent"], "reuse" if reused else protocol)
            y = series["mean"]
            bars = ax.errorbar(
                x, y, yerr=series["sample_sd"], color=color, marker=marker,
                markerfacecolor="white" if reused or protocol == "upstream" else color,
                linestyle="none",
                markersize=8, capsize=2, linewidth=2, elinewidth=1, zorder=3,
            )
            style_allocation_series(ax, bars, model)
            ax.plot(x, y, color=color, linestyle="--" if reused else "-", linewidth=2, zorder=3)

        format_panel(ax, panel["working_point"])
        ax.set_ylim(panel["y_limits"])

    add_legend(fig)
    return fig


def draw_sizes(data):
    """Compare reuse and disjoint training for the two appendix datasets."""
    fig, axes = make_figure()
    panels, sizes = data["panels"], data["dataset_sizes_millions"]
    transformer, refiner = MODEL_COLORS["Transformer"], MODEL_COLORS["DNN-ori-pair"]
    for ax, panel in zip(axes.flat, panels, strict=True):
        for row in panel["series"]:
            reuse = row["protocol"] == "reuse"
            upstream = row["protocol"] == "upstream"
            color = transformer if upstream else refiner
            if reuse:
                ax.axhline(row["transformer_mean"], zorder=1, **REFERENCE_STYLE)
            x = reuse_positions(row["percent"], row["protocol"])
            bars = ax.errorbar(
                x,
                row["mean"],
                yerr=row["sample_sd"],
                color=color,
                marker="o" if upstream else "^",
                mfc="white" if reuse or upstream else color,
                ls=SIZE_LINES[row["size_m"]],
                markersize=8, capsize=2, linewidth=2, elinewidth=1, zorder=3,
            )
            style_allocation_series(ax, bars, row["model"])
        format_panel(ax, panel["working_point"])

    add_legend(fig, sizes)
    return fig


PLOTS_DIR = Path(__file__).resolve().parents[1]
FIGURES = {
    "training_data_reuse": draw,
    "training_data_reuse_1m_5m": draw_sizes,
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
