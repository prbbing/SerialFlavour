"""Compare disjoint downstream training with reuse of events from a 100/0 Transformer."""

import argparse
import json
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D

from figure_style import (
    ALLOCATION_LABEL, FULL_TRAINING_REFERENCE_STYLE, MODEL_COLORS,
    GRID_STYLE, SCAN_ERRORBAR_ALPHA, TEXT_COLOR, save_figure,
)


MODEL_MARKERS = {
    "Transformer": ("o", -0.32),
    "DNN-ori-pair": ("^", 0.01),
}


SIZE_LINES = {1: "-", 5: ":"}
REFERENCE_STYLE = dict(color=FULL_TRAINING_REFERENCE_STYLE[0], linestyle=FULL_TRAINING_REFERENCE_STYLE[1],
                       linewidth=1.4, dash_capstyle="round", alpha=0.90)


def make_figure():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "axes.unicode_minus": False,
        "text.color": TEXT_COLOR, "axes.labelcolor": TEXT_COLOR,
    })
    fig, axes = plt.subplots(2, 3, figsize=(20, 15))
    top = 0.85
    bottom = 0.15
    fig.subplots_adjust(left=0.08, right=0.98, top=top, bottom=bottom, wspace=0.25, hspace=0.35)
    axes[1, 1].set_xlabel(ALLOCATION_LABEL, fontsize=28, labelpad=20)
    fig.supylabel("Rejection", x=0.025, y=(top + bottom) / 2, fontsize=28)
    return fig, axes


def format_panel(ax, title, *, percent_per_unit):
    ax.set_box_aspect(1)
    ax.set_title(title, fontsize=28)
    percentages = range(0, 101, 20)
    ticks = [p / percent_per_unit for p in percentages]
    labels = [f"{100 - p}/{p}" for p in percentages]
    ax.set_xticks(ticks, labels, rotation=30, ha="center")
    ax.set_xticks([p / percent_per_unit for p in range(0, 101, 5) if p % 20], minor=True)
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
        Line2D([], [], color="#53616E", linestyle=SIZE_LINES[size], linewidth=2, label=f"{size}M")
        for size in sizes
    )
    for row, y in ((first_row, 0.99), (second_row, 0.95)):
        fig.legend(handles=row, loc="upper center", bbox_to_anchor=(0.5, y),
                   ncols=len(row), frameon=False, fontsize=25, columnspacing=1.7)


def draw(data):
    fig, axes = make_figure()
    for ax, panel in zip(axes.flat, data["panels"], strict=True):
        ax.axhline(panel["full_training_reference"], zorder=1, **REFERENCE_STYLE)
        for series in panel["series"]:
            model, protocol = series["model"], series["training_data"]
            reused = protocol == "reused"
            marker, offset = MODEL_MARKERS[model]
            color = MODEL_COLORS[model]
            x = np.array(series["downstream_percent"]) / 5 + offset
            if protocol != "upstream":
                x += 0.045 if reused else -0.045
            y = series["mean"]
            bars = ax.errorbar(
                x, y, yerr=series["sample_sd"], color=color, marker=marker,
                markerfacecolor="white" if reused or protocol == "upstream" else color,
                linestyle="none", markersize=4.6, capsize=1.7, elinewidth=0.7,
                zorder=5 if reused else 4,
            )
            for artist in (*bars[1], *bars[2]):
                artist.set_alpha(SCAN_ERRORBAR_ALPHA)
            ax.plot(x, y, color=color, linestyle="--" if reused else "-", linewidth=1.45, zorder=3)

        format_panel(ax, panel["working_point"], percent_per_unit=5)
        ax.set_xlim(-0.60, ax.get_xticks()[-1] + 0.56)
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
            # Shift only the plotted markers, leaving the allocation data intact.
            shift = {"upstream": -1.6, "disjoint": -0.18, "reuse": 0.28}[row["protocol"]]
            x = [p + shift for p in row["percent"]]
            bars = ax.errorbar(
                x,
                row["mean"],
                yerr=row["sample_sd"],
                color=color,
                marker="o" if upstream else "^",
                ms=4.6,
                mfc="white" if reuse or upstream else color,
                ls=SIZE_LINES[row["size_m"]],
                lw=1.6,
                capsize=1.7,
                elinewidth=0.7,
                zorder=5 if reuse else 3 if upstream else 4,
            )
            for artist in (*bars[1], *bars[2]):
                artist.set_alpha(SCAN_ERRORBAR_ALPHA)
        format_panel(ax, panel["working_point"], percent_per_unit=1)
        ax.set_xlim(-3, ax.get_xticks()[-1] + 2.8)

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
