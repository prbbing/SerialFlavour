"""Compare disjoint downstream training with reuse of events from a 100/0 Transformer."""

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D

from figure_style import (
    ALLOCATION_LABEL, FULL_TRAINING_REFERENCE_STYLE, MODEL_COLORS,
    TEXT_COLOR,
)


MODEL_MARKERS = {
    "Transformer": ("o", -.32),
    "DNN-ori-pair": ("^", .01),
}


def draw(data):
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 11,
        "text.color": TEXT_COLOR, "axes.labelcolor": TEXT_COLOR,
    })
    fig, axes = plt.subplots(2, 3, figsize=(21, 13.3))
    percents = np.arange(0, 101, 10)
    for ax, panel in zip(axes.flat, data["panels"], strict=True):
        color, dash = FULL_TRAINING_REFERENCE_STYLE
        ax.axhline(panel["full_training_reference"], color=color, linestyle=dash, linewidth=1.2, zorder=1)
        for series in panel["series"]:
            model, protocol = series["model"], series["training_data"]
            reused = protocol == "reused"
            marker, offset = MODEL_MARKERS[model]
            color = MODEL_COLORS[model]
            x = np.array(series["downstream_percent"]) / 5 + offset
            if protocol != "upstream":
                x += .045 if reused else -.045
            y = series["mean"]
            bars = ax.errorbar(
                x, y, yerr=series["sample_sd"], color=color, marker=marker,
                markerfacecolor="white" if reused or protocol == "upstream" else color,
                linestyle="none", markersize=4.6, capsize=1.7, elinewidth=.7,
                zorder=5 if reused else 4,
            )
            for artist in (*bars[1], *bars[2]):
                artist.set_alpha(.26)
            ax.plot(x, y, color=color, linestyle="--" if reused else "-", linewidth=1.45, zorder=3)

        ax.set_title(panel["working_point"], fontsize=17)
        ax.set_xlabel(ALLOCATION_LABEL, fontsize=14)
        ax.set_ylabel("Rejection", fontsize=14)
        ax.set_xticks(percents / 5, [f"{100 - p}/{p}" for p in percents], rotation=45, ha="right")
        ax.tick_params(axis="x", labelsize=11)
        ax.tick_params(axis="y", labelsize=13.5)
        ax.set_xlim(-.60, 20.56)
        ax.set_ylim(panel["y_limits"])
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#E5E9ED", linewidth=.5)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_box_aspect(.88)

    models = [
        Line2D([], [], color=MODEL_COLORS[model], marker=marker,
               markerfacecolor="white" if model == "Transformer" else MODEL_COLORS[model],
               linestyle="-", label="Upstream Transformer" if model == "Transformer" else model)
        for model, (marker, _) in MODEL_MARKERS.items()
    ]
    protocols = [
        Line2D([], [], color="#454545", marker="o", label="Disjoint downstream training data"),
        Line2D([], [], color="#454545", marker="o", markerfacecolor="white",
               linestyle="--", label="Fixed 100/0 Transformer reuse (right-hand %)"),
    ]
    height_ratio = 7.2 / fig.get_figheight()
    for handles, original_y, fontsize in ((models, .99, 15), (protocols, .925, 14)):
        y = 1 - (1 - original_y) * height_ratio
        fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, y),
                   ncols=len(handles), frameon=False, fontsize=fontsize,
                   columnspacing=1.8, handlelength=2.6)
    # Preserve the original legend spacing while enlarging the model labels.
    for label in fig.legends[0].get_texts():
        label.set_fontsize(16)
    fig.subplots_adjust(left=.055, right=.985, top=1 - .20 * height_ratio,
                        bottom=.18 * height_ratio, wspace=.24, hspace=.36)
    return fig


def draw_sizes(data):
    """Compare reuse and disjoint training for the two appendix datasets."""
    plt.rcParams.update({"text.color": TEXT_COLOR, "axes.labelcolor": TEXT_COLOR})
    panels, sizes = data["panels"], data["dataset_sizes_millions"]
    fig, axes = plt.subplots(2, 3, figsize=(21, 13.3))
    ratio = 7.2 / 13.3
    fig.subplots_adjust(
        left=0.055, right=0.985, top=1 - 0.20 * ratio, bottom=0.18 * ratio, wspace=0.24, hspace=0.36
    )
    ticks = range(0, 101, 10)
    size_lines = {1: "-", 5: ":"}
    transformer, refiner = MODEL_COLORS["Transformer"], MODEL_COLORS["DNN-ori-pair"]
    reference = dict(color="#A6A6A6", ls=(0, (8, 5)), lw=1.4, dash_capstyle="round", alpha=0.9)
    for ax, panel in zip(axes.flat, panels, strict=True):
        for row in panel["series"]:
            reuse = row["protocol"] == "reuse"
            upstream = row["protocol"] == "upstream"
            color = transformer if upstream else refiner
            if reuse:
                ax.axhline(row["transformer_mean"], zorder=1, **reference)
            # Shift only the plotted markers, leaving the allocation data intact.
            shift = {"upstream": -1.6, "disjoint": -0.175, "reuse": 0.275}[row["protocol"]]
            x = [p + shift for p in row["percent"]]
            bars = ax.errorbar(
                x,
                row["mean"],
                yerr=row["sample_sd"],
                color=color,
                marker="o" if upstream else "^",
                ms=4.6,
                mfc="white" if reuse or upstream else color,
                ls=size_lines[row["size_m"]],
                lw=1.6,
                capsize=1.7,
                elinewidth=0.7,
                zorder=5 if reuse else 3 if upstream else 4,
            )
            for artist in (*bars[1], *bars[2]):
                artist.set_alpha(0.26)
        ax.set_box_aspect(0.88)
        ax.set_title(panel["working_point"], fontsize=17)
        ax.set_ylabel("Rejection", fontsize=14)
        ax.set_xlabel(ALLOCATION_LABEL, fontsize=14)
        ax.set_xticks(ticks, [f"{100 - pct}/{pct}" for pct in ticks], rotation=45, ha="right")
        ax.set_xlim(-3, 102.8)
        ax.tick_params(axis="x", labelsize=11)
        ax.tick_params(axis="y", labelsize=13.5)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#E3E9ED", lw=0.5)

    models = [
        Line2D(
            [],
            [],
            color=transformer,
            marker="o",
            ls="none",
            ms=7,
            mfc="white",
            label="Upstream Transformer",
        ),
        Line2D([], [], color=refiner, marker="^", ls="none", ms=7, label="DNN-ori-pair (disjoint)"),
        Line2D(
            [],
            [],
            color=refiner,
            marker="^",
            ls="none",
            ms=7,
            mfc="white",
            label="DNN-ori-pair (fixed 100/0 Transformer reuse, right-hand %)",
        ),
    ]
    lines = [Line2D([], [], color="#53616E", ls=size_lines[m], lw=2, label=f"{m}M") for m in sizes]
    lines.append(Line2D([], [], label="100/0 Transformer references", **reference))
    for handles, y, fontsize in ((models, 0.99, 16), (lines, 0.925, 14)):
        fig.legend(
            handles=handles,
            loc="upper center",
            bbox_to_anchor=(0.5, 1 - (1 - y) * ratio),
            ncols=len(handles),
            frameon=False,
            fontsize=fontsize,
            handlelength=2.6,
            columnspacing=1.8,
        )
    return fig
