"""Compare disjoint downstream training with reuse of events from a 100/0 Transformer."""

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D

from figure_style import (
    ALLOCATION_LABEL, FULL_TRAINING_REFERENCE_STYLE, MODEL_COLORS,
    TEXT_COLOR, TRANSFORMER_FIT_COLOR,
)


MODEL_MARKERS = {
    "Transformer": ("o", -.32),
    "DNN-embed": ("s", .24),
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
        fit = panel["transformer_fit"]
        offset = MODEL_MARKERS["Transformer"][1]
        fit_x = [(100 - a) / 5 + offset for a in fit["upstream_percent"]]
        ax.plot(fit_x, fit["rejection"], color=TRANSFORMER_FIT_COLOR, linewidth=1.8,
                alpha=.85, zorder=2)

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

        ax.set_title(panel["working_point"], fontsize=16)
        ax.set_xlabel(ALLOCATION_LABEL, fontsize=14)
        ax.set_ylabel("Rejection", fontsize=14)
        ax.set_xticks(percents / 5, [f"{100 - p}/{p}" for p in percents], rotation=45, ha="right")
        ax.tick_params(axis="x", labelsize=11)
        ax.tick_params(axis="y", labelsize=13)
        ax.set_xlim(-.60, 20.56)
        ax.set_ylim(panel["y_limits"])
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#E5E9ED", linewidth=.8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_box_aspect(.88)

    models = [
        Line2D([], [], color=MODEL_COLORS[model], marker=marker,
               markerfacecolor="white" if model == "Transformer" else MODEL_COLORS[model],
               linestyle="-", label="Upstream Transformer" if model == "Transformer" else model)
        for model, (marker, _) in MODEL_MARKERS.items()
    ]
    models.append(Line2D([], [], color=TRANSFORMER_FIT_COLOR, label="Upstream quadratic fit"))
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
    fig.subplots_adjust(left=.055, right=.985, top=1 - .20 * height_ratio,
                        bottom=.18 * height_ratio, wspace=.24, hspace=.36)
    return fig
