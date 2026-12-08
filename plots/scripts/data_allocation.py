"""Rejection at fixed working points across disjoint training-data allocations."""

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D

from figure_style import (
    ALLOCATION_LABEL, FULL_TRAINING_REFERENCE_STYLE, MODEL_COLORS,
    TEXT_COLOR, TRANSFORMER_FIT_COLOR,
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
    fig, axes = plt.subplots(2, 3, figsize=(18, 13.5))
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
                markersize=4.4, capsize=2, linewidth=1.6, elinewidth=.75, zorder=3,
            )
            for artist in (*bars[1], *bars[2]):
                artist.set_alpha(.30)

        offset = model_styles["Transformer"]["offset"]
        for fit in panel["transformer_fits"]:
            nominal = (100 - np.array(fit["upstream_percent"])) / 5
            x = nominal + np.clip(nominal, 0, 1) * offset
            ax.plot(x, fit["rejection"], color=TRANSFORMER_FIT_COLOR, linewidth=2,
                    linestyle=DATASET_LINESTYLES[fit["dataset_size_millions"]],
                    alpha=.85, zorder=5)

        if "full_training_reference" in panel:
            color, dash = FULL_TRAINING_REFERENCE_STYLE
            ax.axhline(panel["full_training_reference"], color=color, linestyle=dash,
                       dash_capstyle="round", linewidth=1.4, alpha=.90, zorder=2)

        ax.set_box_aspect(1)
        ax.set_title(panel["working_point"], fontsize=17)
        ax.set_xlabel(ALLOCATION_LABEL, fontsize=14)
        ax.set_ylabel("Rejection", fontsize=14)
        labels = [f"{upstream}/{100 - upstream}" for upstream in allocations]
        ax.set_xticks(positions, labels, rotation=45, ha="right")
        ax.tick_params(axis="x", labelsize=11)
        ax.tick_params(axis="y", labelsize=13.5)
        ax.set_xlim(-.5, len(allocations) - .5)
        ax.set_ylim(panel["y_limits"])
        ax.grid(axis="y", color="#E5E9ED", linewidth=.8 if has_size_comparison else .5)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)

    handles = [
        Line2D([], [], color=MODEL_COLORS[model], marker=style["marker"], linestyle="-",
               markerfacecolor="white" if model == "Transformer" else MODEL_COLORS[model],
               label=style["display_name"])
        for model, style in model_styles.items()
    ]
    fit_label = "Upstream quadratic fit"
    if has_size_comparison:
        fit_label += " (" + " / ".join(f"{size}M" for size in sizes) + ")"
    handles.append(Line2D([], [], color=TRANSFORMER_FIT_COLOR, linewidth=2, label=fit_label))
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, .988),
               ncols=len(handles), frameon=False, fontsize=16, columnspacing=1.7)
    if has_size_comparison:
        size_handles = [
            Line2D([], [], color="#53616E", linestyle=DATASET_LINESTYLES[size],
                   linewidth=2, label=f"{size}M")
            for size in sizes
        ]
        fig.legend(handles=size_handles, loc="upper center", bbox_to_anchor=(.5, .94),
                   ncols=len(size_handles), frameon=False, fontsize=13, columnspacing=1.7)
    fig.subplots_adjust(left=.052, right=.985, top=.88 if has_size_comparison else .90,
                        bottom=.08, wspace=.25, hspace=.35)
    return fig
