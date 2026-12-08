"""Rejection across the sixteen track-origin and track-pair loss weight combinations."""

import numpy as np
from matplotlib import pyplot as plt

from figure_style import MODEL_COLORS, TRANSFORMER_FIT_COLOR


def draw(data):
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "axes.unicode_minus": False,
    })
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 6.1))
    fig.subplots_adjust(left=.065, right=.98, bottom=.23, top=.84, wspace=.26)
    for index, (panel, ax) in enumerate(zip(data["panels"], axes, strict=True)):
        rows = panel["rows"]
        x = np.arange(len(rows))
        ax.axhline(panel["upstream_max_reference"], color=TRANSFORMER_FIT_COLOR,
                   linestyle="-.", linewidth=1.3, label="Maximum upstream mean")
        ax.set_box_aspect(1)
        bounds = []
        for model, marker, mean_key, sd_key, label in (
            ("Transformer", "o", "upstream_rejection", "upstream_sample_sd", "Upstream Parallel"),
            ("DNN-ori-pair", "s", "ori_pair_rejection", "ori_pair_sample_sd", "Downstream DNN-ori-pair"),
        ):
            means = np.array([row[mean_key] for row in rows])
            errors = np.array([row[sd_key] for row in rows])
            ax.errorbar(x, means, yerr=errors, capsize=3, elinewidth=1, capthick=1,
                        color=MODEL_COLORS[model], marker=marker, markersize=4.5,
                        linewidth=1.8, label=label)
            bounds.extend((means - errors).tolist())
            bounds.extend((means + errors).tolist())

        ax.set_title(f"({chr(97 + index)}) {panel['working_point']}", fontsize=15)
        labels = [f"{row['origin_weight']:.1f}/{row['pair_weight']:.1f}" for row in rows]
        ax.set_xticks(x, labels, rotation=50, ha="right")
        ax.set_xlabel("Origin / Pair Weights", fontsize=12)
        ax.set_ylabel("Rejection", fontsize=13)
        ax.tick_params(axis="x", labelsize=9.5)
        ax.tick_params(axis="y", labelsize=12)
        ax.grid(axis="y", color="#dce2e8", linewidth=.7)
        ax.spines[["top", "right"]].set_visible(False)
        low, high = min(bounds), max(bounds)
        pad = (high - low) * .15
        ax.set_ylim(low - pad, high + pad)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.5, .99),
               ncols=len(labels), frameon=False, fontsize=14)
    return fig
