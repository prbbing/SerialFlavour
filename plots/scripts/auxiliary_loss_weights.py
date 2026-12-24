"""Rejection across the sixteen track-origin and track-pair loss weight combinations."""

import argparse
import json
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.container import ErrorbarContainer

from figure_style import GRID_STYLE, MODEL_COLORS, TRANSFORMER_FIT_COLOR, TEXT_COLOR, save_figure


def draw(data):
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "axes.unicode_minus": False,
        "text.color": TEXT_COLOR, "axes.labelcolor": TEXT_COLOR,
    })
    fig, axes = plt.subplots(1, 3, figsize=(20, 9))
    top = 0.83
    bottom = 0.26
    fig.subplots_adjust(left=0.08, right=0.98, bottom=bottom, top=top, wspace=0.25)
    axes[1].set_xlabel("Origin / Pair Weights", fontsize=28, labelpad=20)
    fig.supylabel("Rejection", x=0.015, y=(top + bottom) / 2, fontsize=28)
    for panel, ax in zip(data["panels"], axes, strict=True):
        rows = panel["rows"]
        x = np.arange(len(rows))
        ax.axhline(panel["upstream_max_reference"], color=TRANSFORMER_FIT_COLOR,
                   linestyle="-.", linewidth=1.3, label="Maximum Upstream Rejection")
        ax.set_box_aspect(1)
        bounds = []
        for model, marker, mean_key, sd_key, label in (
            ("Transformer", "o", "upstream_rejection", "upstream_sample_sd", "Upstream Transformer"),
            ("DNN-ori-pair", "^", "ori_pair_rejection", "ori_pair_sample_sd", "DNN-ori-pair"),
        ):
            means = np.array([row[mean_key] for row in rows])
            errors = np.array([row[sd_key] for row in rows])
            ax.errorbar(x, means, yerr=errors, capsize=3, elinewidth=1, capthick=1,
                        color=MODEL_COLORS[model], marker=marker, markersize=4.5,
                        markerfacecolor="white" if model == "Transformer" else MODEL_COLORS[model],
                        linewidth=1.8, label=label)
            bounds.extend((means - errors).tolist())
            bounds.extend((means + errors).tolist())

        ax.set_title(panel["working_point"], fontsize=28)
        labels = [f"{row['origin_weight']:.1f}/{row['pair_weight']:.1f}" for row in rows]
        ax.set_xticks(x, labels, rotation=60, ha="center")
        ax.tick_params(axis="x", labelsize=18, pad=8)
        ax.tick_params(axis="y", labelsize=21)
        ax.grid(axis="y", **GRID_STYLE)
        ax.spines[["top", "right"]].set_visible(False)
        low, high = min(bounds), max(bounds)
        pad = (high - low) * 0.15
        ax.set_ylim(low - pad, high + pad)

    handles, labels = axes[0].get_legend_handles_labels()
    # Use only the data line and marker in the legend.
    by_label = {label: h.lines[0] if isinstance(h, ErrorbarContainer) else h
                for h, label in zip(handles, labels, strict=True)}
    labels = ["Upstream Transformer", "Maximum Upstream Rejection", "DNN-ori-pair"]
    handles = [by_label[label] for label in labels]
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.99),
               ncols=len(labels), frameon=False, fontsize=25, columnspacing=1.7)
    return fig


PLOTS_DIR = Path(__file__).resolve().parents[1]
FIGURES = {
    "auxiliary_loss_weights": draw,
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
