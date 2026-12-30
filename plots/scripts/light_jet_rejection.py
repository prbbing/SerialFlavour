"""Light-jet rejection and ratios to the 75/25 upstream Transformer."""

import argparse
import json
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.ticker import FormatStrFormatter

from figure_style import (
    GRID_STYLE, MODEL_COLORS, MODEL_LABELS, MODEL_ZORDER, TEXT_COLOR,
    flavour_title, save_figure, style_line_legend,
)


LINESTYLES = {
    "Transformer": "-", "DNN-embed": "-.", "DNN-origin": "-.",
    "DNN-pair": "-.", "DNN-ori-pair": "--",
}
LEGEND_LABELS = {model: MODEL_LABELS[model] for model in LINESTYLES}
LEGEND_LABELS["Transformer"] += " (75/25)"
LEGEND_ORDER = tuple(LEGEND_LABELS.values())


def draw(data):
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "axes.unicode_minus": False,
        "text.color": TEXT_COLOR, "axes.labelcolor": TEXT_COLOR,
    })
    fig = plt.figure(figsize=(20, 12))
    left, right = 0.10, 0.95
    layout = fig.add_gridspec(1, 2, left=left, right=right, top=0.80, bottom=0.15, wspace=0.20)
    for index, panel in enumerate(data["panels"]):
        stack = layout[0, index].subgridspec(2, 1, height_ratios=(3, 1), hspace=0.20)
        top = fig.add_subplot(stack[0])
        ratio = fig.add_subplot(stack[1], sharex=top)
        top.tick_params(axis="x", labelbottom=False)

        for curve in panel["curves"]:
            model = curve["model"]
            color, linestyle = MODEL_COLORS[model], LINESTYLES[model]
            x = np.asarray(curve["signal_efficiency"])
            mean = np.asarray(curve["rejection_mean"])
            sample_sd = np.asarray(curve["rejection_sample_sd"])
            ratio_mean = np.asarray(curve["ratio_mean"])
            ratio_sd = np.asarray(curve["ratio_sample_sd"])
            label = LEGEND_LABELS[model]
            zorder = MODEL_ZORDER[model]
            top.plot(x, mean, color=color, ls=linestyle, lw=2, label=label, zorder=zorder)
            top.fill_between(x, np.maximum(1, mean - sample_sd), mean + sample_sd,
                             color=color, alpha=0.10)
            ratio.plot(x, ratio_mean, color=color, ls=linestyle, lw=2, zorder=zorder)
            ratio.fill_between(x, ratio_mean - ratio_sd, ratio_mean + ratio_sd,
                               color=color, alpha=0.10)

        signal = panel["signal"]
        lo, hi = top.dataLim.intervalx
        top.set(yscale="log", xlim=(lo, hi))
        top.set_ylim(bottom=1)
        top.set_title(flavour_title(f"{signal.removesuffix('-jet')}-tagging: Light-jet Rejection"), fontsize=28)
        top.set_ylabel("Background Rejection" if index == 0 else "", fontsize=32, labelpad=15)
        ratio.set_ylabel("Ratio" if index == 0 else "", fontsize=32, labelpad=15)
        is_b_tagging = signal == "b-jet"
        ratio.set_xticks(np.linspace(lo, hi, 9 if is_b_tagging else 7))
        ratio.set_yticks([0.8, 1., 1.2])
        ratio.set_ylim(0.8, 1.2)
        ratio.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
        ratio.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
        ratio.tick_params(axis="x", pad=12)
        ratio.axhline(1, color="#666666", ls="--", lw=2)
        for ax in (top, ratio):
            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(labelsize=24)
            ax.grid(axis="y", **GRID_STYLE)
            for efficiency in ((0.70, 0.85) if is_b_tagging else (0.30,)):
                ax.axvline(efficiency, color="#888888", ls=":", lw=2)
    fig.align_ylabels([fig.axes[0], fig.axes[1]])
    fig.supxlabel(r"Signal Efficiency $\epsilon$", x=(left + right) / 2, y=0.03, fontsize=32)

    handles, labels = fig.axes[0].get_legend_handles_labels()
    by_label = dict(zip(labels, handles, strict=True))
    for row, y in ((LEGEND_ORDER[:1], 0.99), (LEGEND_ORDER[1:], 0.94)):
        legend = fig.legend([by_label[label] for label in row], row, loc="upper center",
                            bbox_to_anchor=(0.5, y), ncols=len(row), frameon=False,
                            fontsize=25, columnspacing=1.7)
        style_line_legend(legend)
    return fig


PLOTS_DIR = Path(__file__).resolve().parents[1]
FIGURES = {
    "light_jet_rejection_75_25": draw,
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
