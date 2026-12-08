"""Light-jet rejection and ratios to the 75/25 upstream Transformer."""

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.ticker import FormatStrFormatter

from figure_style import MODEL_COLORS


LINESTYLES = {
    "Transformer": "-", "DNN-embed": "--", "DNN-origin": "-.",
    "DNN-pair": "--", "DNN-ori-pair": "-",
}
LEGEND_ORDER = (
    "Transformer (75/25)", "DNN-embed", "DNN-origin", "DNN-pair", "DNN-ori-pair",
)


def draw(data):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})
    fig = plt.figure(figsize=(11.6, 5.8))
    layout = fig.add_gridspec(1, 2, left=.085, right=.98, top=.84, bottom=.14, wspace=.18)
    for index, panel in enumerate(data["panels"]):
        stack = layout[0, index].subgridspec(2, 1, height_ratios=(3.21, 1), hspace=.16)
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
            label = "Transformer (75/25)" if model == "Transformer" else model
            zorder = 2.1 if model == "DNN-pair" else 2
            top.plot(x, mean, color=color, ls=linestyle, lw=1.8, label=label, zorder=zorder)
            top.fill_between(x, np.maximum(1, mean - sample_sd), mean + sample_sd,
                             color=color, alpha=.10)
            ratio.plot(x, ratio_mean, color=color, ls=linestyle, lw=1.7, zorder=zorder)
            ratio.fill_between(x, ratio_mean - ratio_sd, ratio_mean + ratio_sd,
                               color=color, alpha=.10)

        lo, hi = panel["efficiency_range"]
        top.set(yscale="log", xlim=(lo, hi))
        top.set_ylim(panel["rejection_range"])
        top.set_title(panel["title"], fontsize=16)
        top.set_ylabel("Background rejection" if index == 0 else "", fontsize=13)
        ratio.set_xlabel(r"$\epsilon$ signal efficiency", fontsize=13)
        ratio.set_ylabel("ratio" if index == 0 else "", fontsize=13)
        is_b_tagging = panel["signal"] == "b-jet"
        ratio.set_xticks(np.linspace(lo, hi, 9 if is_b_tagging else 7))
        ratio.set_yticks([.8, 1., 1.2])
        ratio.set_ylim(.8, 1.2)
        ratio.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
        ratio.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
        ratio.tick_params(axis="x", pad=6)
        ratio.axhline(1, color="#666666", ls="--", lw=1)
        for ax in (top, ratio):
            ax.tick_params(labelsize=12)
            ax.grid(axis="y", color="#DDDDDD", lw=.5)
            for efficiency in ((.70, .85) if is_b_tagging else (.30,)):
                ax.axvline(efficiency, color="#888888", ls=":", lw=1)
        ratio.tick_params(axis="y", labelsize=13)

    handles, labels = fig.axes[0].get_legend_handles_labels()
    by_label = dict(zip(labels, handles, strict=True))
    fig.legend([by_label[label] for label in LEGEND_ORDER], LEGEND_ORDER,
               loc="upper center", bbox_to_anchor=(.5, .985), ncols=len(LEGEND_ORDER),
               frameon=False, fontsize=15, borderaxespad=.15, borderpad=.2,
               columnspacing=1.45, handlelength=1.8)
    return fig
