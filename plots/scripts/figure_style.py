"""Shared colours, reference lines and export settings for manuscript figures."""

import re

from matplotlib import pyplot as plt

MODEL_COLORS = {
    "Transformer": "#777777",
    "DNN-embed": "#3B78A5",
    "DNN-origin": "#B18B3C",
    "DNN-pair": "#895B9D",
    "DNN-ori-pair": "#4A9885",
    "DNN-graph": "#C5694B",
}
MODEL_MARKERS = {
    "Transformer": "o",
    "DNN-embed": "s",
    "DNN-origin": "D",
    "DNN-pair": "v",
    "DNN-ori-pair": "^",
}
MODEL_LABELS = {model: model for model in MODEL_COLORS}
MODEL_LABELS["Transformer"] = "Upstream Transformer"
DATASET_LINESTYLES = {1: "-", 3: "-", 5: ":"}
REFERENCE_STYLE = dict(color="#A6A6A6", linestyle=(0, (8, 5)), linewidth=2,
                       dash_capstyle="round", alpha=0.90)
ALLOCATION_STEP = 0.1  # Fraction of one 5-percentage-point interval.
ALLOCATION_LABEL = "Upstream/Downstream Allocation"
TEXT_COLOR = "#293744"
GRID_STYLE = {"color": "#E5E9ED", "linewidth": 0.5}
SCAN_ERRORBAR_ALPHA = 0.5


# Highest priority first, shared by allocation markers and ROC curves.
MODEL_PRIORITY = ("DNN-ori-pair", "DNN-pair", "DNN-origin", "DNN-embed", "Transformer")
MODEL_ZORDER = {model: level for level, model in enumerate(reversed(MODEL_PRIORITY), start=4)}


def style_allocation_series(ax, bars, model, *, reused=False):
    """Layer markers independently of curves and error bars."""
    color = MODEL_COLORS[model]
    # Draw hollow reuse markers above filled disjoint markers regardless of input order.
    marker_zorder = MODEL_ZORDER[model] + (1 if reused else 0)
    line = bars.lines[0]
    ax.plot(line.get_xdata(), line.get_ydata(), linestyle="none", color=color,
            marker=line.get_marker(), markersize=line.get_markersize(),
            markerfacecolor=line.get_markerfacecolor(),
            zorder=marker_zorder)
    line.set_marker("none")
    for artist in (*bars[1], *bars[2]):
        artist.set_alpha(SCAN_ERRORBAR_ALPHA)


def flavour_title(title):
    """Typeset standalone quark symbols in math italic."""
    return re.sub(r"\b([bc])\b", r"$\1$", title)


def format_allocation_panel(ax, title):
    """Scale to visible curves, uncertainties and references using a common tick layout."""
    ax.set_box_aspect(1)
    ax.set_xlim(-0.5, 20.5)
    ax.margins(y=0.10)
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


def style_line_legend(legend):
    """Set widths on legend copies only, keeping plotted lines independent."""
    references = {"100/0 Transformer Reference", "Maximum Upstream Rejection"}
    for line, text in zip(legend.get_lines(), legend.get_texts(), strict=True):
        if text.get_text() in references:
            line.set(linewidth=2, dash_capstyle="round", alpha=1)
        else:
            line.set_linewidth(3)
        if line.get_marker() not in (None, "None", "", " "):
            line.set_markersize(15)


def save_figure(fig, png):
    """Save a PNG and a matching PDF with embedded TrueType fonts."""
    png.parent.mkdir(parents=True, exist_ok=True)
    try:
        fig.savefig(png, facecolor="white", dpi=300)
        with plt.rc_context({"pdf.fonttype": 42}):
            fig.savefig(png.with_suffix(".pdf"), facecolor="white")
    finally:
        plt.close(fig)
    return png
