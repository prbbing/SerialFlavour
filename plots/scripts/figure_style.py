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
TRANSFORMER_FIT_COLOR = "#454545"
FULL_TRAINING_REFERENCE_STYLE = ("#A6A6A6", (0, (8, 5)))
ALLOCATION_LABEL = "Upstream/Downstream Allocation"
TEXT_COLOR = "#293744"
GRID_STYLE = {"color": "#E5E9ED", "linewidth": 0.5}
SCAN_ERRORBAR_ALPHA = 0.5


# Highest priority first, independent of the line and legend order.
MARKER_PRIORITY = ("DNN-ori-pair", "DNN-pair", "DNN-origin", "DNN-embed", "Transformer")


def style_allocation_series(ax, bars, model):
    """Layer markers independently of curves and error bars."""
    color = MODEL_COLORS[model]
    line = bars.lines[0]
    ax.plot(line.get_xdata(), line.get_ydata(), linestyle="none", color=color,
            marker=line.get_marker(), markersize=line.get_markersize(),
            markerfacecolor=line.get_markerfacecolor(),
            zorder=3 + len(MARKER_PRIORITY) - MARKER_PRIORITY.index(model))
    line.set_marker("none")
    for artist in (*bars[1], *bars[2]):
        artist.set_alpha(SCAN_ERRORBAR_ALPHA)


def flavour_title(title):
    """Typeset standalone quark symbols in math italic."""
    return re.sub(r"\b([bc])\b", r"$\1$", title)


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
