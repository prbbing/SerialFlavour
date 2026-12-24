"""Shared colours, reference lines and export settings for manuscript figures."""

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
SCAN_ERRORBAR_ALPHA = 0.3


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
