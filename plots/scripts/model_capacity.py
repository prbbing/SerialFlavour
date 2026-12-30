"""Compare light-jet rejection at approximately matched parameter budgets."""

import argparse
import json
from pathlib import Path

from matplotlib import pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator

from figure_style import GRID_STYLE, MODEL_COLORS, SCAN_ERRORBAR_ALPHA, TEXT_COLOR, flavour_title, save_figure


Y_MINIMA = (450, 50, 55)
Y_TICK_STEPS = (50, 5, 10)
REFINERS = ("DNN-embed", "DNN-ori-pair", "DNN-graph")
TRANSFORMER_STYLES = {
    "transformer": {"facecolor": MODEL_COLORS["Transformer"], "edgecolor": "none"},
    "wider_transformer": {"facecolor": "#D8D8D8", "edgecolor": "#858585"},
    "enhanced_jet_head": {"facecolor": "#F1F1F1", "edgecolor": "#636363", "hatch": "///"},
}
BAR_WIDTH = 0.8


def space_value_labels(fig, annotations):
    """Separate overlapping value labels while keeping them centred over their bars."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    pixels_per_point = renderer.points_to_pixels(1)
    gap = pixels_per_point * 2
    for labels in annotations:
        measured = [(label, label.get_window_extent(renderer)) for label in labels]
        placed = []
        for label, box in sorted(measured, key=lambda item: item[1].y0):
            nearby = [other.y1 + gap for other in placed
                      if box.x0 < other.x1 + gap and box.x1 > other.x0 - gap]
            shift = max([box.y0, *nearby]) - box.y0
            label.set_position((0, label.get_position()[1] + shift / pixels_per_point))
            placed.append(box.translated(0, shift))


def draw(data):
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "text.color": TEXT_COLOR, "axes.labelcolor": TEXT_COLOR,
        "axes.spines.top": False, "axes.spines.right": False, "hatch.linewidth": 0.65,
    })
    fig, axes = plt.subplots(3, 1, figsize=(20, 15), sharex=True)
    fig.subplots_adjust(left=0.09, right=0.98, top=0.83, bottom=0.12, hspace=0.35)
    fig.supylabel("Light-jet Rejection", x=0.025, y=(0.12 + 0.83) / 2, fontsize=32)

    refiners = [Patch(facecolor=MODEL_COLORS[model], label=f"{model} (75/25)")
                for model in REFINERS]
    controls = [
        Patch(**TRANSFORMER_STYLES["transformer"], label="122k Transformer"),
        Patch(**TRANSFORMER_STYLES["wider_transformer"], label="Wider Transformer"),
        Patch(**TRANSFORMER_STYLES["enhanced_jet_head"], label="Enhanced-head Transformer"),
    ]
    for handles, y in ((controls, 0.99), (refiners, 0.94)):
        fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, y),
                   ncols=len(handles), frameon=False, fontsize=25, columnspacing=1.7,
                   handlelength=1.6, handletextpad=0.55)

    annotations = []
    for index, (ax, title, lower, tick_step) in enumerate(
        zip(axes, data["working_points"], Y_MINIMA, Y_TICK_STEPS, strict=True)
    ):
        positions, ticks, bounds, value_labels = [], [], [], []
        start = 0
        for group in data["groups"]:
            bars = group["bars"]
            label = group["label"]
            spacing = 1.2 if label == "122k baseline" else 1
            for offset, bar in enumerate(bars):
                x = start + offset * spacing
                values = bar["working_points"][index]
                mean, sample_sd = values["mean"], values["sample_sd"]
                model_type = bar["model_type"]
                style = (
                    {"facecolor": MODEL_COLORS[label], "edgecolor": "none"}
                    if model_type == "refiner" else TRANSFORMER_STYLES[model_type]
                )
                ax.bar(x, mean, width=BAR_WIDTH, linewidth=1, yerr=sample_sd, capsize=10,
                       **style, error_kw={"ecolor": TEXT_COLOR, "elinewidth": 2, "capthick": 2,
                                          "alpha": SCAN_ERRORBAR_ALPHA})
                value_labels.append(ax.annotate(
                    f"{mean:.2f}", (x, mean + sample_sd), xytext=(0, 3),
                    textcoords="offset points", ha="center", va="bottom", fontsize=24,
                ))
                positions.append(x)
                ticks.append(bar["label"])
                bounds.extend((mean - sample_sd, mean + sample_sd))

            end = start + (len(bars) - 1) * spacing
            if ax is axes[-1]:
                ax.plot((start - BAR_WIDTH / 2, end + BAR_WIDTH / 2), (-0.20, -0.20),
                        transform=ax.get_xaxis_transform(), clip_on=False, color="#C5CDD4", lw=0.6)
                ax.text((start + end) / 2, -0.24, label, ha="center", va="top", fontsize=24,
                        transform=ax.get_xaxis_transform())
            start = end + 2.0

        if min(bounds) < lower:
            raise ValueError(f"Lower y-limit clips an error bar for {title}")
        upper = max(bounds)
        ax.set_ylim(lower, upper + (upper - lower) * 0.30)
        ax.set_title(flavour_title(title), loc="center", fontsize=28, pad=4)
        ax.tick_params(axis="x", labelsize=21, length=0, pad=12)
        ax.tick_params(axis="y", labelsize=21, length=3, width=0.7)
        ax.yaxis.set_major_locator(MultipleLocator(tick_step))
        ax.grid(axis="y", **GRID_STYLE)
        ax.set_axisbelow(True)
        if ax is axes[-1]:
            ax.set_xlim(-0.76, positions[-1] + 0.76)
            ax.set_xticks(positions, ticks)
        annotations.append(value_labels)

    space_value_labels(fig, annotations)
    return fig


PLOTS_DIR = Path(__file__).resolve().parents[1]
FIGURES = {
    "light_jet_rejection_by_model_size": draw,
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
