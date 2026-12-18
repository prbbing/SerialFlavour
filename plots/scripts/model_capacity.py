"""Compare light-jet rejection at approximately matched parameter budgets."""

from matplotlib import pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator

from figure_style import MODEL_COLORS, TEXT_COLOR


Y_MINIMA = (450, 50, 55)
Y_TICK_STEPS = (50, 5, 10)
REFINERS = ("DNN-embed", "DNN-ori-pair", "DNN-graph")
TRANSFORMER_STYLES = {
    "transformer": {"facecolor": MODEL_COLORS["Transformer"], "edgecolor": "none"},
    "wider_transformer": {"facecolor": "#D8D8D8", "edgecolor": "#858585"},
    "enhanced_jet_head": {"facecolor": "#F1F1F1", "edgecolor": "#636363", "hatch": "///"},
}
BAR_WIDTH = .78


def space_value_labels(fig, annotations):
    """Separate overlapping value labels while keeping them centred over their bars."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    pixels_per_point = renderer.points_to_pixels(1)
    gap = pixels_per_point * 1.5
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
        "axes.spines.top": False, "axes.spines.right": False, "hatch.linewidth": .65,
    })
    fig, axes = plt.subplots(3, 1, figsize=(7.2, 5.9), sharex=True)
    fig.subplots_adjust(left=.113, right=.981, top=.84, bottom=.103, hspace=.35)
    fig.supylabel("Light-jet rejection", x=.036, y=(.103 + .84) / 2, fontsize=11.5)

    refiners = [Patch(facecolor=MODEL_COLORS[model], label=f"{model} (75/25)")
                for model in REFINERS]
    controls = [
        Patch(**TRANSFORMER_STYLES["transformer"], label="122k Transformer"),
        Patch(**TRANSFORMER_STYLES["wider_transformer"], label="Wider Transformer (100/0)"),
        Patch(**TRANSFORMER_STYLES["enhanced_jet_head"], label="Enhanced jet head (100/0)"),
    ]
    for handles, y in ((refiners, .973), (controls, .922)):
        fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, y),
                   ncols=len(handles), frameon=False, fontsize=9, columnspacing=1.15,
                   handlelength=1.55, handletextpad=.55, borderpad=0, borderaxespad=0)

    annotations = []
    for index, (ax, title, lower, tick_step) in enumerate(
        zip(axes, data["working_points"], Y_MINIMA, Y_TICK_STEPS, strict=True)
    ):
        positions, ticks, bounds, value_labels = [], [], [], []
        start = 0
        for group in data["groups"]:
            bars = group["bars"]
            label = group["label"]
            spacing = 1.18 if label == "122k baseline" else 1
            for offset, bar in enumerate(bars):
                x = start + offset * spacing
                values = bar["working_points"][index]
                mean, sample_sd = values["mean"], values["sample_sd"]
                model_type = bar["model_type"]
                style = (
                    {"facecolor": MODEL_COLORS[label], "edgecolor": "none"}
                    if model_type == "refiner" else TRANSFORMER_STYLES[model_type]
                )
                ax.bar(x, mean, width=BAR_WIDTH, linewidth=.75, yerr=sample_sd, capsize=2.4,
                       **style, error_kw={"ecolor": TEXT_COLOR, "elinewidth": .85, "capthick": .85})
                value_labels.append(ax.annotate(
                    f"{mean:.2f}", (x, mean + sample_sd), xytext=(0, 3),
                    textcoords="offset points", ha="center", va="bottom", fontsize=9.5,
                ))
                positions.append(x)
                ticks.append(bar["label"])
                bounds.extend((mean - sample_sd, mean + sample_sd))

            end = start + (len(bars) - 1) * spacing
            if ax is axes[-1]:
                ax.plot((start - BAR_WIDTH / 2, end + BAR_WIDTH / 2), (-.20, -.20),
                        transform=ax.get_xaxis_transform(), clip_on=False, color="#C5CDD4", lw=.6)
                ax.text((start + end) / 2, -.238, label, ha="center", va="top", fontsize=10,
                        transform=ax.get_xaxis_transform())
            start = end + 1.95

        if min(bounds) < lower:
            raise ValueError(f"Lower y-limit clips an error bar for {title}")
        upper = max(bounds)
        ax.set_ylim(lower, upper + (upper - lower) * .30)
        ax.set_title(title, loc="left", fontsize=11.5, pad=7)
        ax.tick_params(axis="x", labelsize=10, length=0, pad=5)
        ax.tick_params(axis="y", labelsize=10.5, length=3, width=.7)
        ax.yaxis.set_major_locator(MultipleLocator(tick_step))
        ax.grid(axis="y", color="#E5E9ED", linewidth=.5)
        ax.set_axisbelow(True)
        if ax is axes[-1]:
            ax.set_xlim(-.76, positions[-1] + .76)
            ax.set_xticks(positions, ticks)
        annotations.append(value_labels)

    space_value_labels(fig, annotations)
    return fig
