"""Reusable non-interactive plots for locked-Y evaluation artifacts."""

from pathlib import Path

import numpy as np

from src.evaluation.jet_metrics import JET_CLASS_NAMES, REJECTION_SPECS


_JET_COLOURS = {"b-jet": "#1f77b4", "c-jet": "#ff7f0e", "light-jet": "#2ca02c"}


def _plot_discriminant(plt, score, labels, signal, roc_curves, output, stem):
    figure, (distribution_axis, roc_axis) = plt.subplots(1, 2, figsize=(12, 4.5))
    figure.suptitle(f"{JET_CLASS_NAMES[signal]} discriminant on locked Y", fontweight="bold")
    finite = np.isfinite(score)
    limit = max(float(np.percentile(np.abs(score[finite]), 99)), 1e-12)
    for index, name in enumerate(JET_CLASS_NAMES):
        distribution_axis.hist(score[finite & (labels == index)], bins=80,
                               range=(-limit, limit), density=True, histtype="step",
                               linewidth=1.5, color=_JET_COLOURS[name], label=name)
    distribution_axis.set(xlabel="log(signal probability / weighted background)", ylabel="Density")
    distribution_axis.legend(fontsize=7)
    for (foreground, background), (false_positive, true_positive) in roc_curves.items():
        if foreground == signal:
            roc_axis.plot(true_positive, false_positive, linewidth=1.5,
                          color=_JET_COLOURS[JET_CLASS_NAMES[background]],
                          label=f"vs {JET_CLASS_NAMES[background]}")
    roc_axis.set(xlabel=f"{JET_CLASS_NAMES[signal]} efficiency", ylabel="Background rate",
                 yscale="log", ylim=(1e-4, 1.0))
    roc_axis.legend(fontsize=8)
    roc_axis.grid(True, which="both", linestyle="--", alpha=0.3)
    figure.tight_layout()
    figure.savefig(Path(output) / f"{stem}_discriminant_roc.png", dpi=150, bbox_inches="tight")
    plt.close(figure)


def plot_jet_evaluation(labels, probabilities, evaluation, output_directory):
    """Write jet-probability, b-discriminant, and c-discriminant diagnostic plots."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_directory = Path(output_directory)
    labels, probabilities = np.asarray(labels), np.asarray(probabilities)
    figure, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    figure.suptitle("Jet output probabilities on locked Y", fontweight="bold")
    for predicted, axis in enumerate(axes):
        for truth, name in enumerate(JET_CLASS_NAMES):
            axis.hist(probabilities[labels == truth, predicted], bins=50, range=(0, 1),
                      density=True, histtype="step", linewidth=1.5,
                      color=_JET_COLOURS[name], label=name)
        axis.set(title=f"P({JET_CLASS_NAMES[predicted]})", xlabel="Probability", ylabel="Density")
    axes[0].legend(fontsize=7)
    figure.tight_layout()
    figure.savefig(output_directory / "output_probabilities.png", dpi=150, bbox_inches="tight")
    plt.close(figure)
    for signal, stem in ((0, "b"), (1, "c")):
        _plot_discriminant(
            plt, evaluation.discriminants[signal], labels, signal,
            evaluation.roc_curves, output_directory, stem)


def plot_rejection_curves(curves, output_directory, *, title,
                           scales=("linear", "log"),
                           artifact_stem="rejection_comparison"):
    """Render one paired comparison, optionally from bin-wise seed averages."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_directory = Path(output_directory)
    images = []
    for scale in scales:
        figure = plt.figure(figsize=(13, 11.5))
        outer = figure.add_gridspec(
            2, 2, left=0.08, right=0.98, bottom=0.10, top=0.88,
            hspace=0.32, wspace=0.23)
        figure.suptitle(title, fontweight="bold", y=0.97)
        figure.text(0.08, 0.925, "Thresholds are set independently for each model at every target signal efficiency.", fontsize=10)
        first_axis = None
        for signal, backgrounds, efficiencies, _, _ in REJECTION_SPECS:
            for column, background in enumerate(backgrounds):
                item = curves[signal, background]
                inner = outer[signal, column].subgridspec(2, 1, height_ratios=(3, 1), hspace=0.06)
                axis = figure.add_subplot(inner[0])
                ratio_axis = figure.add_subplot(inner[1], sharex=axis)
                if first_axis is None:
                    first_axis = axis
                for stage, label, colour, style in (
                        ("upstream", "Upstream Transformer", "#1f77b4", "-"),
                        ("downstream", "Downstream refiner", "#ff7f0e", "--")):
                    model = item[stage]
                    rejection = model["rejection"]
                    axis.plot(efficiencies, rejection, color=colour,
                              linestyle=style, linewidth=1.7, label=label)
                    if "rejection_std" in model:
                        lower = np.maximum(1, rejection - model["rejection_std"])
                        axis.fill_between(
                            efficiencies, lower, rejection + model["rejection_std"],
                            color=colour, alpha=0.18, linewidth=0)
                axis.axvline(item["working_point"], color="#666666", linestyle=":", linewidth=0.9)
                axis.set(title=f"{JET_CLASS_NAMES[signal]} tagging: {JET_CLASS_NAMES[background]} rejection",
                         ylabel=rf"$R_{{{JET_CLASS_NAMES[background]}}}=1/\epsilon$",
                         xlim=(efficiencies[0], efficiencies[-1]), yscale=scale)
                axis.set_ylim(bottom=1 if scale == "log" else 0)
                axis.tick_params(axis="x", labelbottom=False)
                axis.grid(axis="y", color="#dddddd", linewidth=0.5, alpha=0.7)
                ratio_axis.plot(efficiencies, item["ratio"], color="#ff7f0e", linewidth=1.5)
                ratio_axis.axhline(1, color="#555555", linestyle="--", linewidth=1)
                ratio_axis.axvline(item["working_point"], color="#666666", linestyle=":", linewidth=0.9)
                ratio_axis.set(xlabel=rf"$\epsilon_{{{JET_CLASS_NAMES[signal]}}}$ (signal efficiency)",
                               ylabel="Downstream / upstream", xlim=(efficiencies[0], efficiencies[-1]))
                ratio_axis.grid(axis="y", color="#dddddd", linewidth=0.5, alpha=0.7)
                ratio_axis.yaxis.set_major_locator(plt.MaxNLocator(nbins=3))
                ratio_axis.margins(y=0.15)
        handles, names = first_axis.get_legend_handles_labels()
        figure.legend(handles, names, loc="upper center", bbox_to_anchor=(0.5, 0.905), ncol=2, frameon=False)
        figure.text(0.08, 0.045, "Ratio > 1 means the refiner has higher rejection. Missing points indicate zero background passing the threshold.", fontsize=9)
        figure.text(0.08, 0.022, "Vertical dotted lines: b70 and c30. Shading is seed sample SD (ddof=1); ratio is linear.", fontsize=9)
        filename = f"{artifact_stem}_{scale}.png"
        figure.savefig(output_directory / filename, dpi=150, bbox_inches="tight")
        plt.close(figure)
        images.append(filename)
    return {f"{scale}_png": filename for scale, filename in zip(scales, images)}
