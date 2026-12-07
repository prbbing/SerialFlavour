"""Plot 3M light-jet rejection for models with similar parameter budgets."""

import argparse
import json
from pathlib import Path
from statistics import mean, stdev
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipeline_common import model_name, refiner_output_id


ROOT = Path(__file__).resolve().parents[3]
PREPARED_GROUPS = ROOT / "plots/data/prepared/light_rejection_3m_parameter_budget_bars.json"
STEM = "light_rejection_3m_parameter_budget_bars"
BASE = "experiment1_ex_v2_p122k_n3m_a075_b025"
WORKING_POINTS = (
    ("b_light_70", "b-jet", 0.70, r"$b$-jet efficiency 70%"),
    ("b_light_85", "b-jet", 0.85, r"$b$-jet efficiency 85%"),
    ("c_light_30", "c-jet", 0.30, r"$c$-jet efficiency 30%"),
)
COLORS = ("#8793A0", "#187586", "#BC4D23", "#7655A1")
Y_MINIMA = (450, 50, 55)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def refiner_results(results, study, recipe, model):
    path = results / study / "evaluation" / refiner_output_id(recipe) / "rejection_comparison_parallel_seed_mean.json"
    curves = read(path)["curves"]
    values = []
    for _, signal, efficiency, _ in WORKING_POINTS:
        row, = (row for row in curves if row["signal"] == signal
                and row["background"] == "light-jet"
                and abs(row["target_signal_efficiency"] - efficiency) < 1e-9)
        values.append((row[f"{model}_rejection"], row[f"{model}_rejection_sample_sd"]))
    return values


def width_results(width, wp_summary, b85_summary):
    rows = wp_summary["per_seed"][f"{width}K"]
    b85 = {row["seed"]: row for row in b85_summary["rows"] if str(row["model"]) == str(width)}
    if set(b85) != {1, 2, 3, 4, 5} or {row["seed"] for row in rows} != set(b85) or len(rows) != 5:
        raise ValueError(f"Incomplete width-scan results for {width}k")
    samples = [[row["b_vs_light_at_b70_rejection"] for row in rows],
               [row["light_b85"]["rejection"] for row in b85.values()],
               [row["c_vs_light_at_c30_rejection"] for row in rows]]
    return [(mean(values), stdev(values)) for values in samples]


def jet_head_results(results, width, test_identity):
    study = f"experiment2_jet_head_v2_p{width}k_n3m_a100_b000"
    summary = read(results / study / "analysis/upstream_rejection_summary.json")
    identity = summary["test_identity"]
    if (identity["sample_array_sha256"]["source_index"], identity["split_index_sha256"],
            summary["n_jets"]) != tuple(test_identity[:3]):
        raise ValueError(f"Y-test mismatch for {study}")
    return [(summary["working_points"][key]["mean"], summary["working_points"][key]["sample_sd"])
            for key, *_ in WORKING_POINTS]


def load_groups(results_dir=None):
    if results_dir is None:
        prepared = read(PREPARED_GROUPS)
        if prepared["schema_version"] != 1 or prepared["working_points"] != [
                key for key, *_ in WORKING_POINTS]:
            raise ValueError("Unexpected prepared parameter-budget schema")
        return [(model_name(label), rows) for label, rows in prepared["groups"]]

    e1 = results_dir / "parallel_refine_e1_ex_v2"
    e2 = results_dir / "parallel_refine_e2_v2"
    wp_summary = read(e2 / "analysis/width_scan_wp_summary.json")
    b85_summary = read(e2 / "analysis/width_scan_b85.json")
    identity, = wp_summary["shared_test_identities"]
    if b85_summary["test_identity_hashes"] != [identity[0]]:
        raise ValueError("Y-test mismatch between the width-scan summaries")
    wider = {width: width_results(width, wp_summary, b85_summary) for width in (122, 142, 164)}
    refiner_groups = (
        ("DNN-embed", BASE, "DNN-embed", "139k", 142, 139),
        ("DNN-ori-pair", BASE, "DNN-ori-pair", "146k", 142, 146),
        ("DNN-graph", BASE + "_graph107_comparison_v1", "DNN-graph", "163k", 164, 163),
    )
    groups = [("122k baseline", [
        ("75/25", 0, refiner_results(e1, BASE, "DNN-embed", "parallel")),
        ("100/0", 0, wider[122]),
    ])]
    for label, study, recipe, budget, width, jet_width in refiner_groups:
        groups.append((label, [
            (budget, 1, refiner_results(e1, study, recipe, "dnn")),
            (f"{width}k", 2, wider[width]),
            (f"{jet_width}k", 3, jet_head_results(e2, jet_width, identity)),
        ]))
    return groups


def make_figure(results_dir=None):
    groups = load_groups(results_dir)
    plt.rcParams.update({"font.size": 11, "pdf.fonttype": 42, "axes.spines.top": False,
                         "axes.spines.right": False})
    figure, axes = plt.subplots(3, 1, figsize=(11, 9), sharex=True)
    figure.subplots_adjust(left=0.09, right=0.98, top=0.87, bottom=0.14, hspace=0.36)
    figure.suptitle("3M jets · Light-jet rejection at similar parameter budgets",
                    fontsize=17, fontweight="bold", y=0.98)
    figure.legend(handles=[
        Patch(facecolor=color, label=label) for color, label in zip(COLORS, (
            "122k Transformer", "122k + refiner (75/25)",
            "Wider Transformer (100/0)", "Enhanced jet head (100/0)",
        ), strict=True)
    ], loc="upper center", bbox_to_anchor=(0.5, 0.94), frameon=False, ncol=4)
    positions, ticks, names, centers, columns = [], [], [], [], []
    start = 0
    for label, bars in groups:
        names.append(label)
        centers.append(start + (len(bars) - 1) / 2)
        for offset, (tick, color, values) in enumerate(bars):
            positions.append(start + offset)
            ticks.append(tick)
            columns.append((color, values))
        start += len(bars) + 0.8
    for index, (ax, (_, _, _, title)) in enumerate(zip(axes, WORKING_POINTS, strict=True)):
        averages, deviations = zip(*(values[index] for _, values in columns), strict=True)
        ax.bar(positions, averages, width=0.78, color=[COLORS[color] for color, _ in columns],
               yerr=deviations, capsize=3, error_kw={"ecolor": "#262C32", "lw": 1})
        for x, value, sd in zip(positions, averages, deviations, strict=True):
            ax.annotate(f"{value:.2f}", (x, value + sd), xytext=(0, 4),
                        textcoords="offset points", ha="center", va="bottom", fontsize=9)
        lower = Y_MINIMA[index]
        if min(value - sd for value, sd in zip(averages, deviations, strict=True)) < lower:
            raise ValueError(f"Lower y-limit clips an error bar for {title}")
        upper = max(value + sd for value, sd in zip(averages, deviations, strict=True))
        ax.set_ylim(lower, upper + (upper - lower) * 0.15)
        ax.set_title(title, loc="left", fontsize=12, fontweight="bold")
        ax.set_ylabel("Light-jet rejection")
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.grid(axis="y", color="#DFE3E8", linewidth=0.7)
        ax.set_axisbelow(True)
        ax.tick_params(axis="x", length=0)
    axes[-1].set_xticks(positions, ticks)
    for x, label in zip(centers, names, strict=True):
        axes[-1].text(x, -0.23, label, ha="center", va="top", fontsize=10, fontweight="bold",
                      transform=axes[-1].get_xaxis_transform())
    figure.text(0.5, 0.022, "Y-axes start above zero. Error bars show sample SD across five upstream seeds.",
                ha="center", fontsize=10, color="#454C53")
    return figure


def render(output_dir=ROOT / "plots/figure", *, results_dir=None):
    output_dir.mkdir(parents=True, exist_ok=True)
    figure = make_figure(results_dir)
    try:
        for extension in ("png", "pdf"):
            figure.savefig(output_dir / f"{STEM}.{extension}", dpi=300)
    finally:
        plt.close(figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "plots/figure")
    parser.add_argument("--results-dir", type=Path, help="Read existing evaluation summaries.")
    args = parser.parse_args()
    render(args.output_dir, results_dir=args.results_dir)
