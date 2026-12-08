"""Paired rejection curves and aggregation across downstream and upstream seeds."""

import json
from pathlib import Path

import numpy as np

from src.io import write_json_atomic
from src.parallel_refine.metrics import JET_CLASS_NAMES, REJECTION_SPECS, finite_or_none
from src.parallel_refine.plotting import plot_rejection_curves


def _rejection_ratio(dnn, parallel):
    return np.divide(
        dnn, parallel, out=np.full_like(parallel, np.nan, dtype=np.float64),
        where=np.isfinite(dnn) & np.isfinite(parallel) & (parallel != 0))


def comparison_curves(parallel_curves, dnn_curves):
    """Pair two precomputed model curves on the same Y-test sample."""
    curves = {}
    for signal, backgrounds, _, working_point, _ in REJECTION_SPECS:
        for background in backgrounds:
            parallel = parallel_curves[signal, background]
            dnn = dnn_curves[signal, background]
            curves[signal, background] = {
                "parallel": parallel, "dnn": dnn,
                "ratio": _rejection_ratio(dnn["rejection"], parallel["rejection"]),
                "working_point": working_point,
            }
    return curves


def _mean_comparison_curves(curve_sets):
    """Average rejection curves bin-by-bin; ratios derive from those means."""
    if not curve_sets:
        raise ValueError("cannot average an empty set of rejection curves")
    averaged = {}
    for key in curve_sets[0]:
        parallel = np.asarray(
            [curves[key]["parallel"]["rejection"] for curves in curve_sets],
            dtype=np.float64)
        dnn = np.asarray(
            [curves[key]["dnn"]["rejection"] for curves in curve_sets],
            dtype=np.float64)
        def finite_mean(values):
            count = np.isfinite(values).sum(axis=0)
            return np.divide(
                np.nansum(values, axis=0), count,
                out=np.full(values.shape[1], np.nan), where=count > 0)

        def sample_sd(values):
            count = np.isfinite(values).sum(axis=0)
            centered = values - finite_mean(values)
            return np.sqrt(np.divide(
                np.nansum(centered ** 2, axis=0), count - 1,
                out=np.full(values.shape[1], np.nan), where=count > 1))

        parallel_mean = finite_mean(parallel)
        dnn_mean = finite_mean(dnn)
        averaged[key] = {
            "parallel": {"rejection": parallel_mean,
                         "rejection_std": sample_sd(parallel)},
            "dnn": {"rejection": dnn_mean, "rejection_std": sample_sd(dnn)},
            "ratio": _rejection_ratio(dnn_mean, parallel_mean),
            "working_point": curve_sets[0][key]["working_point"],
        }
    return averaged


def _read_comparison_curves(path):
    """Load the rejection arrays needed to make a seed-mean comparison plot."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = {(row["signal"], row["background"]): [] for row in payload["curves"]}
    for row in payload["curves"]:
        rows[row["signal"], row["background"]].append(row)
    curves = {}
    for signal, backgrounds, efficiencies, working_point, _ in REJECTION_SPECS:
        for background in backgrounds:
            values = rows.get((JET_CLASS_NAMES[signal], JET_CLASS_NAMES[background]), [])
            if len(values) != len(efficiencies):
                raise ValueError(f"{path}: incomplete rejection curve")
            if not np.allclose(
                    [row["target_signal_efficiency"] for row in values], efficiencies):
                raise ValueError(f"{path}: unexpected rejection efficiency grid")
            parallel = np.asarray(
                [np.nan if row["parallel_rejection"] is None else row["parallel_rejection"]
                 for row in values], dtype=np.float64)
            dnn = np.asarray(
                [np.nan if row["dnn_rejection"] is None else row["dnn_rejection"]
                 for row in values], dtype=np.float64)
            curves[signal, background] = {
                "parallel": {"rejection": parallel},
                "dnn": {"rejection": dnn},
                "ratio": _rejection_ratio(dnn, parallel),
                "working_point": working_point,
            }
    return curves


def _comparison_payload(curves, aggregation):
    payload = {
        "definition": {
            "signal_threshold": "Each model uses its Y-test signal-score quantile at every target efficiency.",
            "rejection": "background_total / background_pass",
            "ratio": "DNN rejection / Parallel rejection at the same target efficiency",
            "zero_background_pass": "rejection and ratio are null rather than capped",
            "seed_aggregation": aggregation,
        },
        "curves": [],
    }
    for signal, backgrounds, efficiencies, _, _ in REJECTION_SPECS:
        for background in backgrounds:
            item = curves[signal, background]
            parallel, dnn, ratio = item["parallel"], item["dnn"], item["ratio"]
            for index, efficiency in enumerate(efficiencies):
                row = {
                    "signal": JET_CLASS_NAMES[signal],
                    "background": JET_CLASS_NAMES[background],
                    "target_signal_efficiency": float(efficiency),
                    "parallel_rejection": finite_or_none(parallel["rejection"][index]),
                    "dnn_rejection": finite_or_none(dnn["rejection"][index]),
                    "dnn_to_parallel_ratio": finite_or_none(ratio[index]),
                }
                if "rejection_std" in parallel:
                    row["parallel_rejection_sample_sd"] = finite_or_none(
                        parallel["rejection_std"][index])
                    row["dnn_rejection_sample_sd"] = finite_or_none(
                        dnn["rejection_std"][index])
                if "background_pass" in parallel:
                    row["parallel_background_pass"] = int(parallel["background_pass"][index])
                    row["dnn_background_pass"] = int(dnn["background_pass"][index])
                payload["curves"].append(row)
    return payload


def write_rejection_comparison(
        curves, directory, *, title="Locked Y rejection: Parallel vs DNN",
        aggregation="none; this artifact compares one paired seed",
        scales=("linear", "log"), artifact_stem="rejection_comparison"):
    """Publish plots and numerical data for one comparison."""
    images = plot_rejection_curves(
        curves, directory, title=title, scales=scales, artifact_stem=artifact_stem)
    filename = f"{artifact_stem}.json"
    write_json_atomic(directory / filename, _comparison_payload(curves, aggregation))
    return {**images, "data_json": filename}


def write_dnn_seed_mean(run, directory, curve_sets):
    return write_rejection_comparison(
        _mean_comparison_curves(curve_sets), directory,
        title=f"Locked Y rejection: Parallel seed {run.seed} vs mean DNN",
        aggregation=("DNN rejection is the bin-wise mean over "
                     f"{len(curve_sets)} downstream seeds; Parallel is the paired seed."),
        scales=("log",), artifact_stem="rejection_comparison_dnn_seed_mean")


def write_parallel_seed_mean(study, recipes):
    """Require all seed comparisons before publishing any aggregate."""
    by_recipe = {
        recipe: [
            [study.evaluation_directory(run, recipe, seed) / "rejection_comparison.json"
             for seed in study.downstream_seeds]
            for run in study.seeds
        ]
        for recipe in recipes
    }
    missing = [path for groups in by_recipe.values() for paths in groups
               for path in paths if not path.is_file()]
    if missing:
        details = "\n".join(str(path.relative_to(study.output_directory)) for path in missing[:8])
        additional = f"\n... and {len(missing) - 8} more" if len(missing) > 8 else ""
        raise FileNotFoundError(
            f"Missing {len(missing)} per-seed rejection comparison(s):\n{details}{additional}")

    for recipe, groups in by_recipe.items():
        per_parallel_seed = [
            _mean_comparison_curves([_read_comparison_curves(path) for path in paths])
            for paths in groups
        ]
        directory = study.evaluation_results_directory / recipe
        directory.mkdir(parents=True, exist_ok=True)
        write_rejection_comparison(
            _mean_comparison_curves(per_parallel_seed), directory,
            title="Locked Y rejection: mean Parallel vs mean DNN",
            aggregation=("Parallel is the bin-wise mean over "
                         f"{len(study.seeds)} Parallel seeds; DNN is the equal-weight "
                         f"mean over their {len(study.downstream_seeds)} downstream seeds."),
            scales=("log",), artifact_stem="rejection_comparison_parallel_seed_mean")
