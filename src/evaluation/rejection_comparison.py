"""Paired rejection curves and aggregation across downstream and upstream seeds."""

import json
from pathlib import Path

import numpy as np

from src.pipeline.data import write_json_atomic
from src.evaluation.jet_metrics import JET_CLASS_NAMES, REJECTION_SPECS, finite_or_none
from src.evaluation.evaluation_plots import plot_rejection_curves


def _rejection_ratio(downstream, upstream):
    return np.divide(
        downstream, upstream, out=np.full_like(upstream, np.nan, dtype=np.float64),
        where=np.isfinite(downstream) & np.isfinite(upstream) & (upstream != 0))


def comparison_curves(upstream_curves, downstream_curves):
    """Pair two precomputed model curves on the same Y-test sample."""
    curves = {}
    for signal, backgrounds, _, working_point, _ in REJECTION_SPECS:
        for background in backgrounds:
            upstream = upstream_curves[signal, background]
            downstream = downstream_curves[signal, background]
            curves[signal, background] = {
                "upstream": upstream, "downstream": downstream,
                "ratio": _rejection_ratio(downstream["rejection"], upstream["rejection"]),
                "working_point": working_point,
            }
    return curves


def _mean_comparison_curves(curve_sets):
    """Average rejection curves bin-by-bin; ratios derive from those means."""
    if not curve_sets:
        raise ValueError("cannot average an empty set of rejection curves")
    averaged = {}
    for key in curve_sets[0]:
        upstream = np.asarray(
            [curves[key]["upstream"]["rejection"] for curves in curve_sets],
            dtype=np.float64)
        downstream = np.asarray(
            [curves[key]["downstream"]["rejection"] for curves in curve_sets],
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

        upstream_mean = finite_mean(upstream)
        downstream_mean = finite_mean(downstream)
        averaged[key] = {
            "upstream": {"rejection": upstream_mean, "rejection_std": sample_sd(upstream)},
            "downstream": {"rejection": downstream_mean, "rejection_std": sample_sd(downstream)},
            "ratio": _rejection_ratio(downstream_mean, upstream_mean),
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
            upstream = np.asarray([
                row["upstream_rejection"] if "upstream_rejection" in row else row["parallel_rejection"]
                for row in values], dtype=np.float64)
            downstream = np.asarray([
                row["downstream_rejection"] if "downstream_rejection" in row else row["dnn_rejection"]
                for row in values], dtype=np.float64)
            curves[signal, background] = {
                "upstream": {"rejection": upstream},
                "downstream": {"rejection": downstream},
                "ratio": _rejection_ratio(downstream, upstream),
                "working_point": working_point,
            }
    return curves


def _comparison_payload(curves, aggregation):
    payload = {
        "definition": {
            "signal_threshold": "Each model uses its Y-test signal-score quantile at every target efficiency.",
            "rejection": "background_total / background_pass",
            "ratio": "Downstream rejection / upstream rejection at the same target efficiency",
            "zero_background_pass": "rejection and ratio are null rather than capped",
            "seed_aggregation": aggregation,
        },
        "curves": [],
    }
    for signal, backgrounds, efficiencies, _, _ in REJECTION_SPECS:
        for background in backgrounds:
            item = curves[signal, background]
            upstream, downstream, ratio = item["upstream"], item["downstream"], item["ratio"]
            for index, efficiency in enumerate(efficiencies):
                row = {
                    "signal": JET_CLASS_NAMES[signal],
                    "background": JET_CLASS_NAMES[background],
                    "target_signal_efficiency": float(efficiency),
                    "upstream_rejection": finite_or_none(upstream["rejection"][index]),
                    "downstream_rejection": finite_or_none(downstream["rejection"][index]),
                    "downstream_to_upstream_ratio": finite_or_none(ratio[index]),
                }
                if "rejection_std" in upstream:
                    row["upstream_rejection_sample_sd"] = finite_or_none(
                        upstream["rejection_std"][index])
                    row["downstream_rejection_sample_sd"] = finite_or_none(
                        downstream["rejection_std"][index])
                if "background_pass" in upstream:
                    row["upstream_background_pass"] = int(upstream["background_pass"][index])
                    row["downstream_background_pass"] = int(downstream["background_pass"][index])
                payload["curves"].append(row)
    return payload


def write_rejection_comparison(
        curves, directory, *, title="Y-test rejection: upstream Transformer vs downstream refiner",
        aggregation="none; this artifact compares one paired seed",
        scales=("linear", "log"), artifact_stem="rejection_comparison"):
    """Publish plots and numerical data for one comparison."""
    images = plot_rejection_curves(
        curves, directory, title=title, scales=scales, artifact_stem=artifact_stem)
    filename = f"{artifact_stem}.json"
    write_json_atomic(directory / filename, _comparison_payload(curves, aggregation))
    return {**images, "data_json": filename}


def write_downstream_seed_mean(run, directory, curve_sets):
    return write_rejection_comparison(
        _mean_comparison_curves(curve_sets), directory,
        title=f"Y-test rejection: upstream seed {run.seed} vs downstream mean",
        aggregation=("Downstream rejection is the bin-wise mean over "
                     f"{len(curve_sets)} downstream seeds, paired with one upstream seed."),
        scales=("log",), artifact_stem="rejection_comparison_downstream_seed_mean")


def write_upstream_seed_mean(study, recipes):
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
        per_upstream_seed = [
            _mean_comparison_curves([_read_comparison_curves(path) for path in paths])
            for paths in groups
        ]
        for run, paths in zip(study.seeds, groups, strict=True):
            # A resumed run can evaluate only the missing seeds. Rebuild their
            # mean from the complete set of saved curves.
            target = paths[0].parent.parent
            output = target / "rejection_comparison_downstream_seed_mean.json"
            if not output.exists() or any(p.stat().st_mtime_ns > output.stat().st_mtime_ns for p in paths):
                write_downstream_seed_mean(run, target, [_read_comparison_curves(p) for p in paths])
        directory = study.evaluation_results_directory / recipe
        directory.mkdir(parents=True, exist_ok=True)
        write_rejection_comparison(
            _mean_comparison_curves(per_upstream_seed), directory,
            title="Y-test rejection: upstream and downstream seed means",
            aggregation=("Upstream is the bin-wise mean over "
                         f"{len(study.seeds)} upstream seeds. Downstream rejection is the equal-weight "
                         f"mean over their {len(study.downstream_seeds)} downstream seeds."),
            scales=("log",), artifact_stem="rejection_comparison_upstream_seed_mean")
