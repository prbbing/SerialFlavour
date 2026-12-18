"""Jet-flavour metrics and auditable prediction artifacts."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np


JET_CLASS_NAMES = ("b-jet", "c-jet", "light-jet")


def _binary_roc_counts(binary, scores):
    """Count positive and negative passes at each distinct score threshold."""
    order = np.argsort(-scores, kind="stable")
    scores, binary = scores[order], binary[order].astype(bool)
    if not len(scores):
        return np.zeros(1, dtype=np.int64), np.zeros(1, dtype=np.int64)
    ends = np.r_[np.flatnonzero(scores[1:] != scores[:-1]), len(scores) - 1]
    true_positives = np.r_[0, np.cumsum(binary)[ends]]
    false_positives = np.r_[0, ends + 1] - true_positives
    return false_positives, true_positives


def _auc_from_counts(false_positives, true_positives):
    negatives, positives = int(false_positives[-1]), int(true_positives[-1])
    if positives == 0 or negatives == 0:
        raise ValueError("AUC requires both signal and background samples")
    # Count wins and half the ties in each equal-score group.
    wins = np.dot(np.diff(true_positives),
                  negatives - false_positives[1:] + 0.5 * np.diff(false_positives))
    return float(wins / (positives * negatives))


def b_discriminant(probabilities):
    denominator = 0.2 * probabilities[:, 1] + 0.8 * probabilities[:, 2]
    return np.log(
        np.clip(probabilities[:, 0], 1e-12, None)
        / np.clip(denominator, 1e-12, None))


def c_discriminant(probabilities):
    denominator = 0.3 * probabilities[:, 0] + 0.7 * probabilities[:, 2]
    return np.log(
        np.clip(probabilities[:, 1], 1e-12, None)
        / np.clip(denominator, 1e-12, None))


def _signal_thresholds(signal_scores, efficiencies):
    return np.quantile(signal_scores, 1.0 - efficiencies)


def _binary_metrics(y, score, signal, background, efficiency, prefix, roc_curves):
    selected = np.isin(y, (signal, background))
    binary = (y[selected] == signal).astype(np.int64)
    values = score[selected]
    signal_values = values[binary == 1]
    threshold = float(_signal_thresholds(signal_values, efficiency))
    passed = int(np.count_nonzero(values[binary == 0] >= threshold))
    false_positives, true_positives = _binary_roc_counts(binary, values)
    background_count = int(false_positives[-1])
    auc = _auc_from_counts(false_positives, true_positives)
    if roc_curves is not None:
        roc_curves[signal, background] = (
            false_positives / background_count, true_positives / true_positives[-1])
    return {
        f"{prefix}_auc": auc,
        f"{prefix}_rejection": (
            None if passed == 0 else float(background_count / passed)),
        f"{prefix}_zero_background_pass": passed == 0,
        f"{prefix}_background_pass": passed,
        f"{prefix}_background_total": background_count,
    }


def _normalize_probabilities(probabilities):
    probabilities = np.clip(np.asarray(probabilities, dtype=np.float64), 1e-12, None)
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    return probabilities


def _evaluation_inputs(y, probabilities):
    y = np.asarray(y, dtype=np.int64)
    probabilities = np.asarray(probabilities)
    if probabilities.shape != (len(y), 3):
        raise ValueError("probabilities must have shape (n_jets, 3)")
    if np.any((y < 0) | (y > 2)):
        raise ValueError("labels must be in {0, 1, 2}")
    return y, _normalize_probabilities(probabilities)


def _discriminants(probabilities):
    return {signal: discriminant(probabilities)
            for signal, _, _, _, discriminant in REJECTION_SPECS}


def _probability_metrics(y, probabilities, scores, roc_curves=None):
    result = {
        "accuracy": float(np.mean(y == probabilities.argmax(1))),
        "cross_entropy": float(-np.mean(np.log(probabilities[np.arange(len(y)), y]))),
    }
    for signal, backgrounds, _, efficiency, _ in REJECTION_SPECS:
        for background in backgrounds:
            result.update(_binary_metrics(
                y, scores[signal], signal, background, efficiency,
                working_point_name(signal, background, efficiency), roc_curves))
    return result


def probability_metrics(y, probabilities):
    y, probabilities = _evaluation_inputs(y, probabilities)
    return _probability_metrics(y, probabilities, _discriminants(probabilities))


REJECTION_SPECS = (
    (0, (1, 2), np.round(np.linspace(0.60, 1.00, 81), 6), 0.70, b_discriminant),
    (1, (0, 2), np.round(np.linspace(0.10, 0.40, 61), 6), 0.30, c_discriminant),
)



def working_point_name(signal, background, efficiency):
    signal_name = JET_CLASS_NAMES[signal].removesuffix("-jet")
    background_name = JET_CLASS_NAMES[background].removesuffix("-jet")
    return f"{signal_name}_vs_{background_name}_at_{signal_name}{round(efficiency * 100)}"


def finite_or_none(value):
    value = float(value)
    return value if np.isfinite(value) else None


def _rejection_curve(signal_scores, background_scores, efficiencies):
    efficiencies = np.asarray(efficiencies, dtype=np.float64)
    rejection = np.full(len(efficiencies), np.nan, dtype=np.float64)
    passed = np.zeros(len(efficiencies), dtype=np.int64)
    actual_efficiency = np.full(len(efficiencies), np.nan, dtype=np.float64)
    thresholds = np.full(len(efficiencies), np.nan, dtype=np.float64)
    if not len(signal_scores) or not len(background_scores):
        return {
            "target_signal_efficiency": efficiencies,
            "actual_signal_efficiency": actual_efficiency,
            "threshold": thresholds,
            "background_pass": passed,
            "background_total": int(len(background_scores)),
            "rejection": rejection,
        }
    thresholds = _signal_thresholds(signal_scores, efficiencies)
    signal_pass = len(signal_scores) - np.searchsorted(
        signal_scores, thresholds, side="left")
    actual_efficiency = signal_pass / len(signal_scores)
    passed = len(background_scores) - np.searchsorted(
        background_scores, thresholds, side="left")
    rejection = np.divide(
        float(len(background_scores)), passed,
        out=rejection, where=passed > 0)
    return {
        "target_signal_efficiency": efficiencies,
        "actual_signal_efficiency": actual_efficiency,
        "threshold": thresholds,
        "background_pass": passed,
        "background_total": int(len(background_scores)),
        "rejection": rejection,
    }


def _rejection_curves(labels, scores):
    curves = {}
    for signal, backgrounds, efficiencies, _, _ in REJECTION_SPECS:
        score = scores[signal]
        signal_scores = np.sort(score[labels == signal])
        for background in backgrounds:
            background_scores = np.sort(score[labels == background])
            curves[signal, background] = _rejection_curve(
                signal_scores, background_scores, efficiencies)
    return curves


def rejection_curves(labels, probabilities):
    """Compute only the four rejection curves on one held-out sample."""
    return _rejection_curves(
        np.asarray(labels, dtype=np.int64), _discriminants(_normalize_probabilities(probabilities)))


@dataclass(frozen=True)
class JetEvaluation:
    metrics: dict
    discriminants: dict
    roc_curves: dict
    rejection: dict


def evaluate_jet_predictions(y, probabilities):
    """Compute metrics and curves once from the same per-model discriminants."""
    y, probabilities = _evaluation_inputs(y, probabilities)
    scores = _discriminants(probabilities)
    roc_curves = {}
    metrics = _probability_metrics(y, probabilities, scores, roc_curves)
    return JetEvaluation(metrics, scores, roc_curves, _rejection_curves(y, scores))


def write_prediction_result(
        directory, *, model_name, split, y, probabilities,
        source_index, event_number, metrics, metadata=None, auxiliary_metrics=None):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    np.savez(
        directory / "test_predictions.npz", y=y, probabilities=probabilities,
        source_index=source_index, event_number=event_number)
    payload = {
        "model": model_name,
        "split": split,
        "n_jets": int(len(y)),
        "class_counts": {
            "b-jet": int(np.count_nonzero(y == 0)),
            "c-jet": int(np.count_nonzero(y == 1)),
            "light-jet": int(np.count_nonzero(y == 2)),
        },
        "metric_definition": {
            "b_discriminant": "log(p_b / (0.2*p_c + 0.8*p_light))",
            "b_working_point": 0.70,
            "c_discriminant": "log(p_c / (0.3*p_b + 0.7*p_light))",
            "c_working_point": 0.30,
            "zero_background_pass": "rejection stored as null finite-sample lower bound",
        },
        "metrics": metrics,
        "metadata": metadata or {},
    }
    if auxiliary_metrics is not None:
        payload["auxiliary_tasks"] = auxiliary_metrics
    (directory / "metrics.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8")
    return payload


def build_upstream_rejection_scan(directory, *, curves=None):
    """Build a standalone scan from a completed upstream Y evaluation."""
    prediction = directory / "test_predictions.npz"
    metrics = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
    manifest = json.loads(
        (directory / "evaluation_manifest.json").read_text(encoding="utf-8"))
    if "upstream_seed" not in manifest:
        manifest["upstream_seed"] = manifest["parallel_seed"]
    if "upstream_checkpoint" not in manifest:
        manifest["upstream_checkpoint"] = manifest["parallel_checkpoint"]
    with np.load(prediction, allow_pickle=False) as data:
        y = data["y"]
        probabilities = data["probabilities"]
        if (probabilities.shape != (len(y), 3)
                or not np.isfinite(probabilities).all()
                or np.any(probabilities < 0)
                or not np.allclose(probabilities.sum(1), 1, atol=1e-5)
                or np.any(~np.isin(y, [0, 1, 2]))):
            raise ValueError(f"Invalid predictions: {prediction}")
        identity = {
            key: hashlib.sha256(np.ascontiguousarray(data[key]).tobytes()).hexdigest()
            for key in ("y", "source_index", "event_number")
        }
    if metrics["n_jets"] != len(y) or manifest["split"] != "y_test":
        raise ValueError(f"Prediction/metadata mismatch: {directory}")
    if curves is None:
        curves = rejection_curves(y, probabilities)
    payload = {
        "model": "upstream",
        "study_name": manifest["study_name"],
        "upstream_seed": manifest["upstream_seed"],
        "split": "y_test",
        "n_jets": len(y),
        "class_counts": metrics["class_counts"],
        "definition": {
            "signal_threshold": "Y-test signal-score quantile at each target efficiency; score >= threshold.",
            "quantile_method": "numpy.quantile default linear interpolation",
            "rejection": "background_total / background_pass",
            "zero_background_pass": "upstream_rejection is null rather than capped",
            "seed_aggregation": "none; one upstream seed per file",
            "b_discriminant": "log(p_b / (0.2*p_c + 0.8*p_light))",
            "c_discriminant": "log(p_c / (0.3*p_b + 0.7*p_light))",
            "probability_clip_min": 1e-12,
            "efficiency_grids": {
                "b-jet": {"start": 0.60, "stop": 1.00, "step": 0.005, "points": 81},
                "c-jet": {"start": 0.10, "stop": 0.40, "step": 0.005, "points": 61},
            },
        },
        "provenance": {
            "prediction_file": str(prediction.resolve()),
            "prediction_sha256": hashlib.sha256(prediction.read_bytes()).hexdigest(),
            "evaluation_manifest": str((directory / "evaluation_manifest.json").resolve()),
            "upstream_checkpoint": manifest["upstream_checkpoint"],
            "experiment_config_sha256": manifest["experiment_config_sha256"],
            "split_index_sha256": manifest["feature_cache"]["split_index_sha256"],
            "sample_array_sha256": identity,
            "scan_implementation": "src.evaluation.jet_metrics.rejection_curves",
        },
        "curves": [],
    }
    for signal, backgrounds, efficiencies, working_point, _ in REJECTION_SPECS:
        for background in backgrounds:
            curve = curves[signal, background]
            for index, efficiency in enumerate(efficiencies):
                payload["curves"].append({
                    "signal": JET_CLASS_NAMES[signal],
                    "background": JET_CLASS_NAMES[background],
                    "target_signal_efficiency": float(efficiency),
                    "upstream_actual_signal_efficiency": finite_or_none(curve["actual_signal_efficiency"][index]),
                    "upstream_threshold": finite_or_none(curve["threshold"][index]),
                    "upstream_rejection": finite_or_none(curve["rejection"][index]),
                    "upstream_background_pass": int(curve["background_pass"][index]),
                    "upstream_background_total": curve["background_total"],
                    "upstream_zero_background_pass": bool(curve["background_pass"][index] == 0),
                })
            wp_index = int(np.flatnonzero(np.isclose(efficiencies, working_point))[0])
            prefix = working_point_name(signal, background, working_point)
            for suffix, value in (
                    ("background_pass", int(curve["background_pass"][wp_index])),
                    ("background_total", curve["background_total"]),
                    ("rejection", finite_or_none(curve["rejection"][wp_index]))):
                if metrics["metrics"][prefix + "_" + suffix] != value:
                    raise ValueError(f"Working-point mismatch: {directory}: {prefix}_{suffix}")
    if len(payload["curves"]) != 284:
        raise ValueError(f"Incomplete scan: {directory}")
    return payload
