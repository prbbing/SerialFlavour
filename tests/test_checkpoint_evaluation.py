"""Evaluate bundled checkpoints on a small held-out ATLAS JetSet sample."""

import argparse
from dataclasses import asdict
import json
import os
import subprocess
from pathlib import Path
from shutil import copytree
import sys

import h5py
import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import evaluate, generate_cache
from src.pipeline.data import (
    SPLIT_NAMES, ExperimentSplits, _hash, _normalization_path, _save_cache_atomic,
    _split_request, write_json_atomic)
from src.pipeline.experiment_config import (
    DEFAULT_EXPERIMENT_CONFIG, EXPERIMENT_CONFIG_DIR, active_upstream_config, load_study_config)


EXPERIMENTS = (
    DEFAULT_EXPERIMENT_CONFIG.stem,
    "3m_full_upstream_25_percent_reuse",
)
SEEDS = (1, 2)
SAMPLE = ROOT / "tests" / "jetset_y_test.h5"


def _prepare_y_test_sample(config, statistics):
    """Install a presplit JetSet sample and the matching A-train normalization."""
    with h5py.File(config.train_file, "r") as handle:
        events = handle["jets"]["eventNumber"][:]
        track_fields = list(handle.attrs["track_fields"])
        jet_fields = list(handle.attrs["jet_fields"])
    if len(events) != config.y_test:
        raise ValueError("Y-test sample size does not match the experiment configuration")
    if track_fields != config.track_fields or jet_fields != config.jet_fields:
        raise ValueError("Y-test sample fields do not match the experiment configuration")
    widths = {
        "track_mean": config.n_feats, "track_std": config.n_feats,
        "jet_mean": config.n_jet_feats, "jet_std": config.n_jet_feats,
    }
    for field, width in widths.items():
        if field not in statistics or statistics[field].shape != (width,):
            raise ValueError(f"Y-test normalization shape mismatch for {field}")
        values = statistics[field]
        if not np.isfinite(values).all() or (field.endswith("_std") and np.any(values <= 0)):
            raise ValueError(f"Invalid Y-test normalization values for {field}")

    indices = dict.fromkeys(SPLIT_NAMES, np.empty(0, dtype=np.int64))
    indices["y_test"] = np.arange(len(events), dtype=np.int64)
    bundle = ExperimentSplits(indices, {
        "request": _split_request(config),
        "selected_jets": {name: len(rows) for name, rows in indices.items()},
        "index_sha256": {name: _hash(rows) for name, rows in indices.items()},
    })
    _save_cache_atomic(str(_normalization_path(config, bundle)), statistics)
    split_dir = Path(config.split_dir)
    _save_cache_atomic(str(split_dir / "indices.npz"), bundle.arrays)
    write_json_atomic(split_dir / "split_manifest.json", bundle.summary)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", choices=EXPERIMENTS, default=DEFAULT_EXPERIMENT_CONFIG.stem,
                        help="Checkpoint bundle to evaluate (default: %(default)s).")
    args = parser.parse_args(argv)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    torch.set_num_threads(1)

    experiment = args.experiment
    public_config = EXPERIMENT_CONFIG_DIR / f"{experiment}.json"
    public_study = load_study_config(public_config)
    bundle = ROOT / "checkpoints" / experiment
    if not bundle.is_dir():
        parser.error(f"Missing checkpoint bundle at {bundle}")
    if not SAMPLE.is_file():
        parser.error(f"Missing the bundled JetSet sample at {SAMPLE}")

    with h5py.File(SAMPLE, "r") as sample:
        count = len(sample["jets"])
        group = sample["normalization"][experiment]
        statistics = {name: data[:] for name, data in group.items()}

    options = json.loads(public_config.read_text(encoding="utf-8"))
    options["components"] = {
        name: str((public_config.parent / relative).resolve())
        for name, relative in options["components"].items()
    }
    sample_experiment = f"{experiment}_jetset_y_test"
    options["experiment"]["name"] = sample_experiment
    overrides = options["overrides"]
    data = overrides["data"]
    data.update(train_file=str(SAMPLE), num_workers=0)
    data["sizes"]["y_test"] = count
    overrides["upstream"]["seeds"] = [
        asdict(run) for run in public_study.selected_seeds(SEEDS)
    ]
    refiners = overrides.setdefault("refiners", {})
    refiners["downstream_seeds"] = list(public_study.selected_downstream_seeds(SEEDS))
    for kind in ("dnn", "graph"):
        refiners.setdefault(kind, {})["num_workers"] = 0

    config_path = public_study.output_directory.parent / sample_experiment / "experiment.json"
    write_json_atomic(config_path, options)
    study = load_study_config(config_path)
    _prepare_y_test_sample(active_upstream_config(study, study.seeds[0]), statistics)

    for run in study.seeds:
        copytree(bundle / "upstream" / run.output_name, study.upstream_directory(run),
                 dirs_exist_ok=True)
        for recipe in study.refiners["recipes"]:
            for seed in study.downstream_seeds:
                packaged = bundle / "downstream" / recipe / run.output_name / f"downstream_seed{seed}"
                copytree(packaged, study.downstream_directory(run, recipe, seed), dirs_exist_ok=True)

    selection = ["--config", str(config_path)]
    result = generate_cache.main([*selection, "--split", "y_test", "--force"])
    if result:
        return result
    result = evaluate.main(selection)
    if result == 0:
        print(f"Evaluation results saved to {study.evaluation_results_directory}")
    return result


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _assert_jet_evaluation(directory, jets, expected_labels, *, upstream_seed,
                           recipe=None, downstream_seed=None):
    with np.load(directory / "test_predictions.npz", allow_pickle=False) as predictions:
        np.testing.assert_array_equal(predictions["source_index"], np.arange(len(jets)))
        np.testing.assert_array_equal(predictions["event_number"], jets["eventNumber"])
        np.testing.assert_array_equal(predictions["y"], expected_labels)
        probabilities = predictions["probabilities"]
        assert probabilities.shape == (len(jets), 3)
        assert np.isfinite(probabilities).all()
        np.testing.assert_allclose(probabilities.sum(axis=1), 1, atol=1e-6)

    metrics = _read_json(directory / "metrics.json")
    assert metrics["n_jets"] == len(jets)
    assert 0 <= metrics["metrics"]["b_vs_c_at_b70_auc"] <= 1

    manifest = _read_json(directory / "evaluation_manifest.json")
    assert manifest["split"] == "y_test"
    assert manifest["upstream_seed"] == upstream_seed
    assert manifest["downstream_seed"] == downstream_seed
    assert manifest["recipe"] == recipe
    assert ("graph_cache" in manifest) == (recipe == "DNN-graph")
    for plot in ("output_probabilities", "b_discriminant_roc", "c_discriminant_roc"):
        assert (directory / f"{plot}.png").stat().st_size > 0


def _assert_seed_mean(directory, stem, inputs):
    curves = _read_json(directory / f"{stem}.json")["curves"]
    assert curves
    assert (directory / f"{stem}_log.png").stat().st_size > 0
    grid = ["signal", "background", "target_signal_efficiency"]
    coordinates = [tuple(row[key] for key in grid) for row in curves]
    for rows in inputs:
        assert [tuple(row[key] for key in grid) for row in rows] == coordinates

    means = {}
    for stage in ("upstream", "downstream"):
        field = f"{stage}_rejection"
        values = np.ma.masked_invalid(np.asarray(
            [[row[field] for row in rows] for rows in inputs], dtype=float))
        mean = values.mean(axis=0).filled(np.nan)
        std = values.std(axis=0, ddof=1).filled(np.nan)
        np.testing.assert_allclose(
            np.asarray([row[field] for row in curves], dtype=float), mean)
        np.testing.assert_allclose(
            np.asarray([row[f"{field}_sample_sd"] for row in curves], dtype=float), std)
        means[stage] = mean
    np.testing.assert_allclose(
        np.asarray([row["downstream_to_upstream_ratio"] for row in curves], dtype=float),
        means["downstream"] / means["upstream"])
    return curves


@pytest.mark.parametrize("experiment", EXPERIMENTS, ids=("disjoint", "reuse"))
def test_bundled_checkpoint_evaluation(experiment, tmp_path, monkeypatch):
    monkeypatch.setenv("POST_REFINE_RUN_ROOT", str(tmp_path))
    process = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "--experiment", experiment],
        cwd=ROOT, capture_output=True, text=True,
    )
    assert process.returncode == 0, process.stdout + process.stderr

    with h5py.File(SAMPLE, "r") as sample:
        jets = sample["jets"][:]
        source_index = sample["source_index"][:]
    assert len(jets) == len(np.unique(source_index)) == 256
    assert np.all(np.diff(source_index) > 0)
    expected_labels = np.select(
        [jets["HadronConeExclTruthLabelID"] == 5, jets["HadronConeExclTruthLabelID"] == 4], [0, 1], 2)

    public_study = load_study_config(EXPERIMENT_CONFIG_DIR / f"{experiment}.json")
    results = public_study.output_directory.parent / f"{experiment}_jetset_y_test" / "evaluation"
    by_recipe = {recipe: [] for recipe in public_study.refiners["recipes"]}
    for run in public_study.selected_seeds(SEEDS):
        run_results = results / run.output_name
        upstream = run_results / "upstream"
        _assert_jet_evaluation(upstream, jets, expected_labels, upstream_seed=run.seed)
        assert _read_json(upstream / "rejection_scan.json")["curves"]

        auxiliary_directory = upstream / "auxiliary_tasks"
        auxiliary = _read_json(auxiliary_directory / "auxiliary_metrics.json")
        assert auxiliary["n_jets"] == len(jets)
        assert {"track_origin", "track_pair"} <= auxiliary["metrics"].keys()
        for name in ("origin_confusion_matrix.png", "origin_confusion_matrix.csv",
                     "pair_score_comparison.png", "pair_score_histogram.csv"):
            assert (auxiliary_directory / name).stat().st_size > 0

        for recipe, upstream_comparisons in by_recipe.items():
            recipe_directory = run_results / recipe
            comparisons = []
            for seed in SEEDS:
                directory = recipe_directory / f"downstream_seed{seed}"
                _assert_jet_evaluation(directory, jets, expected_labels, upstream_seed=run.seed,
                                       recipe=recipe, downstream_seed=seed)
                curves = _read_json(directory / "rejection_comparison.json")["curves"]
                assert curves
                comparisons.append(curves)
                for scale in ("linear", "log"):
                    assert (directory / f"rejection_comparison_{scale}.png").stat().st_size > 0
            upstream_comparisons.append(_assert_seed_mean(
                recipe_directory, "rejection_comparison_downstream_seed_mean", comparisons))

    for recipe, comparisons in by_recipe.items():
        _assert_seed_mean(results / recipe, "rejection_comparison_upstream_seed_mean", comparisons)


if __name__ == "__main__":
    raise SystemExit(main())
