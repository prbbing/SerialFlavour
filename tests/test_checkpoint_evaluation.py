"""Evaluate bundled checkpoints on a small held-out ATLAS JetSet sample."""

import argparse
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


RECIPES = {
    "3m_75_25_disjoint_allocation": ("DNN-embed", "DNN-graph"),
    "3m_full_upstream_25_percent_reuse": ("DNN-embed", "DNN-ori-pair"),
}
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
    parser.add_argument("--experiment", choices=RECIPES, default=DEFAULT_EXPERIMENT_CONFIG.stem,
                        help="Checkpoint bundle to evaluate (default: %(default)s).")
    args = parser.parse_args(argv)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    torch.set_num_threads(1)

    experiment = args.experiment
    recipes = RECIPES[experiment]
    public_config = EXPERIMENT_CONFIG_DIR / f"{experiment}.json"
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
    sample_experiment = f"{experiment}_y_test_sample"
    options["experiment"]["name"] = sample_experiment
    data = options["overrides"]["data"]
    data.update(train_file=str(SAMPLE), num_workers=0)
    data["sizes"]["y_test"] = count
    options["overrides"]["refiners"] = {
        "recipes": list(recipes), "dnn": {"num_workers": 0}, "graph": {"num_workers": 0},
    }

    output_root = load_study_config(public_config).output_directory.parent
    config_path = output_root / sample_experiment / "experiment.json"
    write_json_atomic(config_path, options)
    study = load_study_config(config_path)
    run = study.selected_seeds([1])[0]
    downstream_seed = 1
    config = active_upstream_config(study, run)
    _prepare_y_test_sample(config, statistics)

    upstream = study.upstream_directory(run)
    copytree(bundle / "upstream" / run.output_name, upstream, dirs_exist_ok=True)
    for recipe in recipes:
        packaged = bundle / "downstream" / recipe / run.output_name / f"downstream_seed{downstream_seed}"
        copytree(packaged, study.downstream_directory(run, recipe, downstream_seed), dirs_exist_ok=True)

    selection = ["--config", str(config_path), "--seed", str(run.seed)]
    result = generate_cache.main([*selection, "--split", "y_test", "--force"])
    if result:
        return result
    result = evaluate.main([*selection, "--downstream-seed", str(downstream_seed)])
    if result == 0:
        print(f"Evaluation results saved to {study.evaluation_results_directory}")
    return result

@pytest.mark.parametrize("experiment", list(RECIPES), ids=("disjoint", "reuse"))
def test_bundled_checkpoint_evaluation(experiment, tmp_path, monkeypatch):
    recipes = RECIPES[experiment]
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

    results = (tmp_path / "results" / "post_refine" / f"{experiment}_y_test_sample"
               / "evaluation" / "upstream_seed1")
    upstream = results / "upstream"
    downstream = [results / recipe / "downstream_seed1" for recipe in recipes]
    for directory in [upstream, *downstream]:
        with np.load(directory / "test_predictions.npz", allow_pickle=False) as predictions:
            np.testing.assert_array_equal(predictions["source_index"], np.arange(len(jets)))
            np.testing.assert_array_equal(predictions["event_number"], jets["eventNumber"])
            np.testing.assert_array_equal(predictions["y"], expected_labels)
            probabilities = predictions["probabilities"]
            assert probabilities.shape == (len(jets), 3)
            assert np.isfinite(probabilities).all()
            np.testing.assert_allclose(probabilities.sum(axis=1), 1, atol=1e-6)
        metrics = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
        assert metrics["n_jets"] == len(jets)
        assert 0 <= metrics["metrics"]["b_vs_c_at_b70_auc"] <= 1

    auxiliary_path = upstream / "auxiliary_tasks" / "auxiliary_metrics.json"
    auxiliary = json.loads(auxiliary_path.read_text(encoding="utf-8"))
    assert {"track_origin", "track_pair"} <= auxiliary["metrics"].keys()
    for directory in downstream:
        comparison = json.loads((directory / "rejection_comparison.json").read_text(encoding="utf-8"))
        assert comparison["curves"]

if __name__ == "__main__":
    raise SystemExit(main())
