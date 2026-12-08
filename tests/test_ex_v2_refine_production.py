"""Check refiner production plans and reuse of pinned data splits."""

import json
import re
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
import torch

from scripts import prepare_data
from src.parallel_refine.cache import FrozenFeatureCache, build_feature_table
from src.parallel_refine.config import (EXPERIMENT_CONFIG_DIR, GRAPH_107_RECIPE, allocation_config_path,
                                        graph_context_recipe, load_study_config)
from src.parallel_refine.graph_refiner import GraphDNNRefiner, graph_node_values, resolve_graph_config


def test_pair_statistics_ablation_changes_only_the_intended_features():
    embeddings = torch.ones(1, 2, 48)
    table = build_feature_table({
        "track_mask": torch.ones(1, 2, dtype=torch.bool),
        "flavour_probs": torch.full((1, 3), 1 / 3),
        "track_embedding": embeddings,
        "pool_attention": torch.full((1, 2, 1), 0.5),
        "pooled_embedding": embeddings.mean(dim=1),
        "origin_probs": torch.full((1, 2, 8), 1 / 8),
        "pair_probs": torch.full((1, 2, 2), 0.5),
    })
    cache = FrozenFeatureCache(
        directory=None, features=table.values.numpy(), labels=np.array([0]),
        source_index=np.array([10]), event_number=np.array([1]),
        manifest={"feature_names": table.names, "groups": table.groups},
    )
    statistics = ["pair_match_mean", "pair_match_max", "pair_match_sum"]
    pair_with_statistics = cache.recipe_names("DNN-pair")
    both_without_statistics = cache.recipe_names("DNN-ori-pair-104")
    assert len(pair_with_statistics) == 99
    assert pair_with_statistics == cache.recipe_names("DNN-pair-no-statistics") + statistics
    assert len(both_without_statistics) == 104
    assert both_without_statistics + statistics == cache.recipe_names("DNN-ori-pair")
    study = load_study_config(allocation_config_path(3, 75))
    graph = SimpleNamespace(track_embedding=embeddings.numpy())
    baseline = resolve_graph_config(study.refiners["graph"], graph, recipe="DNN-graph-104")
    with_statistics = resolve_graph_config(study.refiners["graph"], graph, recipe=GRAPH_107_RECIPE)
    assert with_statistics == baseline
    assert (with_statistics["num_layers"], with_statistics["hidden_dim"]) == (1, 48)
    np.testing.assert_array_equal(graph_node_values(graph, GRAPH_107_RECIPE, 0),
                                  graph_node_values(graph, "DNN-graph-104", 0))
    original_context = cache.recipe_names(graph_context_recipe("DNN-graph-104"))
    context = cache.recipe_names(graph_context_recipe(GRAPH_107_RECIPE))
    assert context == original_context + statistics
    width = len(context)
    model = GraphDNNRefiner(width, 48, with_statistics, np.zeros(width), np.ones(width))
    assert model.classifier[0].in_features == 107


@pytest.mark.parametrize("total_m", [1, 3, 5])
def test_allocation_configs_include_published_refiners(total_m):
    catalog = {a: allocation_config_path(total_m, a) for a in range(50, 101, 5)}
    assert len(set(catalog.values())) == 11
    expected_section = "training_data_allocation" if total_m == 3 else "data_size_scaling"
    for allocation, path in catalog.items():
        assert path.parent.name == expected_section
        study = load_study_config(path)
        variables = study.experiment_markers["variables"]
        assert variables["total_dataset_jets"] == total_m * 1_000_000
        assert variables["a_fraction_percent"] == allocation
    expected = {"DNN-embed-double", "DNN-origin", "DNN-pair-no-statistics",
                "DNN-pair", "DNN-ori-pair-104", "DNN-graph-104", "DNN-graph-2layer-32d"}
    for allocation in range(50, 100, 5):
        study = load_study_config(catalog[allocation])
        assert expected <= set(study.refiners["recipes"])
    assert not any(catalog[75].parent.glob("*_refiner_ablation_v1.json"))


@pytest.fixture
def launchers():
    from scripts.production import compare_graph as graph
    from scripts.production import matched_reuse as matched
    from scripts.production import fixed_reuse as reuse
    return graph, matched, reuse


def test_fixed_reuse_defaults_to_paper_models_and_fractions(launchers, capsys):
    _, _, reuse = launchers
    assert reuse.main(["--dry-run"]) == 0
    plan = capsys.readouterr().out
    pairs = {(recipe, int(percent)) for recipe, percent in
             re.findall(r"^(DNN-[^ ]+) \|\s*(\d+)% \|", plan, re.MULTILINE)}
    assert pairs == {(recipe, percent) for recipe in ("DNN-embed", "DNN-ori-pair")
                     for percent in range(10, 101, 10)}
    assert reuse.main(["--dry-run", "--recipe", "DNN-embed", "--percent", "25"]) == 0
    plan = capsys.readouterr().out
    assert "DNN-embed |  25% | 525,000 jets" in plan
    assert "DNN-ori-pair" not in plan


def test_graph_budget_launch_only_uses_disjoint_75_25(launchers, capsys):
    graph, _, _ = launchers
    assert graph.main(["--dry-run", "--group", "disjoint", "--b-percent", "25"]) == 0
    plan = capsys.readouterr().out
    runs = [line for line in plan.splitlines() if "_graph107_comparison_v1.json" in line]
    assert len(runs) == 1
    assert "disjoint | 75/25 | 525,000 jets" in runs[0]
    with pytest.raises(SystemExit) as error:
        graph.main(["--dry-run", "--group", "reused", "--total-m", "1"])
    assert error.value.code == 2


def test_matched_reuse_all_includes_training_and_locked_y(launchers, capsys):
    _, matched, _ = launchers
    assert matched.main(["--dry-run", "--stage", "all"]) == 0
    plan = capsys.readouterr().out
    assert "a100_b000_refiner25.json" in plan
    assert plan.index("Plan: train") < plan.index("Plan: evaluate")
    assert "scripts/train_dnn.py" in plan
    assert "scripts/evaluate.py" in plan and "--aggregate-parallel-seeds" in plan


def test_fixed_reuse_continues_after_failure_and_keeps_unrelated_cache(launchers, tmp_path, monkeypatch):
    _, _, reuse = launchers
    directory = tmp_path / "cache"
    directory.mkdir()
    unrelated = directory / "other-ratio"
    unrelated.touch()
    studies = [SimpleNamespace(
        seeds=(), experiment_markers={"variables": {"refiner_train_reuse_percent": percent}})
        for percent in (10, 20)]
    planned = []

    def aggregate(study, recipe):
        return tmp_path / str(study.experiment_markers["variables"]["refiner_train_reuse_percent"])

    def build(study, recipe, log_base, *, prepare_processed):
        assert not prepare_processed
        return aggregate(study, recipe)

    def run(task, gpu_ids):
        planned.append(task.name)
        if task.name == "10":
            return False
        task.touch()
        return True

    monkeypatch.setattr(reuse, "processed_directory", lambda parent: directory)
    monkeypatch.setattr(reuse, "aggregate_path", aggregate)
    monkeypatch.setattr(reuse, "build_phase", build)
    monkeypatch.setattr(reuse, "run_tasks", run)
    monkeypatch.setattr(reuse, "prune_processed_train", lambda *args: None)
    assert reuse.run_scan(None, studies, ["0"], tmp_path / "logs", recipes=("DNN-embed",)) == 1
    assert planned == ["10", "20"]
    assert unrelated.is_file()


def test_loss_grid_worker_plan_does_not_train_other_recipes_or_write_logs(tmp_path, capsys):
    from scripts.production import _seed_worker as worker

    config = sorted((EXPERIMENT_CONFIG_DIR / "loss_grid_scan").glob("*.json"))[0]
    log_dir = tmp_path / "worker"
    assert worker.main(["--config", str(config), "--seed", "1", "--log-dir", str(log_dir),
                        "--select-recipe", "DNN-ori-pair", "--dry-run"]) == 0
    plan = capsys.readouterr().out
    assert plan.count("--recipe DNN-ori-pair") == 6  # Five training seeds and one evaluation.
    assert "scripts/train_graph_refiner.py" not in plan
    assert plan.count("--no-graph") == 2
    assert not log_dir.exists()


@pytest.mark.parametrize("saved_selection", [False, True])
def test_prepare_data_reuses_pinned_whole_events(tmp_path, monkeypatch, saved_selection):
    from src.parallel_refine.splits import SPLIT_VERSION, _hash, _split_request, load_split_bundle

    event_numbers = np.array([20, 20, 30, 40, 50, 60, 70])
    data_path = tmp_path / "jets.h5"
    with h5py.File(data_path, "w") as handle:
        jets = handle.create_group("jets")
        jets["eventNumber"] = event_numbers
        jets["HadronConeExclTruthLabelID"] = np.zeros(len(event_numbers), dtype=int)

    split_path = tmp_path / "reuse"
    parent_path = tmp_path / "upstream"
    parent_path.mkdir()
    arrays = dict(a_train=np.arange(4), a_val=np.array([4]), b_train=np.array([6]),
                  b_val=np.array([4]), y_test=np.array([5]))
    config = SimpleNamespace(
        train_file=str(data_path), split_dir=str(split_path), data_seed=7,
        flavour_to_label={0: 0}, jet_class_names=("light",),
        kinematic_resampling={}, shared_validation=True,
        **{name: len(rows) for name, rows in arrays.items()},
    )
    parent = {
        "split_version": SPLIT_VERSION,
        "request": _split_request(config),
        "index_sha256": {name: _hash(rows) for name, rows in arrays.items()},
        "event_sha256": {name: _hash(np.unique(event_numbers[rows])) for name, rows in arrays.items()},
        "selected_jets": {name: len(rows) for name, rows in arrays.items()},
        "unique_events": {name: len(set(event_numbers[rows])) for name, rows in arrays.items()},
        "class_counts": {"b_train": {"light": 1}},
        "overlaps": {"a_train_b_train": {"jet_overlap": 0, "event_overlap": 0}},
    }
    np.savez_compressed(parent_path / "indices.npz", **arrays)
    (parent_path / "split_manifest.json").write_text(json.dumps(parent), encoding="utf-8")

    # The seed selects the event at row 3. The saved selection uses row 2.
    indices = np.array([2 if saved_selection else 3])
    events = event_numbers[indices]
    selection = dict(
        parent_split_dir=str(parent_path), parent_b_train=1, rng_seed=7,
        jet_index_sha256=_hash(indices), event_sha256=_hash(events),
    )
    if saved_selection:
        sample = tmp_path / "pinned.npz"
        metadata = dict(
            rng_seed=7, selected_flavour_counts={"0": 1}, validation_event_overlap=0,
            y_test_event_overlap=0,
            parent_index_sha256={name: parent["index_sha256"][name]
                                 for name in ("a_train", "a_val", "y_test")},
        )
        np.savez_compressed(sample, jet_indices=indices, event_numbers=events,
                            metadata_json=json.dumps(metadata))
        selection["file"] = str(sample)

    study = SimpleNamespace(
        path=tmp_path / "experiment.json", seeds=(1,), data={"refiner_train_selection": selection},
        source_sha256="fixture", data_directory=tmp_path,
    )
    monkeypatch.setattr(prepare_data, "load_study_config", lambda _: study)
    monkeypatch.setattr(prepare_data, "active_parallel_config", lambda *a, **kw: config)
    monkeypatch.setattr(prepare_data, "materialize_parallel_config", lambda *a, **kw: study.path)
    monkeypatch.setattr(prepare_data, "write_experiment_manifest", lambda _: study.path)

    assert prepare_data.main(["--config", str(study.path)]) == 0
    bundle = load_split_bundle(split_path, config=config)
    np.testing.assert_array_equal(bundle.b_train, indices)
    for name in ("a_train", "a_val", "b_val", "y_test"):
        np.testing.assert_array_equal(bundle.arrays[name], arrays[name])
    assert bundle.summary["overlaps"]["a_train_b_train"] == {"jet_overlap": 1, "event_overlap": 1}
    assert bundle.summary["event_sha256"]["b_train"] == selection["event_sha256"]
    assert prepare_data.main(["--config", str(study.path)]) == 0

    selection["jet_index_sha256"] = "wrong"
    with pytest.raises(ValueError, match="differs from the pinned event selection"):
        prepare_data.main(["--config", str(study.path)])
