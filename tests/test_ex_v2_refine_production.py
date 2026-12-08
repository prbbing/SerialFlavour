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
from src.parallel_refine.config import (
    EXPERIMENT_CONFIG_DIR, RECIPE_MODEL_KIND, allocation_config_path, load_study_config)
from src.parallel_refine.graph_cache import _GraphWriter, _load_graph_arrays
from src.parallel_refine.graph_refiner import (
    GraphDNNRefiner, create_graph_loader, graph_batch_inputs, resolve_graph_config)


PAPER_RECIPES = ("DNN-embed", "DNN-origin", "DNN-pair", "DNN-ori-pair", "DNN-graph")


def test_paper_refiner_features_and_graph_architecture():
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
    pooled = [f"pooled_{index}" for index in range(48)]
    origin = [f"origin_attention_{index}" for index in range(8)]
    pair = [f"pair_weighted_embedding_{index}" for index in range(48)]
    statistics = ["pair_match_mean", "pair_match_max", "pair_match_sum"]
    assert list(RECIPE_MODEL_KIND) == list(PAPER_RECIPES)
    assert cache.recipe_names("DNN-embed") == pooled
    assert cache.recipe_names("DNN-origin") == pooled + origin
    assert cache.recipe_names("DNN-pair") == pooled + pair + statistics
    assert cache.recipe_names("DNN-ori-pair") == pooled + origin + pair + statistics
    assert cache.recipe_names("DNN-graph") == pooled + origin + statistics

    study = load_study_config(allocation_config_path(3, 75))
    assert tuple(study.refiners["recipes"]) == PAPER_RECIPES
    graph = SimpleNamespace(
        track_embedding=embeddings.numpy(), track_mask=np.ones((1, 2), dtype=bool),
        pair_probs=np.full((1, 2, 2), 0.5, dtype=np.float32),
        labels=cache.labels, source_index=cache.source_index, event_number=cache.event_number,
    )
    graph_config = resolve_graph_config(study.refiners["graph"], graph)
    assert (graph_config["num_layers"], graph_config["hidden_dim"]) == (1, 48)
    columns = cache.recipe_columns("DNN-graph")
    width = len(columns)
    model = GraphDNNRefiner(width, 48, graph_config, np.zeros(width), np.ones(width))
    assert model.classifier[0].in_features == 107
    assert sum(parameter.numel() for parameter in model.parameters()) == 40_867

    loader = create_graph_loader(cache, graph, columns, batch_size=1,
                                 shuffle=False, num_workers=0, seed=1)
    inputs, labels = graph_batch_inputs(next(iter(loader)))
    torch.testing.assert_close(inputs[1], embeddings)
    assert labels.tolist() == [0]
    assert model(*inputs).shape == (1, 3)


def test_pair_graph_cache_loads_with_or_without_legacy_extra_arrays(tmp_path):
    writer = _GraphWriter(tmp_path, length=1, tracks=2, embedding_dim=48, dtype="float32")
    writer.write(
        pair_probs=np.full((1, 2, 2), 0.5), track_mask=np.ones((1, 2), dtype=bool),
        track_embedding=np.zeros((1, 2, 48)), labels=np.array([0]),
        source_index=np.array([10]), event_number=np.array([1]))
    writer.finalize({})
    manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert "origin_probs" not in manifest["arrays"]
    np.testing.assert_array_equal(_load_graph_arrays(tmp_path, manifest).source_index, [10])
    manifest["arrays"]["origin_probs"] = {"file": "unused.npy"}
    np.testing.assert_array_equal(_load_graph_arrays(tmp_path, manifest).source_index, [10])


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
        assert set(study.refiners["recipes"]) <= set(PAPER_RECIPES)
        if total_m == 3 and allocation < 100:
            assert tuple(study.refiners["recipes"]) == PAPER_RECIPES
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
