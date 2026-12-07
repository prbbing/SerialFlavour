"""Check refiner production plans and reuse of pinned data splits."""

import json
import re
from pathlib import Path
from threading import Barrier
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
import torch

from scripts import prepare_data
from scripts.production import supplementary_refiners as runner
from src.parallel_refine import data as processed_data
from src.parallel_refine.cache import FrozenFeatureCache, build_feature_table
from src.parallel_refine.config import (EXPERIMENT_CONFIG_DIR, GRAPH_107_RECIPE, GRAPH_RECIPES,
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
    study = load_study_config(runner.allocation_config_path(3, 75))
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


def test_processed_cleanup_keeps_current_and_unrelated_generations(tmp_path, monkeypatch):
    stem = tmp_path / "b_train_cache"
    unrelated = tmp_path / "b_train_other_cache"
    initial = {"y": np.array([1], dtype=np.int64)}
    replacement = {"y": np.array([2], dtype=np.int64)}
    processed_data._save_processed_cache_atomic(stem, initial, force=False)
    old_path, = tmp_path.glob(f"{stem.name}.*.npy")
    processed_data._save_processed_cache_atomic(stem, replacement, force=False)
    assert list(tmp_path.glob(f"{stem.name}.*.npy")) == [old_path]
    processed_data._save_processed_cache_atomic(stem, replacement, force=True)
    processed_data._save_processed_cache_atomic(unrelated, initial, force=False)
    unrelated_path, = tmp_path.glob(f"{unrelated.name}.*.npy")
    unrelated_note = tmp_path / f"{stem.name}.notes.npy"
    unrelated_note.touch()

    config = SimpleNamespace(split_dir=tmp_path)
    bundle = SimpleNamespace(arrays={"b_train": np.array([0])})
    monkeypatch.setattr(processed_data, "load_split_bundle", lambda *args, **kwargs: bundle)
    monkeypatch.setattr(processed_data, "_cache_path", lambda *args: stem)
    expected_bytes = old_path.stat().st_size
    assert processed_data.prune_superseded_processed_caches(config, ("b_train",)) == (1, expected_bytes)
    assert not old_path.exists()
    assert unrelated_path.is_file() and unrelated_note.is_file()
    assert processed_data._load_processed_cache(stem, ("y",))["y"].tolist() == [2]
    assert processed_data.prune_superseded_processed_caches(config, ("b_train",)) == (0, 0)


@pytest.mark.parametrize("total_m", [1, 3, 5])
def test_allocation_paths_match_real_configs_and_default_plan(total_m, capsys):
    catalog = {a: runner.allocation_config_path(total_m, a) for a in range(50, 101, 5)}
    assert len(set(catalog.values())) == 11
    expected_section = "training_data_allocation" if total_m == 3 else "data_size_scaling"
    for allocation, path in catalog.items():
        assert path.parent.name == expected_section
        study = load_study_config(path)
        variables = study.experiment_markers["variables"]
        assert variables["total_dataset_jets"] == total_m * 1_000_000
        assert variables["a_fraction_percent"] == allocation
    assert runner.main(["--total-m", str(total_m), "--dry-run"]) == 0
    output = capsys.readouterr().out
    assert output.count("Parent config:") == 10
    assert output.count("Extension config:") == 10
    assert str(catalog[100]) not in output
    for allocation, path in catalog.items():
        if allocation != 100:
            assert f"Parent config: {path}" in output
    assert "y_test" in output
    assert "scripts/train_parallel.py" not in output


@pytest.fixture
def parent(tmp_path):
    source = runner.allocation_config_path(3, 75)
    raw = json.loads(source.read_text(encoding="utf-8"))
    raw["components"] = {
        key: str((source.parent / ref).resolve()) for key, ref in raw["components"].items()}
    raw["experiment"]["output_root"] = str(tmp_path / "results")
    raw["overrides"]["data"]["split_dir"] = str(tmp_path / "splits")
    path = tmp_path / "parent.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    study = load_study_config(path)
    Path(study.data["split_dir"]).mkdir()
    for name in ("indices.npz", "split_manifest.json"):
        (Path(study.data["split_dir"]) / name).touch()
    for run in study.seeds:
        study.parallel_directory(run).mkdir(parents=True)
        study.checkpoint(run).touch()
        (study.parallel_directory(run) / "last.pt").touch()
    return path


def test_extension_preserves_parent_and_isolates_outputs(parent):
    before = parent.read_bytes()
    original, path, raw = runner.extension(parent, "extra")
    path.write_text(json.dumps(raw), encoding="utf-8")
    study = load_study_config(path)
    assert study.data == original.data
    assert study.parallel == original.parallel
    assert study.parallel_output_directory == original.parallel_output_directory
    assert study.cache_identity_name == original.cache_identity_name
    assert study.refiner_output_directory != original.refiner_output_directory
    assert study.data_directory != original.data_directory
    assert study.refiners["recipes"] == list(runner.RECIPES)
    assert parent.read_bytes() == before
    runner.extension(parent, "extra")  # Identical extension is reusable.
    raw["experiment"]["name"] = "different"
    path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="extension config differs"):
        runner.extension(parent, "extra")


def test_train_commands_do_not_touch_y_or_upstream():
    commands = [item for group in runner.command_groups(Path("extension.json"), 2, "train", runner.RECIPES)
                for item in group]
    assert len(commands) == 6
    for _, cmd in commands:
        assert "y_test" not in cmd
        assert "scripts/evaluate.py" not in cmd
        assert "scripts/train_parallel.py" not in cmd
    for _, cmd in commands[1:]:
        assert "--skip-complete" in cmd
    assert [label for label, _ in (item for group in runner.command_groups(Path("x"), 2, "evaluate", runner.RECIPES)
         for item in group)] == [
        "y_cache", "evaluate"]


def test_dry_run_writes_nothing(parent, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    before = set(tmp_path.rglob("*"))
    assert runner.main(["--config", str(parent), "--dry-run"]) == 0
    assert set(tmp_path.rglob("*")) == before


def test_training_resume_and_explicit_evaluation(parent, tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(runner, "run_command", lambda cmd, *args: calls.append(cmd))
    args = ["--config", str(parent), "--gpus", "0", "1", "--log-base", str(tmp_path / "logs"),
            "--stage", "train"]
    assert runner.main(args) == 0
    assert len(calls) == 30  # Five upstream seeds, six commands each.
    assert all("y_test" not in cmd for cmd in calls)
    _, path, _ = runner.extension(parent, "refine_inputs_v1")
    study = load_study_config(path)
    manifest = (study.data_directory / "experiment_manifest.json").read_bytes()
    assert runner.main(args) == 0
    assert (study.data_directory / "experiment_manifest.json").read_bytes() == manifest
    with pytest.raises(FileNotFoundError, match="train refiners before evaluation"):
        runner.main([*args, "--stage", "evaluate"])
    for run in study.seeds:
        for recipe in runner.RECIPES:
            marker = "last_graph_refiner.pt" if recipe in GRAPH_RECIPES else "last_dnn.pt"
            for seed in study.downstream_seeds:
                folder = study.refiner_directory(run, recipe, seed)
                folder.mkdir(parents=True)
                (folder / marker).touch()
    calls.clear()
    assert runner.main([*args, "--stage", "evaluate"]) == 0
    assert len(calls) == 11  # Y cache/eval per seed, then one aggregate.
    assert "--aggregate-parallel-seeds" in calls[-1]


def test_missing_upstream_never_starts_training(parent, monkeypatch):
    study = load_study_config(parent)
    study.checkpoint(study.seeds[0]).unlink()
    calls = []
    monkeypatch.setattr(runner, "run_command", lambda *args: calls.append(args))
    with pytest.raises(FileNotFoundError, match="missing completed upstream"):
        runner.main(["--config", str(parent)])
    assert not calls


def test_failure_is_reported_and_other_seeds_continue(parent, monkeypatch):
    calls = []

    def fail_first(cmd, *args):
        calls.append(cmd)
        if "--seed" in cmd and cmd[cmd.index("--seed") + 1] == "1":
            raise RuntimeError("simulated stage failure")

    monkeypatch.setattr(runner, "run_command", fail_first)
    assert runner.main(["--config", str(parent), "--stage", "all"]) == 1
    assert any("5" in cmd for cmd in calls)
    assert not any("--aggregate-parallel-seeds" in cmd for cmd in calls)


def test_two_gpus_run_five_downstream_seeds_per_recipe(parent, monkeypatch):
    recipes = ("DNN-embed-double", "DNN-origin", "DNN-pair-no-statistics", "DNN-graph-104")
    concurrent = {recipe: Barrier(10, timeout=5) for recipe in recipes}
    events = []

    def simulate(cmd, gpu, log, python):
        seed = int(cmd[cmd.index("--seed") + 1])
        if cmd[0] == "scripts/generate_cache.py":
            assert cmd[-4:] == ["--split", "b_train", "--split", "b_val"]
            events.append((gpu, seed, "cache", None))
            return
        recipe = cmd[cmd.index("--recipe") + 1]
        trainer = "train_graph_refiner.py" if recipe == "DNN-graph-104" else "train_dnn.py"
        assert cmd[0] == f"scripts/{trainer}"
        assert "--skip-complete" in cmd
        downstream = int(cmd[cmd.index("--downstream-seed") + 1])
        assert log.name == f"{recipe}.dnn_seed{downstream}.log"
        events.append((gpu, seed, recipe, downstream))
        concurrent[recipe].wait()

    monkeypatch.setattr(runner, "run_command", simulate)
    assert runner.main([
        "--config", str(parent), "--gpus", "0", "1", "--seed", "1", "--seed", "2",
        "--downstream-workers", "5", "--stage", "train",
        *(arg for recipe in recipes for arg in ("--recipe", recipe)),
    ]) == 0

    assert len(events) == 42
    assignments = {(gpu, seed) for gpu, seed, recipe, _ in events if recipe == "cache"}
    assert {gpu for gpu, _ in assignments} == {"0", "1"}
    assert {seed for _, seed in assignments} == {1, 2}
    for gpu, seed in assignments:
        stages = [(recipe, downstream) for card, upstream, recipe, downstream in events
                  if card == gpu and upstream == seed]
        assert stages[0] == ("cache", None)
        for start, recipe in enumerate(recipes):
            first = 1 + 5 * start
            assert sorted(stages[first:first + 5]) == [(recipe, seed) for seed in range(1, 6)]


@pytest.mark.parametrize("failed_stage", [None, "b_cache", "y_cache", "aggregate"])
def test_private_cache_lifetime(parent, tmp_path, monkeypatch, failed_stage):
    from src.parallel_refine.cache_workspace import (
        PRIVATE_CACHE_ENV, cache_workspace, feature_cache_path,
    )

    raw = json.loads(parent.read_text(encoding="utf-8"))
    roots = {"root": tmp_path / "frozen", "graph_root": tmp_path / "graph"}
    raw["overrides"]["feature_cache"] = {key: str(root) for key, root in roots.items()}
    parent.write_text(json.dumps(raw), encoding="utf-8")
    alternate = tmp_path / "parent2.json"
    raw["experiment"]["upstream_experiment_name"] = raw["experiment"]["name"]
    raw["experiment"]["name"] += "_other"
    alternate.write_text(json.dumps(raw), encoding="utf-8")

    first = load_study_config(parent).study_name + "_test"
    second = load_study_config(alternate).study_name + "_test"
    relative = Path("parallel_seed1/b_train/cache")
    shared = roots["root"] / relative
    shared.mkdir(parents=True)
    (shared / "manifest.json").touch()
    monkeypatch.setenv(PRIVATE_CACHE_ENV, "1")
    assert feature_cache_path(roots["root"], first, relative) == shared
    assert feature_cache_path(roots["graph_root"], first, relative) == (
        cache_workspace(roots["graph_root"], first) / relative
    )
    events = []

    def simulate(cmd, gpu, log, python, *, private_cache):
        assert private_cache
        name = Path(cmd[cmd.index("--config") + 1]).stem
        seed = int(cmd[cmd.index("--seed") + 1]) if "--seed" in cmd else None
        if name == second:
            assert all(not cache_workspace(root, first).exists() for root in roots.values())
            assert ((first, "processed-cleanup") in events) == (failed_stage is None)
        if "--aggregate-parallel-seeds" in cmd:
            assert all(cache_workspace(root, name).is_dir() for root in roots.values())
            events.append((name, "aggregate"))
            if failed_stage == "aggregate" and name == first:
                raise RuntimeError("aggregation failed")
        elif "y_test" in cmd:
            assert events.count((name, "train")) == (4 if name == first and failed_stage == "b_cache" else 5)
            events.append((name, f"y_cache:{seed}"))
            if name == first and seed == 1 and failed_stage == "y_cache":
                raise RuntimeError("Y cache failed")
        elif cmd[0] == "scripts/train_dnn.py":
            events.append((name, "train"))
            study = load_study_config(cmd[cmd.index("--config") + 1])
            run, = study.selected_seeds([seed])
            for downstream in study.downstream_seeds:
                directory = study.refiner_directory(run, "DNN-origin", downstream)
                directory.mkdir(parents=True, exist_ok=True)
                (directory / "last_dnn.pt").touch()
                (directory / "run_manifest.json").touch()
        elif "b_train" in cmd:
            for root in roots.values():
                cache_workspace(root, name).mkdir(parents=True, exist_ok=True)
            if name == first and seed == 1 and failed_stage == "b_cache":
                raise RuntimeError("B cache failed")

    def prune_processed(config, splits):
        assert splits == ("b_train", "b_val", "y_test")
        name = Path(config.experiment_config).stem
        assert (name, "aggregate") in events
        events.append((name, "processed-cleanup"))
        return 0, 0

    monkeypatch.setattr(runner, "run_command", simulate)
    monkeypatch.setattr(runner, "prune_superseded_processed_caches", prune_processed)
    args = ["--config", str(parent), "--config", str(alternate), "--suffix", "test",
            "--gpus", "0", "--recipe", "DNN-origin", "--stage", "all",
            "--prune-after-aggregate"]
    assert runner.main(args) == int(failed_stage is not None)
    expected_aggregates = [(first, "aggregate"), (second, "aggregate")]
    if failed_stage in {"b_cache", "y_cache"}:
        expected_aggregates.pop(0)
    assert [(name, action) for name, action in events if action == "aggregate"] == expected_aggregates
    expected_cleanup = [(first, "processed-cleanup"), (second, "processed-cleanup")]
    if failed_stage is not None:
        expected_cleanup.pop(0)
    assert [(name, action) for name, action in events if action == "processed-cleanup"] == expected_cleanup
    for seed in range(2, 6):
        assert (first, f"y_cache:{seed}") in events
    assert ((first, "y_cache:1") in events) == (failed_stage != "b_cache")
    for root in roots.values():
        assert not cache_workspace(root, first).exists()
        assert not cache_workspace(root, second).exists()
    assert (shared / "manifest.json").is_file()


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
