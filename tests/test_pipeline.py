"""Check experiment configuration, data preparation, caching, and evaluation."""

import copy
import json
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

from scripts import prepare_data
from src.pipeline.experiment_config import (
    DEFAULT_EXPERIMENT_CONFIG, EXPERIMENT_CONFIG_DIR, active_upstream_config,
    load_study_config, upstream_values, write_experiment_manifest)
from src.pipeline.feature_cache import _load_graph_arrays, graph_cache_writer


def _experiment(tmp_path, **overrides):
    original = DEFAULT_EXPERIMENT_CONFIG
    source = json.loads(original.read_text())
    source["components"] = {
        kind: str((original.parent / reference).resolve())
        for kind, reference in source["components"].items()}
    source["experiment"]["output_root"] = str(tmp_path / "results")
    for section, settings in overrides.items():
        source["overrides"].setdefault(section, {}).update(settings)
    path = tmp_path / "experiment.json"
    path.write_text(json.dumps(source))
    return load_study_config(path)


def test_legacy_snapshot_default_keeps_existing_experiment_identity(tmp_path):
    current = _experiment(tmp_path)
    assert current.upstream["training"]["checkpoint_interval"] is None
    config = json.loads(current.path.read_text())
    component = tmp_path / "transformer.json"
    content = Path(config["components"]["upstream"]).read_bytes()
    config["components"]["upstream"] = str(component)
    current.path.write_text(json.dumps(config))
    component.write_bytes(content.replace(b'"checkpoint_interval": null', b'"checkpoint_interval": 20'))
    legacy = load_study_config(current.path)
    write_experiment_manifest(legacy)
    component.write_bytes(content)
    assert load_study_config(current.path).source_sha256 == legacy.source_sha256
    config["overrides"]["upstream"]["training"] = {"epochs": 5}
    current.path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="different configuration"):
        write_experiment_manifest(load_study_config(current.path))


def test_two_public_configs(tmp_path, monkeypatch):
    paths = {path.name for path in EXPERIMENT_CONFIG_DIR.glob("*.json")}
    assert paths == {"3m_75_25_disjoint_allocation.json", "3m_full_upstream_25_percent_reuse.json"}
    jetset = tmp_path / "input data" / "jetset.h5"
    run_root = tmp_path / "experiment runs"
    monkeypatch.setenv("POST_REFINE_JETSET", str(jetset))
    monkeypatch.setenv("POST_REFINE_RUN_ROOT", str(run_root))
    disjoint = load_study_config(DEFAULT_EXPERIMENT_CONFIG)
    reuse = load_study_config(EXPERIMENT_CONFIG_DIR / "3m_full_upstream_25_percent_reuse.json")
    for study in (disjoint, reuse):
        source = json.loads(study.path.read_text(encoding="utf-8"))
        assert source["overrides"]["upstream"]["loss_weights"] == {
            "jet": 1.0, "origin": 0.5, "pair": 1.5,
        }
        run = study.seeds[0]
        config = active_upstream_config(study, run)
        assert config.model_type == "upstream_origin_vertex_jet"
        assert study.upstream_directory(run) == study.output_directory / "upstream/upstream_seed1"
        assert study.downstream_directory(run, "DNN-embed", 1) == (
            study.output_directory / "downstream/upstream_seed1/DNN-embed/downstream_seed1")
        assert study.study_name == study.path.stem
        assert study.output_directory == run_root / "results" / "post_refine" / study.study_name
        assert Path(study.data["train_file"]) == jetset
        cache_dir = study.output_directory / "cache"
        assert Path(study.data["split_dir"]) == cache_dir / "splits"
        assert Path(study.data["processed_cache_dir"]) == cache_dir / "processed"
        assert Path(study.cache["root"]) == cache_dir / "frozen_features"
        assert Path(study.cache["graph_root"]) == cache_dir / "pair_graph"
    assert disjoint.data["sizes"]["a_train"] == 1_575_000
    assert reuse.data["sizes"]["a_train"] == 2_100_000
    assert reuse.data["sizes"]["b_train"] == disjoint.data["sizes"]["b_train"] == 525_000
    assert "reuse_seed" not in disjoint.data
    assert reuse.data["reuse_seed"] == 42
    assert disjoint.upstream["loss_weights"] == reuse.upstream["loss_weights"] == {
        "jet": 1, "origin": 0.5, "pair": 1.5,
    }
    assert reuse.refiners["recipes"] == ["DNN-embed", "DNN-ori-pair"]
    assert reuse.data["processed_cache_dir"] != disjoint.data["processed_cache_dir"]


def test_all_runtime_experiments_resolve_scheduler_defaults():
    for path in Path("configs/experiments").rglob("*.json"):
        study = load_study_config(path)
        upstream = upstream_values(study, study.seeds[0], stage="upstream")
        assert upstream["lr_scheduler"]["patience"] == 8
        assert upstream["lr_scheduler"]["enabled"] is True
        for kind in ("dnn", "graph"):
            if kind in study.refiners:
                assert study.refiners[kind]["lr_scheduler"]["patience"] == 4


@pytest.mark.parametrize("stage", ["upstream", "dnn", "graph"])
def test_study_rejects_invalid_scheduler_before_training(tmp_path, stage):
    original = DEFAULT_EXPERIMENT_CONFIG
    source = json.loads(original.read_text())
    source["components"] = {
        kind: str((original.parent / ref).resolve())
        for kind, ref in source["components"].items()}
    if stage == "upstream":
        source["overrides"].setdefault("upstream", {})["training"] = {"lr_scheduler": {"patience": -1}}
    else:
        source["overrides"].setdefault("refiners", {})[stage] = {"lr_scheduler": {"patience": -1}}
    path = tmp_path / "invalid.json"
    path.write_text(json.dumps(source))
    with pytest.raises(ValueError, match="lr_scheduler.patience"):
        load_study_config(path)


def test_scheduler_change_cannot_reuse_an_existing_experiment_identity(tmp_path):
    original = DEFAULT_EXPERIMENT_CONFIG
    source = json.loads(original.read_text())
    source["components"] = {
        kind: str((original.parent / ref).resolve())
        for kind, ref in source["components"].items()}
    source["experiment"]["output_root"] = str(tmp_path / "results")
    path = tmp_path / "experiment.json"
    path.write_text(json.dumps(source))
    write_experiment_manifest(load_study_config(path))
    source["overrides"].setdefault("refiners", {})["dnn"] = {"lr_scheduler": {"patience": 3}}
    path.write_text(json.dumps(source))
    with pytest.raises(ValueError):
        write_experiment_manifest(load_study_config(path))


def test_downstream_weights_follow_upstream_override(tmp_path):
    study = _experiment(tmp_path, upstream={"class_weights": {"jet_class_weights": [3, 1, 2]}})
    for kind in ("dnn", "graph"):
        assert study.refiners[kind]["loss"] == {
            "name": "weighted_cross_entropy",
            "class_weights_source": "upstream.class_weights.jet_class_weights",
            "class_weights": [3, 1, 2]}


def test_weighted_loss_cannot_reuse_historical_unweighted_manifest(tmp_path):
    weighted = _experiment(tmp_path)
    historical_values = copy.deepcopy(weighted.values)
    for kind in ("dnn", "graph"):
        historical_values["refiners"][kind].pop("loss")
    historical = type(weighted)(weighted.path, historical_values, weighted.seeds)
    manifest = write_experiment_manifest(historical)
    before = manifest.read_bytes()
    with pytest.raises(ValueError, match="different configuration"):
        write_experiment_manifest(weighted)
    assert manifest.read_bytes() == before


def test_refiner_artifact_directories_use_recipe_names():
    study = load_study_config(DEFAULT_EXPERIMENT_CONFIG)
    run = study.seeds[0]
    for name in study.refiners["recipes"]:
        assert study.downstream_directory(run, name, 1).relative_to(
            study.downstream_results_directory).parts == (run.output_name, name, "downstream_seed1")
        assert study.evaluation_directory(run, name, 1).relative_to(
            study.evaluation_results_directory).parts == (run.output_name, name, "downstream_seed1")


@pytest.mark.parametrize("reuse", [False, True], ids=["disjoint", "reuse"])
def test_prepare_data_builds_event_safe_splits(tmp_path, reuse):
    from src.pipeline.data import build_split_indices, load_split_bundle

    source = EXPERIMENT_CONFIG_DIR / ("3m_full_upstream_25_percent_reuse.json" if reuse else "3m_75_25_disjoint_allocation.json")
    raw = json.loads(source.read_text(encoding="utf-8"))
    raw["components"] = {
        key: str((source.parent / value).resolve())
        for key, value in raw["components"].items()
    }
    raw["experiment"]["output_root"] = str(tmp_path / "outputs")
    data_path = tmp_path / "jets.h5"
    split_path = tmp_path / "split"
    raw["overrides"]["data"].update(
        train_file=str(data_path), split_dir=str(split_path),
        sizes=dict(a_train=32 if reuse else 24, a_val=8, b_train=8, b_val=8, y_test=8),
    )
    config_path = tmp_path / "experiment.json"
    config_path.write_text(json.dumps(raw), encoding="utf-8")

    # Each candidate event contributes the complete 1:1:2 flavour group.
    events = np.repeat(np.arange(40), 4)
    flavours = np.tile([5, 4, 0, 0], 40)
    # Include events with one jet so the whole-event subset can have any size.
    events = np.concatenate([events, np.arange(40, 200)])
    flavours = np.concatenate([flavours, np.tile([5, 4, 0, 0], 40)])
    jet_pt = np.full(len(events), 50.0)
    jet_eta = np.zeros(len(events))
    with h5py.File(data_path, "w") as handle:
        jets = handle.create_group("jets")
        jets["eventNumber"] = events
        jets["HadronConeExclTruthLabelID"] = flavours
        jets["pt_btagJes"] = jet_pt
        jets["eta_btagJes"] = jet_eta

    assert prepare_data.main(["--config", str(config_path)]) == 0
    study = load_study_config(config_path)
    config = active_upstream_config(study, study.seeds[0])
    bundle = load_split_bundle(split_path, config=config)
    assert "split_version" not in bundle.summary
    assert len(bundle.b_train) == 8
    overlaps = bundle.summary["overlaps"]
    for holdout in ("b_val", "y_test"):
        assert overlaps[f"b_train_{holdout}"] == {"jet_overlap": 0, "event_overlap": 0}
    np.testing.assert_array_equal(bundle.a_val, bundle.b_val)

    if reuse:
        assert bundle.summary["request"]["reuse_seed"] == 42
        assert len(np.intersect1d(bundle.a_train, bundle.b_train)) == 8
        from_upstream_events = np.isin(events[bundle.a_train], events[bundle.b_train])
        np.testing.assert_array_equal(bundle.a_train[from_upstream_events], bundle.b_train)
        # B selection does not change the full-pool Transformer or its holdouts.
        del config.reuse_seed
        config.b_train = 0
        upstream = build_split_indices(config, flavours, events, jet_pt, jet_eta)
        for name in ("a_train", "a_val", "b_val", "y_test"):
            np.testing.assert_array_equal(bundle.arrays[name], upstream.arrays[name])
    else:
        assert overlaps["a_train_b_train"] == {"jet_overlap": 0, "event_overlap": 0}
    assert prepare_data.main(["--config", str(config_path)]) == 0

    manifest_path = split_path / "split_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["index_sha256"]["y_test"] = "incorrect"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="split index hash mismatch for y_test"):
        load_split_bundle(split_path)


def test_pair_graph_cache_loads_with_or_without_legacy_extra_arrays(tmp_path):
    writer = graph_cache_writer(tmp_path, length=1, tracks=2, embedding_dim=48, dtype="float32")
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


def test_failed_feature_cache_replacement_leaves_no_published_manifest(tmp_path, monkeypatch):
    from src.pipeline import feature_cache as cache

    fields = {"features": ((1, 1), "float32")}
    arrays = dict(features=np.ones((1, 1)), labels=np.array([0]),
                  source_index=np.array([10]), event_number=np.array([1]))
    writer = cache.FeatureCacheWriter(tmp_path, 1, fields)
    writer.write(**arrays)
    writer.finalize({})
    assert (tmp_path / "manifest.json").is_file()

    replacement = cache.FeatureCacheWriter(tmp_path, 1, fields)
    replacement.write(**arrays)
    replace = cache.os.replace

    def fail_after_first_array(source, destination):
        if destination.name == "labels.npy":
            raise OSError("simulated write failure")
        return replace(source, destination)

    with monkeypatch.context() as patch:
        patch.setattr(cache.os, "replace", fail_after_first_array)
        with pytest.raises(OSError, match="simulated write failure"):
            replacement.finalize({})
        replacement.abort()
    assert not (tmp_path / "manifest.json").exists()
    assert not (tmp_path / ".building").exists()
    assert not list(tmp_path.glob(".*.npy"))

    retry = cache.FeatureCacheWriter(tmp_path, 1, fields)
    retry.write(**arrays)
    retry.finalize({})
    manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    saved = cache.read_feature_cache_arrays(tmp_path, manifest, ("features",))
    np.testing.assert_array_equal(saved["source_index"], arrays["source_index"])


def test_atomic_json_preserves_previous_output_after_serialization_error(tmp_path):
    from src.pipeline.data import write_json_atomic

    path = tmp_path / "manifest.json"
    write_json_atomic(path, {"status": "complete"})
    with pytest.raises(TypeError):
        write_json_atomic(path, {"status": object()})
    assert json.loads(path.read_text(encoding="utf-8")) == {"status": "complete"}
    assert list(tmp_path.iterdir()) == [path]


def test_auxiliary_statistics_are_bound_to_the_frozen_cache(tmp_path):
    from src.evaluation.auxiliary_task_evaluation import (
        read_auxiliary_statistics, write_auxiliary_statistics)

    cache = SimpleNamespace(directory=tmp_path, manifest={
        "checkpoint_sha256": "checkpoint", "split_index_sha256": "split",
        "source_index_sha256": "source", "source_count": 1,
    })
    assert read_auxiliary_statistics(cache) is None
    statistics = {"track_origin": {}, "track_pair": {}}
    write_auxiliary_statistics(cache, statistics)
    assert read_auxiliary_statistics(cache) == statistics
    cache.manifest["checkpoint_sha256"] = "different checkpoint"
    with pytest.raises(ValueError, match="auxiliary statistics do not match"):
        read_auxiliary_statistics(cache)


def test_roc_and_auc_use_the_same_tie_groups():
    from src.evaluation.jet_metrics import evaluate_jet_predictions

    probabilities = np.full((3, 3), 1 / 3)
    for labels in ([0, 1, 2], [2, 1, 0]):
        result = evaluate_jet_predictions(labels, probabilities)
        np.testing.assert_array_equal(result.roc_curves[0, 1], [[0, 1], [0, 1]])
        assert result.metrics["b_vs_c_at_b70_auc"] == 0.5


def test_explicit_aggregate_reports_missing_seed_results(tmp_path, monkeypatch, capsys):
    from scripts import evaluate

    monkeypatch.setenv("POST_REFINE_RUN_ROOT", str(tmp_path))
    with pytest.raises(SystemExit) as error:
        evaluate.main(["--config", str(DEFAULT_EXPERIMENT_CONFIG), "--aggregate-upstream-seeds"])
    assert error.value.code == 2
    assert "Missing 125 per-seed rejection comparison(s)" in capsys.readouterr().err
    assert not list(tmp_path.rglob("rejection_comparison_upstream_seed_mean.json"))
