"""Check inherited class weights, real trainer gradients and loss provenance."""

import copy
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from src.parallel_refine.config import (
    DEFAULT_EXPERIMENT_CONFIG, load_study_config, write_experiment_manifest)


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


def test_downstream_weights_follow_upstream_override(tmp_path):
    study = _experiment(tmp_path, parallel={"class_weights": {"jet_class_weights": [3, 1, 2]}})
    for kind in ("dnn", "graph"):
        assert study.refiners[kind]["loss"] == {
            "name": "weighted_cross_entropy",
            "class_weights_source": "parallel.class_weights.jet_class_weights",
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


@pytest.mark.parametrize("kind", ["dnn", "graph"])
@pytest.mark.parametrize("fail_validation_export", [False, True])
def test_real_downstream_training_and_validation_use_weighted_ce(
        tmp_path, monkeypatch, kind, fail_validation_export):
    from scripts import train_refiner as module
    from src.parallel_refine import refiner_training
    loss_metadata = {
        "name": "weighted_cross_entropy", "class_weights": [3, 1, 2],
        "class_weights_source": "parallel.class_weights.jet_class_weights"}
    config = {
        "learning_rate": 1e-3, "weight_decay": 1e-4, "hidden_dims": [4],
        "dropout": 0.0, "epochs": 1, "batch_size": 6,
        "early_stopping_patience": 10, "tensorboard": {"enabled": False},
        "loss": loss_metadata}
    output = tmp_path / kind
    run = SimpleNamespace(seed=1, output_name="parallel_seed1")
    study = SimpleNamespace(
        refiners={kind: config}, path=tmp_path / "experiment.json",
        source_sha256="test", experiment_markers={},
        refiner_directory=lambda *args: output,
        checkpoint=lambda *args: tmp_path / "upstream.pt")
    features = torch.tensor([[1., 0.], [0., 1.], [1., 1.], [2., -1.], [-1., 2.], [-1., -1.]])
    labels = torch.tensor([0, 1, 2, 2, 2, 0])
    cache = SimpleNamespace(
        recipe_columns=lambda recipe: np.arange(2),
        recipe_names=lambda recipe: ["x", "z"], labels=labels.numpy(),
        source_index=np.arange(6), event_number=np.arange(6), manifest={},
        track_embedding=np.zeros((6, 2, 2)))
    monkeypatch.setattr(module, "load_frozen_cache", lambda *args: cache)
    monkeypatch.setattr(module, "fit_normalization", lambda *args: (np.zeros(2), np.ones(2)))
    marker = output / ("last_dnn.pt" if kind == "dnn" else "last_graph_refiner.pt")

    def validation_metrics(*args):
        assert not marker.exists()
        if fail_validation_export:
            raise RuntimeError("validation export failed")
        return {}

    monkeypatch.setattr(refiner_training, "probability_metrics", validation_metrics)
    monkeypatch.setattr(module, "choose_device", lambda *args: torch.device("cpu"))

    class Model(torch.nn.Linear):
        def forward(self, context, *args):
            return super().forward(context)

    torch.manual_seed(42)
    model = Model(2, 3)
    reference = copy.deepcopy(model)
    weights = torch.tensor(loss_metadata["class_weights"], dtype=torch.float32)
    expected_train = torch.nn.functional.cross_entropy(reference(features), labels, weight=weights)
    ordinary_train = torch.nn.functional.cross_entropy(reference(features), labels)
    assert not torch.isclose(expected_train, ordinary_train)
    expected_train.backward()
    gradients = {}
    for name, parameter in model.named_parameters():
        parameter.register_hook(lambda gradient, name=name: gradients.update({name: gradient.clone()}))

    if kind == "dnn":
        monkeypatch.setattr(module, "create_tabular_loader", lambda *args, **kwargs: [(features, labels)])
        monkeypatch.setattr(module, "TabularDNN", lambda *args: model)
        recipe = "DNN-embed"
    else:
        monkeypatch.setattr(module, "load_graph_cache", lambda *args: cache)
        monkeypatch.setattr(module, "resolve_graph_config", lambda requested, *args, **kwargs: requested)
        monkeypatch.setattr(module, "save_graph_description", lambda *args, **kwargs: None)
        monkeypatch.setattr(module, "GraphDNNRefiner", lambda *args: model)
        batch = {"context": features, "y": labels, "node_values": torch.zeros(6, 2, 2),
                 "pair_probs": torch.zeros(6, 2, 2), "track_mask": torch.ones(6, 2, dtype=torch.bool)}
        monkeypatch.setattr(module, "create_graph_loader", lambda *args, **kwargs: [batch])
        recipe = "DNN-graph"

    if fail_validation_export:
        with pytest.raises(RuntimeError, match="validation export failed"):
            module._train_one(study, run, recipe, 1, skip_complete=False)
        assert not marker.exists()
        assert not marker.with_suffix(".pt.pending").exists()
        assert not (output / "run_manifest.json").exists()
        return

    module._train_one(study, run, recipe, 1, skip_complete=False)
    assert marker.is_file()
    for name, parameter in reference.named_parameters():
        torch.testing.assert_close(gradients[name], parameter.grad)
    with torch.no_grad():
        expected_val = torch.nn.functional.cross_entropy(model(features), labels, weight=weights).item()
    history = json.loads((output / "training_history.json").read_text())
    row = history["epochs"][0]
    assert row["train_cross_entropy"] == pytest.approx(expected_train.item())
    assert row["val_cross_entropy"] == pytest.approx(expected_val)
    assert row["saved_best"] is True
    assert history["loss"] == loss_metadata
    manifest = json.loads((output / "run_manifest.json").read_text())
    assert manifest["loss"] == loss_metadata
    assert manifest["training_summary"]["best_validation_cross_entropy"] == pytest.approx(expected_val)
    assert manifest["lr_scheduler"]["metric"] == "b_val.weighted_cross_entropy"
    metrics = json.loads((output / "validation_metrics.json").read_text())
    assert metrics["weighted_cross_entropy"] == pytest.approx(expected_val)
    assert metrics["loss"] == loss_metadata


def test_refiner_cli_defaults_to_all_configured_recipes(monkeypatch, tmp_path):
    from scripts import train_refiner

    run = SimpleNamespace(seed=1, output_name="parallel_seed1")
    study = SimpleNamespace(
        data={"sizes": {"b_train": 6}},
        refiners={"recipes": ["DNN-embed", "DNN-graph", "DNN-origin"]},
        selected_seeds=lambda _: (run,), selected_downstream_seeds=lambda _: (2,))
    monkeypatch.setattr(train_refiner, "load_study_config", lambda _: study)
    monkeypatch.setattr(train_refiner, "write_experiment_manifest", lambda _: tmp_path / "manifest.json")
    selected = []

    def record_recipe(study, run, recipe, seed, *, skip_complete):
        selected.append((recipe, seed))

    monkeypatch.setattr(train_refiner, "_train_one", record_recipe)
    assert train_refiner.main(["--config", "study.json"]) == 0
    assert selected == [("DNN-embed", 2), ("DNN-graph", 2), ("DNN-origin", 2)]
    assert train_refiner.main(["--config", "study.json", "--recipe", "DNN-embed"]) == 0
    assert selected[-1] == ("DNN-embed", 2)
    with pytest.raises(SystemExit) as error:
        train_refiner.main(["--config", "study.json", "--recipe", "DNN-pair"])
    assert error.value.code == 2


def test_refiner_artifact_directories_use_recipe_names():
    study = load_study_config(DEFAULT_EXPERIMENT_CONFIG)
    run = study.seeds[0]
    for name in study.refiners["recipes"]:
        assert study.refiner_directory(run, name, 1).relative_to(
            study.refiner_results_directory).parts == (run.output_name, name, "dnn_seed1")
        assert study.evaluation_directory(run, name, 1).relative_to(
            study.evaluation_results_directory).parts == (run.output_name, name, "dnn_seed1")
