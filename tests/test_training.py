"""Check upstream and downstream training loops and their script entry points."""

import copy
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from src.pipeline.experiment_config import DEFAULT_EXPERIMENT_CONFIG, load_study_config


def test_upstream_trainer_monitors_jet_loss_and_preserves_best_checkpoint(tmp_path, monkeypatch):
    from scripts import train_upstream as command
    from src.pipeline import upstream_training as module
    from src.pipeline.experiment_config import active_upstream_config
    study = load_study_config(DEFAULT_EXPERIMENT_CONFIG)
    run = study.seeds[0]
    config = active_upstream_config(study, run)
    config.gpu_ids, config.torch_compile, config.tensorboard_enabled = [-1], False, False
    config.epochs = 12
    output = tmp_path / "upstream"
    fake_study = SimpleNamespace(
        path=tmp_path / "experiment.json", experiment_name="test",
        source_sha256="test", selected_seeds=lambda *args: [run],
        upstream_directory=lambda *args: output)
    monkeypatch.setattr(command, "load_study_config", lambda *args: fake_study)
    monkeypatch.setattr(command, "write_experiment_manifest", lambda *args: tmp_path / "manifest.json")
    monkeypatch.setattr(module, "materialize_upstream_config", lambda *args, **kwargs: "test")
    monkeypatch.setattr(module, "active_upstream_config", lambda *args, **kwargs: config)
    monkeypatch.setattr(module, "load_split_bundle", lambda *args, **kwargs: SimpleNamespace(summary={}))
    monkeypatch.setattr(module, "choose_device", lambda *args: torch.device("cpu"))
    batch = {"X": torch.randn(6, 2), "jet_X": torch.zeros(6, 2),
             "mask": torch.ones(6, 1, dtype=torch.bool), "y": torch.tensor([0, 1, 2, 0, 1, 2])}
    loader = [batch]
    class Loader(list):
        dataset = list(range(6))
    monkeypatch.setattr(module, "create_loader", lambda *args, **kwargs: (Loader(loader), None))
    class Model(torch.nn.Linear):
        def forward(self, x, *args):
            return {"jet_logits": super().forward(x)}
    monkeypatch.setattr(module, "build_upstream_transformer", lambda *args: Model(2, 3))
    def losses(output, batch, *args, **kwargs):
        jet = torch.nn.functional.cross_entropy(output["jet_logits"], batch["y"])
        return {"total": jet, "jet": jet, "origin": jet * 0, "pair": jet * 0}
    monkeypatch.setattr(module, "upstream_losses", losses)
    call = 0
    def evaluate(*args):
        nonlocal call
        call += 1
        # Total keeps improving; only jet CE should trigger decay.
        return {"total": 2.0 / call, "jet": 1.0, "origin": 0.0, "pair": 0.0, "jet_accuracy": 1 / 3}
    monkeypatch.setattr(module, "evaluate_loss", evaluate)
    def plot_history(*args):
        assert torch.load(output / "last.pt", weights_only=True)["epoch"] == 12

    monkeypatch.setattr(module, "_plot_training_history", plot_history)
    save = module.EpochCheckpoint.save
    def interrupt(self, history):
        save(self, history)
        if len(history) == 10:
            raise InterruptedError
    monkeypatch.setattr(module.EpochCheckpoint, "save", interrupt)
    with pytest.raises(InterruptedError):
        command.main(["--config", "test", "--seed", "1"])
    assert call == 10
    with pytest.raises(ValueError, match="mismatch"):
        command.main(["--config", "test", "--seed", "1", "--patience", "9"])
    monkeypatch.setattr(module.EpochCheckpoint, "save", save)
    assert command.main(["--config", "test", "--seed", "1"]) == 0
    assert call == 12
    assert not list(output.glob("epoch_*.pt"))
    assert "checkpoint_version" not in torch.load(output / "last.pt", weights_only=True)
    assert (output / "last.pt").is_file()
    history_path = output / "training_history.json"
    history = history_path.read_bytes()
    assert command.main(["--config", "test", "--seed", "1", "--skip-complete"]) == 0
    with pytest.raises(FileExistsError, match="completion marker already exists"):
        command.main(["--config", "test", "--seed", "1"])
    assert history_path.read_bytes() == history
    payload = json.loads(history)
    rows = payload["epochs"]
    assert rows[9]["lr"] == 1e-3 and rows[9]["lr_next"] == 5e-4
    assert rows[10]["lr"] == 5e-4
    manifest = json.loads((output / "run_manifest.json").read_text())
    assert manifest["training_summary"]["best_jet_epoch"] == 1
    assert manifest["training_summary"]["best_total_epoch"] == 12
    assert manifest["lr_scheduler"]["metric"] == "a_val.jet_cross_entropy"


@pytest.mark.parametrize("kind", ["dnn", "graph"])
@pytest.mark.parametrize("fail_validation_export", [False, True])
def test_real_downstream_training_and_validation_use_weighted_ce(
        tmp_path, monkeypatch, kind, fail_validation_export):
    from src.pipeline import downstream_training as module
    from src.models import downstream_refiners
    loss_metadata = {
        "name": "weighted_cross_entropy", "class_weights": [3, 1, 2],
        "class_weights_source": "upstream.class_weights.jet_class_weights"}
    config = {
        "learning_rate": 1e-3, "weight_decay": 1e-4, "hidden_dims": [4],
        "dropout": 0.0, "epochs": 1, "batch_size": 6,
        "early_stopping_patience": 10, "tensorboard": {"enabled": False},
        "loss": loss_metadata}
    output = tmp_path / kind
    run = SimpleNamespace(seed=1, output_name="upstream_seed1")
    study = SimpleNamespace(
        refiners={kind: config}, path=tmp_path / "experiment.json",
        source_sha256="test",
        downstream_directory=lambda *args: output,
        checkpoint=lambda *args: tmp_path / "upstream.pt")
    features = torch.tensor([[1., 0.], [0., 1.], [1., 1.], [2., -1.], [-1., 2.], [-1., -1.]])
    labels = torch.tensor([0, 1, 2, 2, 2, 0])
    cache = SimpleNamespace(
        recipe_columns=lambda recipe: np.arange(2),
        recipe_names=lambda recipe: ["x", "z"], labels=labels.numpy(),
        source_index=np.arange(6), event_number=np.arange(6), manifest={},
        track_embedding=np.zeros((6, 2, 2)))
    monkeypatch.setattr(module, "FeatureCaches", lambda *args: SimpleNamespace(
        frozen=lambda _: cache, graph=lambda _: cache))
    monkeypatch.setattr(module, "fit_normalization", lambda *args: (np.zeros(2), np.ones(2)))
    marker = output / ("last_dnn.pt" if kind == "dnn" else "last_graph_refiner.pt")

    def validation_metrics(*args):
        assert torch.load(marker, weights_only=True)["epoch"] == 1
        if fail_validation_export:
            raise RuntimeError("validation export failed")
        return {}

    monkeypatch.setattr(module, "probability_metrics", validation_metrics)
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
        monkeypatch.setattr(downstream_refiners, "create_tabular_loader", lambda *args, **kwargs: [(features, labels)])
        monkeypatch.setattr(downstream_refiners, "TabularDNN", lambda *args: model)
        recipe = "DNN-embed"
    else:
        monkeypatch.setattr(module, "resolve_graph_config", lambda requested, *args, **kwargs: requested)
        monkeypatch.setattr(downstream_refiners, "GraphDNNRefiner", lambda *args: model)
        batch = {"context": features, "y": labels, "node_values": torch.zeros(6, 2, 2),
                 "pair_probs": torch.zeros(6, 2, 2), "track_mask": torch.ones(6, 2, dtype=torch.bool)}
        monkeypatch.setattr(downstream_refiners, "create_graph_loader", lambda *args, **kwargs: [batch])
        recipe = "DNN-graph"

    if fail_validation_export:
        with pytest.raises(RuntimeError, match="validation export failed"):
            module.train_downstream(study, run, recipe, 1, skip_complete=False)
        assert torch.load(marker, weights_only=True)["epoch"] == 1
        assert not marker.with_suffix(".pt.pending").exists()
        assert not (output / "run_manifest.json").exists()
        fail_validation_export = False

    module.train_downstream(study, run, recipe, 1, skip_complete=False)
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


@pytest.mark.parametrize("kind", ["dnn", "graph"])
def test_downstream_trainer_steps_before_unchanged_early_stop(tmp_path, monkeypatch, kind):
    from src.pipeline import downstream_training as module
    from src.models import downstream_refiners
    config = {
        "learning_rate": 1e-3, "weight_decay": 1e-4, "hidden_dims": [4],
        "dropout": 0.0, "epochs": 20, "batch_size": 6, "early_stopping_patience": 10,
        "lr_scheduler": {"patience": 4}, "tensorboard": {"enabled": False},
        "loss": {"name": "weighted_cross_entropy", "class_weights": [2, 2, 1],
                 "class_weights_source": "upstream.class_weights.jet_class_weights"}}
    run = SimpleNamespace(seed=1, output_name="upstream_seed1")
    output = tmp_path / kind
    study = SimpleNamespace(
        refiners={kind: config}, path=tmp_path / "experiment.json",
        source_sha256="test",
        downstream_directory=lambda *args: output,
        checkpoint=lambda *args: tmp_path / "upstream.pt")
    cache = SimpleNamespace(
        recipe_columns=lambda recipe: np.arange(2),
        recipe_names=lambda recipe: ["x", "z"], labels=np.array([0, 1, 2, 0, 1, 2]),
        source_index=np.arange(6), event_number=np.arange(6), manifest={},
        track_embedding=np.zeros((6, 2, 2)))
    monkeypatch.setattr(module, "FeatureCaches", lambda *args: SimpleNamespace(
        frozen=lambda _: cache, graph=lambda _: cache))
    monkeypatch.setattr(module, "fit_normalization", lambda *args: (np.zeros(2), np.ones(2)))
    monkeypatch.setattr(module, "probability_metrics", lambda *args: {})
    monkeypatch.setattr(module, "choose_device", lambda *args: torch.device("cpu"))
    features, labels = torch.randn(6, 2), torch.tensor(cache.labels, dtype=torch.long)
    def evaluate(model, loader, device, *, criterion, batch_inputs, collect=True):
        result = {"loss": 1.0, "accuracy": 1 / 3}
        if collect:
            result.update(labels=cache.labels, probabilities=np.full((6, 3), 1 / 3))
        return result
    monkeypatch.setattr(module, "evaluate_refiner", evaluate)
    if kind == "dnn":
        monkeypatch.setattr(downstream_refiners, "create_tabular_loader", lambda *args, **kwargs: [(features, labels)])
        recipe = "DNN-embed"
    else:
        class GraphModel(torch.nn.Linear):
            def forward(self, context, *args):
                return super().forward(context)
        monkeypatch.setattr(module, "resolve_graph_config", lambda requested, *args, **kwargs: requested)
        monkeypatch.setattr(downstream_refiners, "GraphDNNRefiner", lambda *args: GraphModel(2, 3))
        batch = {"context": features, "y": labels, "node_values": torch.zeros(6, 2, 2),
                 "pair_probs": torch.zeros(6, 2, 2), "track_mask": torch.ones(6, 2, dtype=torch.bool)}
        monkeypatch.setattr(downstream_refiners, "create_graph_loader", lambda *args, **kwargs: [batch])
        recipe = "DNN-graph"
    save = module.EpochCheckpoint.save
    def interrupt(self, history):
        save(self, history)
        if len(history) == 7:
            raise InterruptedError
    monkeypatch.setattr(module.EpochCheckpoint, "save", interrupt)
    with pytest.raises(InterruptedError):
        module.train_downstream(study, run, recipe, 1, skip_complete=False)
    monkeypatch.setattr(module.EpochCheckpoint, "save", save)
    module.train_downstream(study, run, recipe, 1, skip_complete=True)
    payload = json.loads((output / "training_history.json").read_text())
    rows = payload["epochs"]
    assert len(rows) == 11  # LR changes do not reset early-stopping patience.
    assert rows[5]["lr"] == 1e-3 and rows[5]["lr_next"] == 5e-4
    assert rows[6]["lr"] == 5e-4
    manifest = json.loads((output / "run_manifest.json").read_text())
    assert manifest["training_summary"]["best_epoch"] == 1
    assert manifest["lr_scheduler"]["metric"] == "b_val.weighted_cross_entropy"
    assert payload["lr_scheduler"]["config"]["patience"] == 4
    best_name, last_name = (("best_dnn.pt", "last_dnn.pt") if kind == "dnn" else
                            ("best_graph_refiner.pt", "last_graph_refiner.pt"))
    best = torch.load(output / best_name, weights_only=True)
    last = torch.load(output / last_name, weights_only=True)
    assert any(not torch.equal(best[name], last[name]) for name in best)


def test_refiner_cli_defaults_to_all_configured_recipes(monkeypatch, tmp_path):
    from scripts import train_downstream

    run = SimpleNamespace(seed=1, output_name="upstream_seed1")
    study = SimpleNamespace(
        data={"sizes": {"b_train": 6}},
        refiners={"recipes": ["DNN-embed", "DNN-graph", "DNN-origin"]},
        selected_seeds=lambda _: (run,), selected_downstream_seeds=lambda _: (2,))
    monkeypatch.setattr(train_downstream, "load_study_config", lambda _: study)
    monkeypatch.setattr(train_downstream, "write_experiment_manifest", lambda _: tmp_path / "manifest.json")
    selected = []

    def record_recipe(study, run, recipe, seed, *, skip_complete):
        selected.append((recipe, seed))

    monkeypatch.setattr(train_downstream, "train_downstream", record_recipe)
    assert train_downstream.main(["--config", "study.json"]) == 0
    assert selected == [("DNN-embed", 2), ("DNN-graph", 2), ("DNN-origin", 2)]
    assert train_downstream.main(["--config", "study.json", "--recipe", "DNN-embed"]) == 0
    assert selected[-1] == ("DNN-embed", 2)
    with pytest.raises(SystemExit) as error:
        train_downstream.main(["--config", "study.json", "--recipe", "DNN-pair"])
    assert error.value.code == 2
