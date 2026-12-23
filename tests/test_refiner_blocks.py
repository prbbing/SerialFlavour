"""Check block loading, validation order and restart with both real refiners."""
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from src.pipeline import configs, downstream_training as trainer
from src.pipeline.block_loader import training_loader_settings


@pytest.mark.parametrize("recipe", ["DNN-ori-pair", "DNN-graph"])
def test_refiner_block_resume(tmp_path, monkeypatch, recipe):
    rng = np.random.default_rng(7)
    n = 27
    cache = SimpleNamespace(
        recipe_columns=lambda _: np.array([2, 0]), recipe_names=lambda _: ["c", "a"],
        features=rng.normal(size=(n, 3)).astype("float32"), labels=np.arange(n) % 3,
        track_embedding=rng.normal(size=(n, 4, 5)).astype("float32"),
        pair_probs=rng.random((n, 4, 4), dtype=np.float32),
        track_mask=np.ones((n, 4), dtype=bool), source_index=np.arange(n),
        event_number=np.arange(n), manifest={})
    monkeypatch.setattr(trainer, "FeatureCaches", lambda *_: SimpleNamespace(
        frozen=lambda _: cache, graph=lambda _: cache))
    monkeypatch.setattr(configs, "TRAIN_LOADING", "gpu_block_shuffle")
    monkeypatch.setattr(configs, "BLOCK_SIZE", 8)
    if not torch.cuda.is_available():
        # Exercise the same batching algorithm using its portable CPU backend.
        monkeypatch.setattr(trainer, "training_loader_settings",
                            lambda _, path: training_loader_settings(torch.device("cuda"), path))
    config = dict(gpu_ids=[-1], learning_rate=0.001, batch_size=6, epochs=2,
                  hidden_dim=4, num_layers=1, output_dim="track_embedding_dim",
                  hidden_dims=[8], dropout=0.1, early_stopping_patience=3,
                  tensorboard={"enabled": False}, loss={"class_weights": [1, 1, 2]})
    run = SimpleNamespace(seed=3, output_name="upstream_seed3")
    refiner = trainer.refiner_type(recipe)
    out = tmp_path / "reference"
    study = SimpleNamespace(refiners={refiner.config_key: config}, source_sha256="test",
                            path=tmp_path / "study.json", checkpoint=lambda _: tmp_path / "up.pt",
                            downstream_directory=lambda *_: out)

    def train():
        trainer.train_downstream(study, run, recipe, 1, skip_complete=False)
        return torch.load(out / refiner.last_checkpoint, map_location="cpu", weights_only=True)

    expected = train()
    out = tmp_path / "resumed"
    save = trainer.EpochCheckpoint.save

    def interrupt(self, history):
        save(self, history)
        raise InterruptedError

    with monkeypatch.context() as patch:
        patch.setattr(trainer.EpochCheckpoint, "save", interrupt)
        with pytest.raises(InterruptedError):
            train()
    monkeypatch.setattr(configs, "TRAIN_LOADING", "global_shuffle")
    actual = train()
    for name in actual:
        torch.testing.assert_close(actual[name], expected[name])
    manifest = json.loads((out / "run_manifest.json").read_text())
    assert manifest["data_loading"] == {"strategy": "gpu_block_shuffle",
                                        "block_size": 8, "num_buffers": 2}
    assert manifest["training_summary"]["train_samples"] == n
    with np.load(out / "validation_predictions.npz") as values:
        np.testing.assert_array_equal(values["source_index"], cache.source_index)
        np.testing.assert_array_equal(values["y"], cache.labels)
