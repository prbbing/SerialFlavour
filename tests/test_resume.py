"""Regression tests for restarting and reusing training outputs."""
import json
import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from src.pipeline.checkpoints import EpochCheckpoint, save_atomic, training_state
from src.pipeline.experiment_config import seed_everything
from src.runtime.preflight import upstream_hash


@pytest.mark.parametrize("workers", [0, 1])
def test_restart_preserves_shuffle_dropout_and_optimizer(tmp_path, workers):
    def train(path, stop):
        seed_everything(123)
        loader = torch.utils.data.DataLoader(
            torch.arange(24).float().reshape(12, 2), batch_size=3, shuffle=True,
            num_workers=workers, persistent_workers=bool(workers),
            generator=torch.Generator().manual_seed(11))
        model = torch.nn.Sequential(torch.nn.Dropout(0.3), torch.nn.Linear(2, 1))
        optimizer = torch.optim.AdamW(model.parameters())
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=1)
        checkpoint = EpochCheckpoint(path, {"seed": 123}, model, optimizer,
                                     scheduler, [loader], torch.device("cpu"))
        history = checkpoint.restore()
        for _ in range(len(history), stop):
            order = []
            for x in loader:
                order.extend(x[:, 0].tolist())
                optimizer.zero_grad()
                loss = model(x).square().mean()
                loss.backward()
                optimizer.step()
            scheduler.step(1.0)
            history.append([order, loss.item(), random.random(), float(np.random.rand())])
            checkpoint.save(history)
        return model.state_dict(), history

    reference, expected = train(tmp_path / "continuous.pt", 5)
    path = tmp_path / "last.pt"
    train(path, 2)
    train(path, 3)
    result, actual = train(path, 5)
    assert actual == expected
    for key in result:
        assert torch.equal(reference[key], result[key])


def test_failed_save_keeps_previous_epoch(tmp_path, monkeypatch):
    path = tmp_path / "last.pt"
    save_atomic(path, {"checkpoint_version": 1, "epoch": 4})
    def fail(payload, pending):
        pending.write_bytes(b"partial")
        raise OSError("disk full")
    monkeypatch.setattr(torch, "save", fail)
    with pytest.raises(OSError, match="disk full"):
        save_atomic(path, {})
    assert torch.load(path, weights_only=True)["epoch"] == 4
    assert not path.with_suffix(".pt.pending").exists()


def test_upstream_reuse_and_completion(tmp_path):
    weights = tmp_path / "best_jet.pt"
    marker = tmp_path / "last.pt"
    save_atomic(weights, {"weight": torch.zeros(1)})
    study = SimpleNamespace(checkpoint=lambda run: weights, upstream_from=None,
                            data={"train_file": str(weights), "split_dir": str(tmp_path)})
    run = SimpleNamespace(seed=1)
    with pytest.raises(ValueError, match="Preserving"):
        upstream_hash(study, run)
    study.upstream_from = "parent"
    (tmp_path / "config.json").write_text(json.dumps({"seed": 1, "train_file": str(weights)}))
    with pytest.raises(FileNotFoundError):
        upstream_hash(study, run)
    split = {"request": {"source_size": weights.stat().st_size,
                         "source_mtime_ns": weights.stat().st_mtime_ns}}
    for key in ("index_sha256", "event_sha256"):
        split[key] = dict.fromkeys(["a_train", "a_val", "y_test"], "same")
    (tmp_path / "split_manifest.json").write_text(json.dumps(split))
    digest = upstream_hash(study, run)
    assert digest
    save_atomic(marker, {"weight": torch.ones(1)})
    assert upstream_hash(study, run) == digest
    (tmp_path / "run_manifest.json").write_text(json.dumps({"training_summary": {"epochs_completed": 3}}))
    marker.unlink()
    assert training_state(marker) == "complete"
    save_atomic(marker, {"checkpoint_version": 1})
    assert upstream_hash(study, run) is None


def test_launcher_preserves_resume_directory(tmp_path, monkeypatch):
    from src.runtime import experiment
    study = SimpleNamespace(output_directory=tmp_path, path=tmp_path / "experiment.json",
                            source_sha256="config")
    options = SimpleNamespace(stop=SimpleNamespace(is_set=lambda: False))
    marker = tmp_path / "seed" / "last.pt"
    marker.parent.mkdir()
    save_atomic(marker, {"checkpoint_version": 1, "epoch": 3})
    def execute(*args):
        assert torch.load(marker, weights_only=True)["epoch"] == 3
        return 0
    monkeypatch.setattr(experiment, "execute", execute)
    experiment.run_stage(study, options, "seed", "train_upstream", (), marker, "0")
    assert not (tmp_path / "interrupted").exists()
