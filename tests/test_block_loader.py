import json

import numpy as np
import pytest
import torch

from src.pipeline import configs
from src.pipeline.block_loader import BlockLoader
from src.pipeline.upstream_training import training_loader_settings


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="needs CUDA"))])
@pytest.mark.parametrize("n,block,batch", [(131, 16, 4), (91, 7, 13), (5, 16, 16)])
def test_block_batches(tmp_path, device, n, block, batch):
    np.save(tmp_path / "x.npy", np.arange(n, dtype=np.float32)[:, None])
    arrays = {"X": np.load(tmp_path / "x.npy", mmap_mode="r"), "id": np.arange(n),
              "mask": np.arange(n) % 2 == 0}

    def make(seed):
        return BlockLoader(arrays, device=device, batch_size=batch, block_size=block, seed=seed)

    def epoch(loader):
        batches = list(loader)
        assert len(batches) == len(loader) == (n + batch - 1) // batch
        assert all(len(b["id"]) == batch for b in batches[:-1])
        assert all(b["id"].device.type == device for b in batches)
        result = {k: torch.cat([b[k] for b in batches]).cpu() for k in arrays}
        ids = result["id"]
        assert sorted(ids.tolist()) == list(range(n))
        assert torch.equal(result["X"][:, 0], ids.float())
        assert torch.equal(result["mask"], ids % 2 == 0)
        return ids.tolist()

    loader = make(13)
    first = epoch(loader)
    state = loader.generator.get_state()
    second = epoch(loader)
    resumed = make(13)
    resumed.generator.set_state(state)
    assert epoch(resumed) == second
    assert epoch(make(13)) == first
    if n > 10:
        assert first != second and first != epoch(make(14))


def test_loading_modes_and_legacy_checkpoint(tmp_path, monkeypatch):
    path = tmp_path / "last.pt"
    device = torch.device("cuda")
    monkeypatch.setattr(configs, "TRAIN_LOADING", "gpu_block_shuffle")
    settings = training_loader_settings(device, path)
    assert settings == dict(strategy="gpu_block_shuffle", block_size=131072, num_buffers=2)
    assert training_loader_settings(torch.device("cpu"), path)["strategy"] == "global_shuffle"
    legacy = [None] * 6
    torch.save({"identity": json.dumps(legacy)}, path)
    assert training_loader_settings(device, path)["strategy"] == "global_shuffle"
    monkeypatch.setattr(configs, "TRAIN_LOADING", "global_shuffle")
    assert training_loader_settings(device, tmp_path / "new")["strategy"] == "global_shuffle"
    torch.save({"identity": json.dumps(legacy + [{"data_loading": settings}])}, path)
    assert training_loader_settings(device, path) == settings
