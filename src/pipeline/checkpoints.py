"""Epoch boundaries shared by the Transformer and refiner trainers."""
import json
import random

import numpy as np
import torch


def save_atomic(path, payload):
    pending = path.with_suffix(".pt.pending")
    try:
        torch.save(payload, pending)
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def training_state(path):
    """Missing, resumable, or finished (including legacy weight-only files)."""
    manifest = path.parent / "run_manifest.json"
    if manifest.is_file():
        summary = json.loads(manifest.read_text(encoding="utf-8")).get("training_summary")
        if not summary or summary.get("epochs_completed", 0) <= 0:
            raise ValueError(f"Invalid training summary: {manifest}")
        if not path.is_file():
            return "complete"
    elif not path.is_file():
        return "missing"
    payload = load(path)
    if "checkpoint_version" in payload:
        return "resume"
    if not payload or not all(torch.is_tensor(v) for v in payload.values()):
        raise ValueError(f"Invalid model weights: {path}")
    # If finalization was interrupted after the manifest was written, the
    # versioned checkpoint above still takes precedence and replays exports.
    # Older trainers published pure weights only after the final exports.
    return "complete"


def load(path):
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise ValueError(f"Cannot read checkpoint: {path}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"Invalid checkpoint: {path}")
    return payload


def _generator(loader):
    return getattr(getattr(loader, "sampler", None), "generator", None) or getattr(loader, "generator", None)


class EpochCheckpoint:
    def __init__(self, path, identity, model, optimiser, scheduler, loaders, device):
        self.path = path
        self.identity = json.dumps(identity, sort_keys=True)
        self.model = model
        self.optimiser = optimiser
        self.scheduler = scheduler
        self.loaders = loaders
        self.device = device

    def restore(self):
        if not self.path.exists():
            return []
        state = load(self.path)
        if state.get("checkpoint_version") != 1 or state.get("identity") != self.identity:
            raise ValueError(f"Checkpoint configuration or input mismatch: {self.path}")
        history = state["history"]
        if not history or len(history) != state["epoch"]:
            raise ValueError(f"Invalid checkpoint history: {self.path}")
        self.model.load_state_dict(state["model"])
        self.optimiser.load_state_dict(state["optimizer"])
        if self.scheduler is not None:
            self.scheduler.load_state_dict(state["scheduler"])
        for loader, rng in zip(self.loaders, state["loaders"], strict=True):
            if rng is not None:
                generator = _generator(loader)
                generator.set_state(rng)
                if loader.persistent_workers:
                    # Recreating workers consumes a base seed. Keep that extra
                    # draw off the sampler stream used by uninterrupted epochs.
                    loader.generator = torch.Generator().set_state(rng)
        random.setstate(state["python"])
        name, keys, pos, gaussian, cached = state["numpy"]
        np.random.set_state((name, np.asarray(keys, dtype=np.uint32), pos, gaussian, cached))
        torch.set_rng_state(state["torch"])
        if self.device.type == "cuda":
            torch.cuda.set_rng_state(state["cuda"], self.device)
        print(f"Restored {self.path} after epoch {len(history)}")
        return history

    def save(self, history):
        name, keys, *rest = np.random.get_state()
        save_atomic(self.path, {
            "checkpoint_version": 1, "identity": self.identity,
            "epoch": len(history), "history": history,
            "model": self.model.state_dict(), "optimizer": self.optimiser.state_dict(),
            "scheduler": self.scheduler.state_dict() if self.scheduler is not None else None,
            "python": random.getstate(), "numpy": (name, keys.tolist(), *rest),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state(self.device) if self.device.type == "cuda" else None,
            "loaders": [g.get_state() if (g := _generator(loader)) is not None else None
                        for loader in self.loaders],
        })
