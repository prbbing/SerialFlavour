"""Device selection, TensorBoard setup, and CSV histories shared by both trainers."""

from __future__ import annotations

from collections.abc import Mapping
import csv
from pathlib import Path

import torch


def create_tensorboard_writer(log_dir: str | Path):
    """Create a TensorBoard writer, with an actionable dependency error."""
    try:
        from torch.utils.tensorboard import SummaryWriter
    except ImportError as error:
        raise RuntimeError(
            "TensorBoard logging is enabled but unavailable. Install it with "
            "`pip install tensorboard`, or set tensorboard.enabled to false in the training configuration."
        ) from error
    return SummaryWriter(str(log_dir))


def choose_device(config) -> torch.device:
    if not torch.cuda.is_available():
        return torch.device("cpu")
    gpu_ids = config.get("gpu_ids", [-1]) if isinstance(config, Mapping) else config.gpu_ids
    return torch.device("cuda" if gpu_ids == [-1] else f"cuda:{gpu_ids[0]}")


def save_history_csv(history, path) -> None:
    """Persist epoch dictionaries as a rectangular CSV training history."""
    rows = list(history)
    keys = list(dict.fromkeys(
        key for row in rows for key in row if key != "epoch"))
    with Path(path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["epoch", *keys])
        writer.writeheader()
        writer.writerows(rows)
