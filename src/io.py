"""Atomic publication of run metadata."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import NamedTemporaryFile


def write_json_atomic(path, payload):
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    handle = NamedTemporaryFile(
        dir=destination.parent, prefix=f".{destination.name}.", suffix=".tmp",
        mode="w", encoding="utf-8", delete=False)
    temporary = Path(handle.name)
    try:
        with handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
