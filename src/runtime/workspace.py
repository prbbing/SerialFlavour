"""Reserve experiment outputs and clean only caches owned by the runner."""
from contextlib import contextmanager
from filelock import FileLock
from pathlib import Path
import shutil

from src.pipeline.experiment_config import write_experiment_manifest


@contextmanager
def reserve(study, cleanup):
    root = study.output_directory.resolve()
    root.mkdir(parents=True, exist_ok=True)
    with FileLock(str(root / ".runner.lock"), timeout=0):
        # Check output identity before modifying caches or per-job logs.
        write_experiment_manifest(study)
        # Never adopt an existing cache or delete user-selected paths.
        cache = root / "cache"
        owned = []
        for configured, name in (
            (study.data["processed_cache_dir"], "processed"),
            (study.cache["root"], "frozen_features"),
            (study.cache["graph_root"], "pair_graph"),
        ):
            path = cache / name
            if Path(configured).resolve() != path or path.resolve() != path:
                continue
            marker = path / ".runtime-owned"
            if not path.exists():
                path.mkdir(parents=True)
                marker.touch()
                owned.append(path)
        try:
            yield tuple(owned) if cleanup else ()
        finally:
            if cleanup:
                for path in owned:
                    if path.resolve() == path and (path / ".runtime-owned").is_file():
                        shutil.rmtree(path)


def release(owned, kind, splits, run, gpu):
    """Release a private cache only after its last scheduled reader has stopped."""
    for root in owned:
        if root.name != kind or root.resolve() != root or not (root / ".runtime-owned").is_file():
            continue
        for split in splits:
            if kind == "processed":
                for path in root.glob(f"{split}_*"):
                    if path.is_file() and path.resolve() == path:
                        path.unlink()
            else:
                path = root / run.output_name / split
                if path.is_dir() and path.resolve() == path and root in path.parents:
                    shutil.rmtree(path)
