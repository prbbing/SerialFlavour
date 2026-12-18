"""Decide what can be reused without mixing experiments, inputs or checkpoints."""
import json
from pathlib import Path

from src.models.downstream_refiners import refiner_type
from src.pipeline.checkpoints import training_state
from src.pipeline.feature_cache import sha256_file


def read(path):
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def upstream_hash(study, run, *, evaluation_only=False, reuse=False):
    checkpoint = study.checkpoint(run)
    directory = checkpoint.parent
    status = training_state(directory / "last.pt")
    if status == "resume":
        return None
    if status == "missing":
        if not checkpoint.is_file():
            return None
        if not (study.upstream_from or evaluation_only or reuse):
            raise ValueError(f"Preserving unmarked weights at {directory}. Select downstream-only to reuse.")
    for path in (checkpoint, directory / "config.json", directory / "split_manifest.json"):
        if not path.is_file():
            raise FileNotFoundError(path)
    config = read(directory / "config.json")
    if config.get("seed") != run.seed or config.get("train_file") != study.data["train_file"]:
        raise ValueError(f"Seed or JetSet mismatch at {directory}")
    split = read(directory / "split_manifest.json")
    source = Path(study.data["train_file"]).stat()
    request = split["request"]
    if (source.st_size, source.st_mtime_ns) != (request["source_size"], request["source_mtime_ns"]):
        raise ValueError(f"JetSet changed since training at {directory}")
    current = read(Path(study.data["split_dir"]) / "split_manifest.json")
    if current:
        for key in ("index_sha256", "event_sha256"):
            for name in ("a_train", "a_val", "y_test"):
                if current[key][name] != split[key][name]:
                    raise ValueError(f"{key} mismatch for {name} at {directory}")
    return sha256_file(checkpoint)


def trained(study, run, recipe, seed, digest):
    directory = study.downstream_directory(run, recipe, seed)
    model = refiner_type(recipe)
    if training_state(directory / model.last_checkpoint) != "complete":
        return False
    for name in (model.best_checkpoint, "model.json", "normalization.npz"):
        if not (directory / name).is_file():
            raise FileNotFoundError(directory / name)
    manifest = read(directory / "run_manifest.json")
    if (not digest or manifest.get("experiment_config_sha256") != study.source_sha256
            or manifest.get("train_cache", {}).get("checkpoint_sha256") != digest
            or manifest.get("recipe") != recipe or manifest.get("upstream_seed") != run.seed
            or manifest.get("downstream_seed") != seed):
        raise ValueError(f"Refiner does not belong to this run: {directory}")
    return True


def evaluated(study, run, digest, recipe=None, seed=None):
    if not digest:
        return False
    if recipe is None:
        directory = study.upstream_evaluation_directory(run)
        result = directory / "rejection_scan.json"
    else:
        directory = study.evaluation_directory(run, recipe, seed)
        result = directory / "rejection_comparison.json"
    try:
        manifest = read(directory / "evaluation_manifest.json")
        if (manifest.get("experiment_config_sha256") != study.source_sha256
                or manifest.get("upstream_seed") != run.seed
                or manifest.get("downstream_seed") != seed or manifest.get("recipe") != recipe
                or manifest.get("feature_cache", {}).get("checkpoint_sha256") != digest
                or not read(result).get("curves")):
            return False
        if recipe:
            model = study.downstream_directory(run, recipe, seed) / refiner_type(recipe).best_checkpoint
            return manifest.get("downstream_checkpoint_sha256") == sha256_file(model)
        return True
    except (FileNotFoundError, json.JSONDecodeError):
        return False


def current_summary(path, sources):
    if not path.is_file():
        return False
    try:
        return bool(read(path).get("curves")) and all(
            src.is_file() and src.stat().st_mtime_ns <= path.stat().st_mtime_ns for src in sources)
    except json.JSONDecodeError:
        return False
