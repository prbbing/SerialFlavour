"""Checkpoint- and split-bound fixed feature tables for downstream refiners."""

from __future__ import annotations

import hashlib
import json
import os
import queue
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.parallel_refine.config import (
    FEATURE_RECIPES, GRAPH_RECIPE, SeedRun, StudyConfig,
    active_parallel_config)
from src.parallel_refine.data import create_loader
from src.parallel_refine.upstream import (
    build_parallel, checkpoint_config, frozen_parallel_outputs)
from src.parallel_refine.splits import load_split_bundle


FEATURE_SCHEMA_VERSION = "parallel_refine_structured_pool_v4"
_FEATURE_EPS = 1e-12
_NAMED_FEATURE_PREFIXES = {
    "embedding": "pooled_",
    "origin": "origin_attention_",
    "pair_weighted_embedding": "pair_weighted_embedding_",
    "pair_statistics": "pair_match_",
}


@dataclass(frozen=True)
class FeatureTable:
    values: torch.Tensor
    names: tuple[str, ...]
    groups: dict[str, tuple[int, int]]


def _append_group(pieces, names, groups, group, values, group_names):
    start = sum(piece.shape[-1] for piece in pieces)
    pieces.append(values)
    names.extend(group_names)
    groups[group] = (start, start + values.shape[-1])


def _pair_track_features(probabilities, embedding, mask):
    _, tracks, _ = probabilities.shape
    eye = torch.eye(tracks, dtype=torch.bool, device=probabilities.device)
    pair_mask = mask.unsqueeze(2) & mask.unsqueeze(1) & ~eye.unsqueeze(0)
    weights = torch.where(pair_mask, probabilities, torch.zeros_like(probabilities))
    probability_sum = weights.sum(dim=-1, keepdim=True)
    neighbour_count = pair_mask.sum(dim=-1, keepdim=True).clamp(min=1)
    probability_mean = probability_sum / neighbour_count.to(probabilities.dtype)
    probability_max = probabilities.masked_fill(~pair_mask, float("-inf")).max(
        dim=-1, keepdim=True).values
    probability_max = torch.where(
        torch.isfinite(probability_max), probability_max,
        torch.zeros_like(probability_max))
    weighted_sum = torch.matmul(weights, embedding)
    weighted_embedding = torch.where(
        probability_sum > 0,
        weighted_sum / probability_sum.clamp(min=_FEATURE_EPS),
        torch.zeros_like(weighted_sum))
    return torch.cat([
        weighted_embedding, probability_mean, probability_max, probability_sum,
    ], dim=-1)


def build_feature_table(output: dict[str, torch.Tensor]) -> FeatureTable:
    """Pool frozen Transformer features and retain its flavour probabilities."""
    mask = output["track_mask"].bool()
    jet_probability = output["flavour_probs"]
    embedding = output["track_embedding"]
    attention = output["pool_attention"]
    embedding_features = output["pooled_embedding"]
    dimension = embedding.shape[-1]
    origin = output["origin_probs"]
    origin_features = (origin * attention).sum(dim=1)
    pair_features = (_pair_track_features(output["pair_probs"], embedding, mask)
                     * attention).sum(dim=1)
    pieces, names, groups = [], [], {}
    _append_group(pieces, names, groups, "jet_probability", jet_probability,
                  tuple(f"jet_prob_{name}" for name in ("b", "c", "light")))
    _append_group(pieces, names, groups, "embedding", embedding_features,
                  tuple(f"pooled_{index}" for index in range(dimension)))
    aux_names = (
        tuple(f"origin_attention_{index}" for index in range(origin.shape[-1]))
        + tuple(f"pair_weighted_embedding_{index}" for index in range(dimension))
        + ("pair_match_mean", "pair_match_max", "pair_match_sum"))
    _append_group(pieces, names, groups, "aux", torch.cat(
        [origin_features, pair_features], dim=-1), aux_names)
    values = torch.cat(pieces, dim=-1)
    if not torch.isfinite(values).all():
        raise FloatingPointError("non-finite structured pooled feature encountered")
    return FeatureTable(values, tuple(names), groups)


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_array(values: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(values).tobytes()).hexdigest()


def cache_directory(
        study: StudyConfig, run: SeedRun, split: str, checkpoint: str | Path,
        split_index_sha256: str) -> Path:
    identity = (
        f"{FEATURE_SCHEMA_VERSION}_{sha256_file(checkpoint)[:12]}_"
        f"{split_index_sha256[:12]}")
    return Path(study.cache["root"]) / run.output_name / split / identity


@dataclass(frozen=True)
class FrozenFeatureCache:
    directory: Path
    features: np.ndarray
    labels: np.ndarray
    source_index: np.ndarray
    event_number: np.ndarray
    manifest: dict[str, Any]

    def recipe_columns(self, recipe: str) -> np.ndarray:
        prefixes = tuple(_NAMED_FEATURE_PREFIXES[group] for group in FEATURE_RECIPES[recipe])
        # Preserve the column order used by existing frozen tables and checkpoints.
        names = self.manifest["feature_names"]
        columns = [
            index for prefix in prefixes for index, name in enumerate(names)
            if name.startswith(prefix)
        ]
        if not columns:
            raise ValueError(f"frozen cache has no fields for {prefixes}")
        return np.asarray(columns, dtype=np.int64)

    def recipe_names(self, recipe: str) -> list[str]:
        return [self.manifest["feature_names"][index]
                for index in self.recipe_columns(recipe)]


_CACHE_IDENTITY_FIELDS = ("labels", "source_index", "event_number")


class FeatureCacheWriter:
    """Write independently mapped feature arrays and publish the manifest last."""

    def __init__(self, directory: Path, length: int, fields: dict):
        self.directory = directory
        self.length = length
        self.cursor = 0
        self.marker = directory / ".building"
        self.manifest_path = directory / "manifest.json"
        self.manifest_tmp = directory / f".manifest.{os.getpid()}.json"
        specifications = {
            **fields, **{name: ((length,), "int64") for name in _CACHE_IDENTITY_FIELDS},
        }
        self.temporary = {
            name: directory / f".{name}.{os.getpid()}.npy" for name in specifications
        }
        self.arrays = {}
        self.hashers = {name: hashlib.sha256() for name in specifications}

        directory.mkdir(parents=True, exist_ok=True)
        descriptor = os.open(self.marker, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        self._active = True
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                handle.write(str(os.getpid()))
            for name, (shape, dtype) in specifications.items():
                self.arrays[name] = np.lib.format.open_memmap(
                    self.temporary[name], mode="w+", dtype=dtype, shape=shape)
        except BaseException:
            self.abort()
            raise

    def write(self, **arrays):
        stop = self.cursor + len(arrays["labels"])
        if stop > self.length:
            raise ValueError("feature cache writer received too many rows")
        for name, target in self.arrays.items():
            values = np.asarray(arrays[name], dtype=target.dtype)
            if values.shape != target[self.cursor:stop].shape:
                raise ValueError(f"feature cache shape mismatch for {name}")
            target[self.cursor:stop] = values
            self.hashers[name].update(np.ascontiguousarray(values).tobytes())
        self.cursor = stop

    def finalize(self, metadata):
        if self.cursor != self.length:
            raise ValueError(
                f"feature cache writer expected {self.length} rows, got {self.cursor}")
        specs = {}
        for name in self.temporary:
            array = self.arrays.pop(name)
            array.flush()
            specs[name] = {
                "file": f"{name}.npy", "shape": list(array.shape),
                "dtype": str(array.dtype), "sha256": self.hashers[name].hexdigest(),
            }
            # Release the memmap before moving its file on Windows.
            del array
        self.manifest_tmp.write_text(
            json.dumps({**metadata, "arrays": specs}, indent=2, sort_keys=True) + "\n",
            encoding="utf-8")
        # An interrupted replacement must leave no manifest for mixed generations.
        self.manifest_path.unlink(missing_ok=True)
        for name, spec in specs.items():
            os.replace(self.temporary[name], self.directory / spec["file"])
        os.replace(self.manifest_tmp, self.manifest_path)
        self.marker.unlink()
        self._active = False

    def abort(self):
        if not self._active:
            return
        self.arrays.clear()
        for path in self.temporary.values():
            path.unlink(missing_ok=True)
        self.manifest_tmp.unlink(missing_ok=True)
        self.marker.unlink(missing_ok=True)
        self._active = False


class ThreadedWriter:
    """Run a cache writer's ``write`` calls on a background thread.

    The forward pass only has to enqueue CPU arrays; the wrapped writer performs
    the memmap assignment and hashing while the next batch is computed.  A
    bounded queue keeps at most ``maxsize`` batches in flight.  Bookkeeping
    attributes such as ``cursor`` are proxied to the wrapped writer so existing
    progress reporting keeps working.

    Failure handling is queue-safe: enqueuing polls the worker with a timeout so
    a dead or failed worker can never block the producer forever; after a write
    error the worker keeps draining (discarding) queued items, and ``finalize``
    /``abort`` stop the worker before touching the underlying writer so its
    ``.building`` marker and temporary files are always cleaned up.
    """

    _POLL_SECONDS = 0.1

    def __init__(self, writer, maxsize: int = 4):
        self.writer = writer
        self._queue: queue.Queue = queue.Queue(maxsize=maxsize)
        self._error: BaseException | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._drain, daemon=True)
        self._thread.start()

    def __getattr__(self, name):
        return getattr(self.__dict__["writer"], name)

    def _drain(self):
        while not self._stop.is_set():
            try:
                item = self._queue.get(timeout=self._POLL_SECONDS)
            except queue.Empty:
                continue
            if item is None:
                break
            if self._error is not None:
                # Discard queued batches after a failed write so a full queue
                # can never block the producer waiting to enqueue more.
                continue
            args, kwargs = item
            try:
                self.writer.write(*args, **kwargs)
            except BaseException as error:
                self._error = error

    def _enqueue(self, item):
        while True:
            if self._error is not None:
                raise self._error
            if not self._thread.is_alive():
                raise RuntimeError("cache writer thread stopped unexpectedly")
            try:
                self._queue.put(item, timeout=self._POLL_SECONDS)
                return
            except queue.Full:
                continue

    def write(self, *args, **kwargs):
        self._enqueue((args, kwargs))

    def _shutdown(self):
        self._stop.set()
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            pass
        self._thread.join()

    def finalize(self, metadata):
        try:
            if self._error is not None:
                raise self._error
            self._enqueue(None)
        except BaseException:
            self._shutdown()
            self.writer.abort()
            raise
        self._thread.join()
        if self._error is not None:
            self.writer.abort()
            raise self._error
        return self.writer.finalize(metadata)

    def abort(self):
        self._shutdown()
        self.writer.abort()


def read_feature_cache_arrays(directory, manifest, fields):
    """Validate and load required fields, tolerating archived extra fields."""
    required = (*fields, *_CACHE_IDENTITY_FIELDS)
    specs = manifest["arrays"]
    if not set(required).issubset(specs):
        raise ValueError("feature cache field set mismatch")
    arrays = {}
    for name in required:
        spec = specs[name]
        values = np.load(directory / spec["file"], mmap_mode="r", allow_pickle=False)
        if list(values.shape) != spec["shape"] or str(values.dtype) != spec["dtype"]:
            raise ValueError(f"cached {name} shape or dtype does not match manifest")
        arrays[name] = values
    return arrays


def load_frozen_cache(
        study: StudyConfig, run: SeedRun, split: str) -> FrozenFeatureCache:
    checkpoint = study.checkpoint(run)
    if not checkpoint.is_file():
        raise FileNotFoundError(f"missing Parallel checkpoint: {checkpoint}")
    active_config = active_parallel_config(study, run)
    bundle = load_split_bundle(study.data["split_dir"], config=active_config)
    split_hash = bundle.summary["index_sha256"][split]
    directory = cache_directory(study, run, split, checkpoint, split_hash)
    if (directory / ".building").exists():
        raise RuntimeError(f"feature cache is still being built: {directory}")
    manifest_path = directory / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"missing frozen feature cache: {directory}; run scripts/generate_cache.py")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected = {
        "version": FEATURE_SCHEMA_VERSION,
        "study_name": study.study_name,
        "parallel_seed": run.seed,
        "parallel_output_name": run.output_name,
        "split": split,
        "checkpoint_sha256": sha256_file(checkpoint),
        "split_index_sha256": split_hash,
        "top_k": int(active_config.top_k),
        "track_fields": list(active_config.track_fields),
        "jet_fields": list(active_config.jet_fields),
        "normalization": active_config.normalization,
        "kinematic_resampling": active_config.kinematic_resampling,
        "truth_vertex": active_config.truth_vertex,
        "storage_dtype": study.cache.get("dtype", "float32"),
    }
    mismatches = {
        key: (manifest.get(key), value)
        for key, value in expected.items() if manifest.get(key) != value
    }
    if mismatches:
        raise ValueError(f"frozen feature cache identity mismatch: {mismatches}")
    arrays = read_feature_cache_arrays(directory, manifest, ("features",))
    result = FrozenFeatureCache(directory=directory, manifest=manifest, **arrays)
    if sha256_array(np.asarray(result.source_index)) != manifest["source_index_sha256"]:
        raise ValueError("cached source_index hash mismatch")
    return result


def _cache_metadata(study, run, split, checkpoint, split_hash, active_config, raw,
                    *, version, dtype):
    return {
        "version": version,
        "study_name": study.study_name,
        "parallel_seed": run.seed,
        "parallel_output_name": run.output_name,
        "split": split,
        "checkpoint": str(checkpoint.resolve()),
        "checkpoint_sha256": sha256_file(checkpoint),
        "split_index_sha256": split_hash,
        "source_index_sha256": sha256_array(np.asarray(raw["source_index"])),
        "source_count": int(len(raw["source_index"])),
        "top_k": int(active_config.top_k),
        "storage_dtype": dtype,
    }


def _frozen_metadata(study, run, split, checkpoint, split_hash, active_config, raw,
                     feature_names, feature_groups):
    return {
        **_cache_metadata(study, run, split, checkpoint, split_hash, active_config, raw,
                          version=FEATURE_SCHEMA_VERSION, dtype=study.cache.get("dtype", "float32")),
        "experiment_config": str(study.path),
        "experiment_config_sha256": study.source_sha256,
        "experiment_markers": study.experiment_markers,
        "track_fields": list(active_config.track_fields),
        "jet_fields": list(active_config.jet_fields),
        "normalization": active_config.normalization,
        "kinematic_resampling": active_config.kinematic_resampling,
        "truth_vertex": active_config.truth_vertex,
        "feature_names": feature_names,
        "groups": feature_groups,
        "recipes": {name: list(groups) for name, groups in FEATURE_RECIPES.items()},
    }


def _threaded(writer, threaded):
    return ThreadedWriter(writer) if threaded else writer


@torch.no_grad()
def generate_frozen_and_graph_cache(
        study: StudyConfig, run: SeedRun, split: str, device: torch.device,
        *, force: bool = False, threaded: bool = True, progress: bool = True,
        include_graph: bool | None = None):
    """Build the structured-pool and (when configured) pair-graph caches.

    Both frozen caches are derived from the same ``frozen_parallel_outputs``
    result, so a single loader and forward pass serves both, avoiding a
    duplicate model load, DataLoader traversal and forward pass.  CPU-side
    writes and hashing run on a :class:`ThreadedWriter` background thread so
    they overlap with the next batch's forward pass.

    ``include_graph=None`` builds the graph table only when a graph recipe is
    configured; pass an explicit boolean to force or forbid it.  Returns
    ``(frozen_cache, graph_cache)``, with ``None`` for the graph cache when excluded.  Splits whose manifest already exists are not rebuilt unless
    ``force`` is set.
    """
    from src.parallel_refine.graph_cache import (
        GRAPH_CACHE_VERSION, graph_cache_directory, graph_cache_writer,
        load_graph_cache)

    checkpoint = study.checkpoint(run)
    if not checkpoint.is_file():
        raise FileNotFoundError(f"missing Parallel checkpoint: {checkpoint}")
    active_config = active_parallel_config(study, run)
    bundle = load_split_bundle(active_config.split_dir, config=active_config)
    split_hash = bundle.summary["index_sha256"][split]

    if include_graph is None:
        include_graph = (
            study.data["sizes"]["b_train"] > 0
            and GRAPH_RECIPE in study.refiners["recipes"])
    frozen_directory = cache_directory(
        study, run, split, checkpoint, split_hash)
    need_frozen = force or not (frozen_directory / "manifest.json").is_file()
    graph_directory = None
    need_graph = False
    if include_graph:
        graph_directory = graph_cache_directory(
            study, run, split, checkpoint, split_hash)
        need_graph = force or not (graph_directory / "manifest.json").is_file()

    if not need_frozen and not need_graph:
        return (load_frozen_cache(study, run, split),
                load_graph_cache(study, run, split) if include_graph else None)

    loader, raw = create_loader(
        active_config, split, shuffle=False, progress=progress,
        batch_size=study.cache.get("batch_size", active_config.batch_size),
        fields=("X", "jet_X", "mask", "y", "source_index", "event_number"))
    model = build_parallel(checkpoint_config(checkpoint, active_config)).to(device)
    model.load_state_dict(torch.load(
        checkpoint, map_location=device, weights_only=True))
    model.eval()

    total = len(raw["y"])
    frozen_writer = None
    graph_writer = None
    feature_names = None
    feature_groups = None
    try:
        for raw_batch in loader:
            output = frozen_parallel_outputs(
                model, raw_batch["X"].to(device), raw_batch["jet_X"].to(device),
                raw_batch["mask"].to(device))
            table = build_feature_table(output) if need_frozen else None
            if need_frozen and frozen_writer is None:
                fields = {"features": ((total, table.values.shape[-1]),
                                       study.cache.get("dtype", "float32"))}
                frozen_writer = _threaded(FeatureCacheWriter(frozen_directory, total, fields), threaded)
                feature_names = list(table.names)
                feature_groups = {
                    name: list(bounds) for name, bounds in table.groups.items()}
            elif need_frozen and (
                    tuple(feature_names) != table.names
                    or feature_groups != {
                        name: list(bounds)
                        for name, bounds in table.groups.items()}):
                raise ValueError("feature schema changed between batches")
            if need_graph and graph_writer is None:
                graph_writer = _threaded(graph_cache_writer(
                    graph_directory, length=total,
                    tracks=raw_batch["mask"].shape[1],
                    embedding_dim=output["track_embedding"].shape[-1],
                    dtype=study.cache.get("graph_dtype", "float32")), threaded)
            identity = {
                "labels": raw_batch["y"].numpy(),
                "source_index": raw_batch["source_index"].numpy(),
                "event_number": raw_batch["event_number"].numpy(),
            }
            if need_frozen:
                frozen_writer.write(features=table.values.detach().cpu().numpy(), **identity)
                if progress:
                    print(f"  {run.output_name}/{split}: "
                          f"{frozen_writer.cursor:,}/{total:,}")
            if need_graph:
                graph_writer.write(
                    pair_probs=output["pair_probs"].cpu().numpy(),
                    track_mask=output["track_mask"].cpu().numpy(),
                    track_embedding=output["track_embedding"].cpu().numpy(),
                    **identity)
                if progress:
                    print(f"  graph {run.output_name}/{split}: "
                          f"{graph_writer.cursor:,}/{total:,}")
        if need_frozen and frozen_writer is None:
            raise ValueError(f"cannot cache empty split {split}")
        if need_graph and graph_writer is None:
            raise ValueError(f"cannot cache empty split {split}")
        if need_frozen:
            frozen_writer.finalize(_frozen_metadata(
                study, run, split, checkpoint, split_hash, active_config, raw,
                feature_names, feature_groups))
        if need_graph:
            graph_writer.finalize(_cache_metadata(
                study, run, split, checkpoint, split_hash, active_config, raw,
                version=GRAPH_CACHE_VERSION, dtype=study.cache.get("graph_dtype", "float32")))
    except BaseException:
        if frozen_writer is not None:
            frozen_writer.abort()
        if graph_writer is not None:
            graph_writer.abort()
        raise
    finally:
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return (load_frozen_cache(study, run, split),
            load_graph_cache(study, run, split) if include_graph else None)
