"""Generate, store, and validate frozen Transformer features for refiners."""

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

from src.evaluation.auxiliary_task_evaluation import (
    AuxiliaryAccumulator, read_auxiliary_statistics, write_auxiliary_statistics)
from src.models.extra_refiners import needs_origin_probs
from src.pipeline.experiment_config import ALL_RECIPES, GRAPH_RECIPES, active_upstream_config
from src.pipeline.checkpoints import training_state
from src.pipeline.data import create_loader, load_split_bundle
from src.models.upstream_transformer import (
    build_upstream_transformer, checkpoint_config, frozen_upstream_outputs)


_NAMED_FEATURE_PREFIXES = {
    "jet_probability": "jet_prob_",
    "embedding": "pooled_",
    "origin": "origin_attention_",
    "pair_weighted_embedding": "pair_weighted_embedding_",
    "pair_statistics": "pair_match_",
}


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_array(values: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(values).tobytes()).hexdigest()


@dataclass(frozen=True)
class FrozenFeatureCache:
    directory: Path
    features: np.ndarray
    labels: np.ndarray
    source_index: np.ndarray
    event_number: np.ndarray
    manifest: dict[str, Any]

    def recipe_columns(self, recipe: str) -> np.ndarray:
        prefixes = tuple(_NAMED_FEATURE_PREFIXES[group] for group in ALL_RECIPES[recipe])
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


@dataclass(frozen=True)
class GraphFeatureCache:
    directory: Path
    pair_probs: np.ndarray
    track_mask: np.ndarray
    track_embedding: np.ndarray
    labels: np.ndarray
    source_index: np.ndarray
    event_number: np.ndarray
    manifest: dict
    origin_probs: np.ndarray | None = None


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
    source_hash = manifest.get("source_index_sha256")
    if source_hash is not None and sha256_array(arrays["source_index"]) != source_hash:
        raise ValueError(f"cached source_index hash mismatch at {directory}")
    return arrays


def graph_cache_writer(directory: Path, *, length: int, tracks: int,
                       embedding_dim: int, dtype: str, origins: int = 0):
    fields = {
        "pair_probs": ((length, tracks, tracks), dtype),
        "track_mask": ((length, tracks), "bool"),
        "track_embedding": ((length, tracks, embedding_dim), dtype),
    }
    if origins:
        fields["origin_probs"] = ((length, tracks, origins), dtype)
    return FeatureCacheWriter(directory, length, fields)


def _load_graph_arrays(directory, manifest, *, with_origin=False):
    fields = ("pair_probs", "track_mask", "track_embedding")
    if with_origin:
        fields += ("origin_probs",)
    arrays = read_feature_cache_arrays(directory, manifest, fields)
    return GraphFeatureCache(directory=directory, manifest=manifest, **arrays)


class FeatureCaches:
    """Resolve a frozen Transformer and its split indices once for all cache uses."""

    def __init__(self, study, run):
        self.study = study
        self.run = run
        self.checkpoint = study.checkpoint(run)
        if not self.checkpoint.is_file():
            raise FileNotFoundError(f"missing upstream checkpoint: {self.checkpoint}")
        self.checkpoint_sha256 = sha256_file(self.checkpoint)
        self.config = active_upstream_config(study, run)
        self.bundle = load_split_bundle(self.config.split_dir, config=self.config)
        directory = self.checkpoint.parent
        if training_state(directory / "last.pt") == "resume":
            raise ValueError(f"Incomplete upstream run: {directory}")
        if study.upstream_from or (directory / "split_manifest.json").is_file():
            parent = json.loads((directory / "split_manifest.json").read_text(encoding="utf-8"))
            for key in ("source_size", "source_mtime_ns"):
                if parent["request"][key] != self.bundle.summary["request"][key]:
                    raise ValueError(f"Upstream input file changed: {key}")
            for key in ("index_sha256", "event_sha256"):
                for split in ("a_train", "a_val", "y_test"):
                    if parent[key][split] != self.bundle.summary[key][split]:
                        raise ValueError(f"Upstream mismatch: {key} for {split}")
            previous = json.loads((directory / "config.json").read_text(encoding="utf-8"))
            for key in ("seed", "train_file", "top_k", "track_fields", "jet_fields", "normalization", "truth_vertex"):
                if previous.get(key) != self.config._raw.get(key):
                    raise ValueError(f"Upstream input mismatch: {key}")

    def directory(self, split, *, graph=False):
        kind, root = ("pair_graph", "graph_root") if graph else ("frozen_features", "root")
        split_hash = self.bundle.summary["index_sha256"][split]
        identity = f"{kind}:{self.checkpoint_sha256}:{split_hash}"
        if graph and needs_origin_probs(self.study.refiners["recipes"]):
            identity += ":origin_probs"
        key = hashlib.sha256(identity.encode()).hexdigest()[:24]
        return Path(self.study.cache[root]) / self.run.output_name / split / key

    def dtype(self, *, graph=False):
        return self.study.cache.get("graph_dtype" if graph else "dtype", "float32")

    def _identity(self, split, *, graph=False):
        expected = {
            "study_name": self.study.study_name,
            "upstream_seed": self.run.seed,
            "upstream_output_name": self.run.output_name,
            "split": split,
            "checkpoint_sha256": self.checkpoint_sha256,
            "split_index_sha256": self.bundle.summary["index_sha256"][split],
            "top_k": int(self.config.top_k),
            "storage_dtype": self.dtype(graph=graph),
        }
        if not graph:
            expected.update({
                "track_fields": list(self.config.track_fields),
                "jet_fields": list(self.config.jet_fields),
                "normalization": self.config.normalization,
                "kinematic_resampling": self.config.kinematic_resampling,
                "truth_vertex": self.config.truth_vertex,
            })
        return expected

    def metadata(self, split, source_index, *, graph=False):
        metadata = {
            **self._identity(split, graph=graph),
            "checkpoint": str(self.checkpoint.resolve()),
            "source_index_sha256": sha256_array(source_index),
            "source_count": int(len(source_index)),
        }
        if not graph:
            metadata.update({
                "experiment_config": str(self.study.path),
                "experiment_config_sha256": self.study.source_sha256,
                "recipes": {name: list(groups) for name, groups in ALL_RECIPES.items()},
            })
        return metadata

    def _read_manifest(self, split, *, graph=False):
        directory = self.directory(split, graph=graph)
        if (directory / ".building").exists():
            raise RuntimeError(f"feature cache is still being built: {directory}")
        path = directory / "manifest.json"
        if not path.is_file():
            raise FileNotFoundError(
                f"missing feature cache: {directory}; run scripts/generate_cache.py")
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if "upstream_seed" not in manifest and "parallel_seed" in manifest:
            manifest["upstream_seed"] = manifest.pop("parallel_seed")
        if "upstream_output_name" not in manifest and "parallel_output_name" in manifest:
            old_name = manifest.pop("parallel_output_name")
            prefix = "upstream_"
            if (self.run.output_name.startswith(prefix)
                    and old_name == "parallel_" + self.run.output_name.removeprefix(prefix)):
                old_name = self.run.output_name
            manifest["upstream_output_name"] = old_name
        if not isinstance(manifest.get("source_index_sha256"), str):
            raise ValueError(f"missing cached source_index hash at {directory}")
        mismatches = {
            key: (manifest.get(key), value)
            for key, value in self._identity(split, graph=graph).items()
            if manifest.get(key) != value
        }
        if mismatches:
            raise ValueError(f"feature cache identity mismatch at {directory}: {mismatches}")
        return directory, manifest

    def frozen(self, split):
        directory, manifest = self._read_manifest(split)
        arrays = read_feature_cache_arrays(directory, manifest, ("features",))
        return FrozenFeatureCache(directory=directory, manifest=manifest, **arrays)

    def graph(self, split):
        directory, manifest = self._read_manifest(split, graph=True)
        return _load_graph_arrays(
            directory, manifest, with_origin=needs_origin_probs(self.study.refiners["recipes"]))


_FEATURE_EPS = 1e-12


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


def _threaded(writer, threaded):
    return ThreadedWriter(writer) if threaded else writer


@torch.no_grad()
def generate_frozen_and_graph_cache(
        caches, split, device, *, force=False, threaded=True, progress=True, include_graph=None):
    """Build required caches and collect Y auxiliary metrics in the same forward pass."""
    study, run, config = caches.study, caches.run, caches.config
    if include_graph is None:
        include_graph = (study.data["sizes"]["b_train"] > 0
                         and bool(GRAPH_RECIPES.intersection(study.refiners["recipes"])))
    with_origin = needs_origin_probs(study.refiners["recipes"])
    frozen_directory = caches.directory(split)
    need_frozen = force or not (frozen_directory / "manifest.json").is_file()
    frozen = None if need_frozen else caches.frozen(split)
    graph_directory = caches.directory(split, graph=True) if include_graph else None
    need_graph = include_graph and (force or not (graph_directory / "manifest.json").is_file())
    graph = caches.graph(split) if include_graph and not need_graph else None
    need_auxiliary = split == "y_test" and (need_frozen or read_auxiliary_statistics(frozen) is None)
    if not (need_frozen or need_graph or need_auxiliary):
        return frozen, graph

    fields = ("X", "jet_X", "mask", "y", "source_index", "event_number")
    if need_auxiliary:
        fields += ("origin", "truth_pair")
    loader, raw = create_loader(
        config, split, shuffle=False, progress=progress, bundle=caches.bundle,
        batch_size=study.cache.get("batch_size", config.batch_size), fields=fields)
    if need_auxiliary and frozen is not None and not np.array_equal(raw["source_index"], frozen.source_index):
        raise ValueError("auxiliary Y source_index does not match frozen feature cache")

    model = build_upstream_transformer(checkpoint_config(caches.checkpoint, config)).to(device)
    model.load_state_dict(torch.load(caches.checkpoint, map_location=device, weights_only=True))
    model.eval()
    auxiliary = AuxiliaryAccumulator(config.n_origin_classes, config.n_jet_classes) if need_auxiliary else None

    total = len(raw["y"])
    frozen_writer = graph_writer = None
    feature_names = feature_groups = None
    try:
        for batch in loader:
            output = frozen_upstream_outputs(
                model, batch["X"].to(device), batch["jet_X"].to(device), batch["mask"].to(device))
            if auxiliary is not None:
                auxiliary.update(output, batch)
            if not (need_frozen or need_graph):
                continue
            identity = {name: batch[field].numpy() for name, field in (
                ("labels", "y"), ("source_index", "source_index"), ("event_number", "event_number"))}
            if need_frozen:
                table = build_feature_table(output)
                names = list(table.names)
                groups = {name: list(bounds) for name, bounds in table.groups.items()}
                if frozen_writer is None:
                    fields = {"features": ((total, table.values.shape[-1]), caches.dtype())}
                    frozen_writer = _threaded(FeatureCacheWriter(frozen_directory, total, fields), threaded)
                    feature_names, feature_groups = names, groups
                elif (names, groups) != (feature_names, feature_groups):
                    raise ValueError("feature schema changed between batches")
                frozen_writer.write(features=table.values.detach().cpu().numpy(), **identity)
                if progress:
                    print(f"  {run.output_name}/{split}: {frozen_writer.cursor:,}/{total:,}")
            if need_graph:
                if graph_writer is None:
                    graph_writer = _threaded(graph_cache_writer(
                        graph_directory, length=total, tracks=batch["mask"].shape[1],
                        embedding_dim=output["track_embedding"].shape[-1],
                        origins=output["origin_probs"].shape[-1] if with_origin else 0,
                        dtype=caches.dtype(graph=True)), threaded)
                if with_origin:
                    identity["origin_probs"] = output["origin_probs"].cpu().numpy()
                graph_writer.write(
                    pair_probs=output["pair_probs"].cpu().numpy(),
                    track_mask=output["track_mask"].cpu().numpy(),
                    track_embedding=output["track_embedding"].cpu().numpy(), **identity)
                if progress:
                    print(f"  graph {run.output_name}/{split}: {graph_writer.cursor:,}/{total:,}")
        if need_frozen:
            if frozen_writer is None:
                raise ValueError(f"cannot cache empty split {split}")
            metadata = caches.metadata(split, raw["source_index"])
            frozen_writer.finalize({**metadata, "feature_names": feature_names, "groups": feature_groups})
            frozen = caches.frozen(split)
        if need_graph:
            if graph_writer is None:
                raise ValueError(f"cannot cache empty split {split}")
            graph_writer.finalize(caches.metadata(split, raw["source_index"], graph=True))
            graph = caches.graph(split)
        if auxiliary is not None:
            write_auxiliary_statistics(
                frozen, auxiliary.metrics(config.origin_class_names, config.jet_class_names))
    except BaseException:
        for writer in (frozen_writer, graph_writer):
            if writer is not None:
                writer.abort()
        raise
    finally:
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return frozen, graph
