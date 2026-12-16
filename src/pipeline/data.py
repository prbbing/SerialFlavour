"""JetSet splits, Transformer inputs, and file I/O for post-refine."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Any
import uuid

from filelock import FileLock
import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

SPLIT_NAMES = ("a_train", "a_val", "b_train", "b_val", "y_test")

JET_AUX_FIELDS = (
    "HadronConeExclTruthLabelID", "eventNumber", "pt_btagJes", "eta_btagJes",
)
TRACK_AUX_FIELDS = (
    "valid", "lifetimeSignedD0", "lifetimeSignedD0Significance",
    "z0SinTheta", "ftagTruthOriginLabel",
)


def _unique(items: Iterable[str]) -> list[str]:
    return list(dict.fromkeys(items))


def _field_names(obj: h5py.Group | h5py.Dataset) -> set[str]:
    return set(obj.keys()) if isinstance(obj, h5py.Group) else set(obj.dtype.names or ())


def _require_fields(obj: h5py.Group | h5py.Dataset,
                    names: Sequence[str], object_name: str) -> None:
    missing = set(names) - _field_names(obj)
    if missing:
        raise KeyError(f"{object_name} is missing field(s): {sorted(missing)}")


def _row_count(obj: h5py.Group | h5py.Dataset, field: str) -> int:
    return len(obj[field]) if isinstance(obj, h5py.Group) else len(obj)


def _read_fields(obj: h5py.Group | h5py.Dataset,
                 names: Sequence[str], start: int, stop: int) -> dict[str, np.ndarray]:
    """Read several fields over one contiguous interval for group or compound HDF5."""
    names = _unique(names)
    if isinstance(obj, h5py.Group):
        return {name: obj[name][start:stop] for name in names}
    block = obj.fields(names)[start:stop]
    return {name: block[name] for name in names}


def _normalise_indices(indices, n_rows: int) -> np.ndarray:
    indices = np.asarray(indices)
    if indices.ndim != 1 or not np.issubdtype(indices.dtype, np.integer):
        raise TypeError("indices must be a one-dimensional integer array")
    if indices.size and (indices[0] < 0 or indices[-1] >= n_rows):
        raise IndexError(f"indices must lie in [0, {n_rows})")
    if indices.size > 1 and np.any(indices[1:] <= indices[:-1]):
        raise ValueError("indices must be strictly increasing")
    return indices


def _block_slices(indices: np.ndarray, n_rows: int, chunk_rows: int,
                  block_rows: int | None):
    """Yield selected-index positions and chunk-aligned source intervals."""
    if not indices.size:
        return
    if block_rows is None:
        block_rows = chunk_rows * 16
    if block_rows <= 0:
        raise ValueError("block_rows must be positive")
    block_rows = max(chunk_rows, (block_rows // chunk_rows) * chunk_rows)
    position = 0
    while position < len(indices):
        logical_stop = (int(indices[position]) // block_rows + 1) * block_rows
        end_position = int(np.searchsorted(indices, logical_stop, side="left"))
        first, last = int(indices[position]), int(indices[end_position - 1])
        start = first // chunk_rows * chunk_rows
        stop = min(((last + chunk_rows) // chunk_rows) * chunk_rows, n_rows)
        yield position, end_position, start, stop
        position = end_position


def _save_cache_atomic(path: str, arrays: dict[str, np.ndarray]) -> None:
    """Atomically publish a NumPy archive after a complete write."""
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(
        prefix=".cache_", suffix=".npz", dir=directory, delete=False)
    temporary = handle.name
    handle.close()
    try:
        np.savez(temporary, **arrays)
        os.replace(temporary, path)
    except BaseException:
        if os.path.exists(temporary):
            os.remove(temporary)
        raise


def write_json_atomic(path, payload):
    """Publish a complete JSON file via a temporary file in the same directory."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(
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


@dataclass(frozen=True)
class ExperimentSplits:
    arrays: dict[str, np.ndarray]
    summary: dict[str, Any]

    def __getattr__(self, name: str) -> np.ndarray:
        if name in self.arrays:
            return self.arrays[name]
        raise AttributeError(name)


def _hash(values: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(values).tobytes()).hexdigest()


def _split_request(config) -> dict[str, Any]:
    stat = os.stat(config.train_file)
    request = {
        "train_file": os.path.abspath(config.train_file),
        "source_size": int(stat.st_size),
        "source_mtime_ns": int(stat.st_mtime_ns),
        "data_seed": int(config.data_seed),
        "flavour_to_label": {
            str(key): int(value) for key, value in config.flavour_to_label.items()
        },
        "sizes": {name: int(getattr(config, name)) for name in SPLIT_NAMES},
        "flavour_sampling": getattr(
            config, "flavour_sampling", {"mode": "balanced"}),
        "kinematic_resampling": config.kinematic_resampling,
    }
    # Keep historical split manifests valid: the key is only part of the
    # request identity for the opt-in shared-validation protocol.
    if getattr(config, "shared_validation", False):
        request["shared_validation"] = True
    if getattr(config, "reuse_seed", None) is not None:
        request["reuse_seed"] = config.reuse_seed
        for key in ("reuse_step", "reuse_parent_b"):
            if getattr(config, key, None) is not None:
                request[key] = getattr(config, key)
    return request


def _reserve_natural(order, counts, requested, name):
    cumulative = np.cumsum(counts[order], dtype=np.int64)
    stop = int(np.searchsorted(cumulative, requested, side="left")) + 1
    if stop > len(order):
        available = int(cumulative[-1]) if len(cumulative) else 0
        raise ValueError(
            f"not enough jets for {name}: {requested} requested, "
            f"{available} available")
    return order[:stop], order[stop:]


def _balanced_targets(total: int, n_classes: int) -> np.ndarray:
    targets = np.full(n_classes, total // n_classes, dtype=np.int64)
    targets[:total % n_classes] += 1
    return targets


def _flavour_targets(config, total: int) -> np.ndarray:
    """Return exact per-class counts for the configured training mixture."""
    specification = getattr(config, "flavour_sampling", {"mode": "balanced"})
    if specification["mode"] == "balanced":
        return _balanced_targets(total, config.n_jet_classes)
    ratios = np.asarray([
        specification["class_ratios"][name]
        for name in config.jet_class_names
    ], dtype=np.float64)
    expected = ratios / ratios.sum() * total
    targets = np.floor(expected).astype(np.int64)
    remainder = int(total - targets.sum())
    if remainder:
        # A stable largest-remainder allocation preserves the requested total.
        order = np.argsort(-(expected - targets), kind="stable")
        targets[order[:remainder]] += 1
    return targets


def _reserve_targets(order, event_class_counts, targets, name):
    cumulative = np.cumsum(event_class_counts[order], axis=0, dtype=np.int64)
    ready = np.flatnonzero(np.all(cumulative >= targets, axis=1))
    if not len(ready):
        available = cumulative[-1].tolist() if len(cumulative) else []
        raise ValueError(
            f"not enough jets for {name}: need {targets.tolist()}, "
            f"have {available}")
    stop = int(ready[0]) + 1
    return order[:stop], order[stop:]


def _reference_class(config) -> int:
    name = config.kinematic_resampling["reference_class"]
    try:
        return config.jet_class_names.index(name)
    except ValueError as error:
        raise ValueError(
            f"kinematic reference class {name!r} is not a jet class") from error


def _candidate_targets(config, total: int) -> np.ndarray:
    targets = _flavour_targets(config, total)
    factor = float(config.kinematic_resampling["candidate_pool_factor"])
    reference = _reference_class(config)
    expanded = np.ceil(targets * factor).astype(np.int64)
    expanded[reference] = targets[reference]
    return expanded


def _kinematic_bins(config, pt, eta):
    specification = config.kinematic_resampling
    pt_edges = np.asarray(specification["pt_bins"], dtype=np.float64)
    eta_edges = np.asarray(specification["eta_bins"], dtype=np.float64)
    pt_bin = np.clip(
        np.searchsorted(pt_edges, pt, side="right") - 1,
        0, len(pt_edges) - 2)
    eta_bin = np.clip(
        np.searchsorted(eta_edges, eta, side="right") - 1,
        0, len(eta_edges) - 2)
    return pt_bin * (len(eta_edges) - 1) + eta_bin, (
        (len(pt_edges) - 1) * (len(eta_edges) - 1))


def _sample_kinematic_matched(
        config, candidates, candidate_labels, jet_pt, jet_eta, total, rng):
    """Use configured class counts while matching non-reference pT/eta density."""
    targets = _flavour_targets(config, total)
    reference = _reference_class(config)
    reference_candidates = candidates[candidate_labels == reference]
    selected_reference = rng.choice(
        reference_candidates, size=int(targets[reference]), replace=False)
    reference_bins, n_bins = _kinematic_bins(
        config, jet_pt[selected_reference], jet_eta[selected_reference])
    reference_counts = np.bincount(reference_bins, minlength=n_bins).astype(
        np.float64)

    selected = [selected_reference]
    for class_index in range(config.n_jet_classes):
        if class_index == reference:
            continue
        class_candidates = candidates[candidate_labels == class_index]
        class_bins, _ = _kinematic_bins(
            config, jet_pt[class_candidates], jet_eta[class_candidates])
        class_counts = np.bincount(class_bins, minlength=n_bins).astype(
            np.float64)
        density_ratio = np.divide(
            reference_counts, class_counts,
            out=np.zeros_like(reference_counts), where=class_counts > 0)
        weights = density_ratio[class_bins]
        if weights.sum() == 0:
            weights = np.ones(len(class_candidates), dtype=np.float64)
        else:
            weights = 0.999 * weights / weights.sum() + 0.001 / len(weights)
        weights /= weights.sum()
        selected.append(rng.choice(
            class_candidates, size=int(targets[class_index]),
            replace=False, p=weights))
    return np.concatenate(selected)


def _reuse_training_events(upstream_indices, event_numbers, size, seed, step=None):
    """Select all upstream jets from each chosen event, to the exact B size."""
    events, inverse, counts = np.unique(
        event_numbers[upstream_indices], return_inverse=True, return_counts=True)
    order = np.random.default_rng(seed).permutation(events.size)
    selected = np.zeros(events.size, dtype=bool)
    # Replay the same sequence of whole-event increments at every scan point.
    increment = step or size
    for _ in range(0, size, increment):
        remaining = order[~selected[order]]
        cumulative = np.cumsum(counts[remaining], dtype=np.int64)
        stop = int(np.searchsorted(cumulative, increment, side="right"))
        deficit = increment - (int(cumulative[stop - 1]) if stop else 0)
        tail = remaining[stop:]
        singletons = tail[counts[tail] == 1][:deficit]
        if len(singletons) != deficit:
            raise ValueError("Cannot reach the requested B-train size using whole upstream events")
        selected[remaining[:stop]] = True
        selected[singletons] = True
    return upstream_indices[selected[inverse]]


def build_split_indices(config, flavours, event_numbers, jet_pt, jet_eta) -> ExperimentSplits:
    flavours = np.asarray(flavours)
    event_numbers = np.asarray(event_numbers)
    jet_pt = np.asarray(jet_pt)
    jet_eta = np.asarray(jet_eta)
    if (
            flavours.ndim != 1
            or event_numbers.ndim != 1
            or jet_pt.ndim != 1
            or jet_eta.ndim != 1
            or not (len(flavours) == len(event_numbers) == len(jet_pt) == len(jet_eta))):
        raise ValueError(
            "flavours/event_numbers/jet_pt/jet_eta must be equal-length "
            "one-dimensional arrays")

    valid = np.flatnonzero(
        np.isin(flavours, list(config.flavour_to_label))
        & np.isfinite(jet_pt) & np.isfinite(jet_eta))
    valid_events = event_numbers[valid]
    unique_events, inverse, event_counts = np.unique(
        valid_events, return_inverse=True, return_counts=True)
    labels = np.asarray([
        config.flavour_to_label[int(value)] for value in flavours[valid]
    ], dtype=np.int64)
    event_class_counts = np.zeros(
        (len(unique_events), config.n_jet_classes), dtype=np.int64)
    np.add.at(event_class_counts, (inverse, labels), 1)

    rng = np.random.default_rng(config.data_seed)
    remaining = rng.permutation(len(unique_events))
    reserved: dict[str, np.ndarray] = {}
    shared_validation = bool(getattr(config, "shared_validation", False))
    reuse_seed = getattr(config, "reuse_seed", None)
    if reuse_seed is not None and not 0 < config.b_train <= config.a_train:
        raise ValueError("Data reuse requires 0 < b_train <= a_train")
    reserved["y_test"], remaining = _reserve_natural(
        remaining, event_counts, config.y_test, "y_test")
    if shared_validation:
        reserved["a_val"], remaining = _reserve_natural(
            remaining, event_counts, config.a_val, "a_val")
        reserved["b_val"] = reserved["a_val"]
    else:
        reserved["b_val"], remaining = _reserve_natural(
            remaining, event_counts, config.b_val, "b_val")
    # Reproduce the disjoint parent RNG stream before replacing only B.
    matched = getattr(config, "reuse_parent_b", None) is not None
    if config.b_train and (reuse_seed is None or matched):
        reserved["b_train"], remaining = _reserve_targets(
            remaining, event_class_counts,
            _candidate_targets(config, config.b_train), "b_train")
    else:
        reserved["b_train"] = np.empty(0, dtype=remaining.dtype)
    if not shared_validation:
        reserved["a_val"], remaining = _reserve_natural(
            remaining, event_counts, config.a_val, "a_val")
    reserved["a_train"], remaining = _reserve_targets(
        remaining, event_class_counts,
        _candidate_targets(config, config.a_train), "a_train")

    arrays: dict[str, np.ndarray] = {}
    for name in SPLIT_NAMES:
        if name == "b_train" and reuse_seed is not None and not matched:
            # Select from A with an independent RNG so the holdouts stay fixed.
            arrays[name] = _reuse_training_events(
                arrays["a_train"], event_numbers, config.b_train, reuse_seed,
                getattr(config, "reuse_step", None))
            continue
        if name == "b_val" and shared_validation:
            # Both training stages must make early-stopping decisions on the
            # identical jet set, not merely on the same reserved events.
            arrays[name] = arrays["a_val"].copy()
            continue
        requested = int(getattr(config, name))
        if requested == 0:
            arrays[name] = np.empty(0, dtype=np.int64)
            continue
        candidate_mask = np.isin(inverse, reserved[name])
        candidates = valid[candidate_mask]
        if name.endswith("train"):
            candidate_labels = labels[candidate_mask]
            selected = _sample_kinematic_matched(
                config, candidates, candidate_labels, jet_pt, jet_eta,
                requested, rng)
        else:
            selected = rng.choice(
                candidates, size=requested, replace=False)
        arrays[name] = np.sort(selected.astype(np.int64, copy=False))

    if matched:
        arrays["b_train"] = _reuse_training_events(
            arrays["a_train"], event_numbers, config.b_train, reuse_seed)
    event_sets = {
        name: np.unique(event_numbers[indices])
        for name, indices in arrays.items()
    }
    overlaps = {}
    for left_index, left in enumerate(SPLIT_NAMES):
        for right in SPLIT_NAMES[left_index + 1:]:
            jet_overlap = int(np.intersect1d(arrays[left], arrays[right]).size)
            event_overlap = int(
                np.intersect1d(event_sets[left], event_sets[right]).size)
            overlaps[f"{left}_{right}"] = {
                "jet_overlap": jet_overlap,
                "event_overlap": event_overlap,
            }
            is_shared_validation_pair = (
                shared_validation and {left, right} == {"a_val", "b_val"})
            if is_shared_validation_pair:
                if not np.array_equal(arrays[left], arrays[right]):
                    raise RuntimeError("shared validation indices differ")
            elif reuse_seed is not None and (left, right) == ("a_train", "b_train"):
                if jet_overlap != len(arrays["b_train"]):
                    raise RuntimeError("B-train must be a subset of A-train")
            elif jet_overlap or event_overlap:
                raise RuntimeError(f"split overlap detected for {left}/{right}")

    class_counts = {
        name: {
            config.jet_class_names[class_index]: int(np.count_nonzero(
                flavours[indices] == flavour))
            for flavour, class_index in config.flavour_to_label.items()
        }
        for name, indices in arrays.items()
    }
    summary = {
        "data_seed": int(config.data_seed),
        "selected_jets": {name: int(len(value)) for name, value in arrays.items()},
        "unique_events": {name: int(len(value)) for name, value in event_sets.items()},
        "class_counts": class_counts,
        "index_sha256": {name: _hash(value) for name, value in arrays.items()},
        "event_sha256": {name: _hash(value) for name, value in event_sets.items()},
        "overlaps": overlaps,
        "flavour_sampling": getattr(
            config, "flavour_sampling", {"mode": "balanced"}),
        "kinematic_resampling": config.kinematic_resampling,
    }
    return ExperimentSplits(arrays, summary)


def generate_split_bundle(config, *, force: bool = False) -> ExperimentSplits:
    output = Path(config.split_dir)
    index_path = output / "indices.npz"
    manifest_path = output / "split_manifest.json"
    if index_path.exists() and manifest_path.exists() and not force:
        return load_split_bundle(output, config=config)

    request = _split_request(config)
    with h5py.File(config.train_file, "r") as handle:
        jets = handle["jets"]
        fields = (
            "HadronConeExclTruthLabelID", "eventNumber",
            "pt_btagJes", "eta_btagJes")
        _require_fields(jets, fields, "jets")
        values = _read_fields(jets, fields, 0, _row_count(jets, fields[0]))
    result = build_split_indices(
        config, values[fields[0]], values[fields[1]],
        values[fields[2]], values[fields[3]])
    result.summary["request"] = request
    output.mkdir(parents=True, exist_ok=True)
    _save_cache_atomic(str(index_path), result.arrays)
    temporary = output / ".split_manifest.json.tmp"
    temporary.write_text(
        json.dumps(result.summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8")
    temporary.replace(manifest_path)
    return result


def load_split_bundle(
        directory: str | Path, *, config=None) -> ExperimentSplits:
    directory = Path(directory)
    with np.load(directory / "indices.npz") as values:
        arrays = {name: values[name] for name in SPLIT_NAMES}
    summary = json.loads(
        (directory / "split_manifest.json").read_text(encoding="utf-8"))
    index_hashes = summary.get("index_sha256")
    split_sizes = summary.get("selected_jets")
    if not isinstance(index_hashes, dict) or not isinstance(split_sizes, dict):
        raise ValueError(f"split bundle is missing index hashes or sizes: {directory}")
    if config is not None and summary.get("request") != _split_request(config):
        raise ValueError(
            "split bundle does not match the active data configuration; "
            "use a new split_dir or regenerate with --force")
    for name, values in arrays.items():
        if values.ndim != 1 or values.size != split_sizes.get(name):
            raise ValueError(f"split index shape mismatch for {name}")
        if _hash(values) != index_hashes.get(name):
            raise ValueError(f"split index hash mismatch for {name}")
    return ExperimentSplits(arrays, summary)


def _source_identity(path: str) -> str:
    stat = os.stat(path)
    return f"{os.path.abspath(path)}:{stat.st_size}:{stat.st_mtime_ns}"


def _cache_path(
        config, split_name: str, indices: np.ndarray, normalization_index_sha256: str,
) -> Path:
    payload = b"\0".join((
        _source_identity(config.train_file).encode(),
        split_name.encode(),
        np.asarray(indices, dtype=np.int64).tobytes(),
        ",".join(config.track_fields).encode(),
        ",".join(config.jet_fields).encode(),
        str(config.top_k).encode(),
        json.dumps(config.normalization, sort_keys=True).encode(),
        json.dumps(config.truth_vertex, sort_keys=True).encode(),
        normalization_index_sha256.encode(),
    ))
    digest = hashlib.sha256(payload).hexdigest()[:20]
    # This is a cache stem, rather than one archive file. Each field is stored
    # separately as a .npy file so training processes can map the same pages
    # instead of independently materialising a complete .npz archive in RAM.
    return Path(config.cache_dir) / f"{split_name}_{digest}"


def _processed_manifest_path(cache_stem: Path) -> Path:
    return cache_stem.with_name(f"{cache_stem.name}.manifest.json")


def _processed_cache_lock(cache_stem: Path) -> FileLock:
    return FileLock(str(cache_stem.with_suffix(".lock")))


def _save_processed_cache_atomic(
        cache_stem: Path, arrays: dict[str, np.ndarray], *, force: bool) -> None:
    cache_stem.parent.mkdir(parents=True, exist_ok=True)
    with _processed_cache_lock(cache_stem):
        if not force and _processed_manifest_path(cache_stem).is_file():
            # Another worker published this split while we were preparing it.
            return
        _publish_processed_cache(cache_stem, arrays)


def _publish_processed_cache(
        cache_stem: Path, arrays: dict[str, np.ndarray]) -> None:
    """Publish a field-wise, memory-mappable processed cache atomically.

    The manifest is the commit marker. Field file names include a unique
    generation token, so a forced rebuild never exposes a mixed old/new cache
    to a concurrent reader.
    """
    generation = f"{os.getpid()}_{uuid.uuid4().hex}"
    published = []
    temporary = None
    try:
        specifications = {}
        for name, values in arrays.items():
            destination = cache_stem.with_name(
                f"{cache_stem.name}.{generation}.{name}.npy")
            handle = tempfile.NamedTemporaryFile(
                prefix=f".{cache_stem.name}.{generation}.{name}.",
                suffix=".npy", dir=cache_stem.parent, delete=False)
            temporary = Path(handle.name)
            handle.close()
            np.save(temporary, values, allow_pickle=False)
            os.replace(temporary, destination)
            temporary = None
            published.append(destination)
            specifications[name] = {
                "file": destination.name,
                "shape": list(values.shape),
                "dtype": str(values.dtype),
            }
        manifest = {"arrays": specifications}
        handle = tempfile.NamedTemporaryFile(
            prefix=f".{cache_stem.name}.{generation}.", suffix=".json",
            dir=cache_stem.parent, mode="w", encoding="utf-8", delete=False)
        temporary = Path(handle.name)
        json.dump(manifest, handle, indent=2, sort_keys=True)
        handle.write("\n")
        handle.close()
        os.replace(temporary, _processed_manifest_path(cache_stem))
        temporary = None
    except BaseException:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
        for path in published:
            path.unlink(missing_ok=True)
        raise


def _processed_specifications(manifest_text: str, manifest_path: Path) -> dict:
    manifest = json.loads(manifest_text)
    if not isinstance(manifest, dict) or not isinstance(manifest.get("arrays"), dict):
        raise ValueError(f"processed cache schema mismatch: {manifest_path}")
    return manifest["arrays"]


def _processed_field_path(cache_stem: Path, name: str, specification: dict) -> Path:
    if not isinstance(specification, dict):
        raise ValueError(f"processed cache field specification is invalid: {name}")
    filename = specification.get("file")
    if (
            not isinstance(filename, str)
            or Path(filename).name != filename
            or not filename.startswith(f"{cache_stem.name}.")
            or not filename.endswith(f".{name}.npy")):
        raise ValueError(f"processed cache field path is invalid: {name}")
    return cache_stem.parent / filename


def _load_processed_cache_fields(cache_stem, specifications, fields):
    selected = tuple(specifications) if fields is None else tuple(fields)
    missing = set(selected) - set(specifications)
    if missing:
        raise KeyError(f"processed cache is missing fields: {sorted(missing)}")

    arrays = {}
    for name in selected:
        specification = specifications[name]
        path = _processed_field_path(cache_stem, name, specification)
        # Copy-on-write maps keep the files immutable even if a future tensor
        # operation accidentally writes to an input. They also present a
        # writable NumPy view to torch.from_numpy without copying the array.
        values = np.load(path, mmap_mode="c", allow_pickle=False)
        if list(values.shape) != specification.get("shape"):
            raise ValueError(f"processed cache field shape mismatch: {name}")
        if str(values.dtype) != specification.get("dtype"):
            raise ValueError(f"processed cache field dtype mismatch: {name}")
        arrays[name] = values
    return arrays


def _load_processed_cache(
        cache_stem: Path, fields: tuple[str, ...] | list[str] | None):
    manifest_path = _processed_manifest_path(cache_stem)
    manifest = manifest_path.read_text(encoding="utf-8")
    while True:
        specifications = _processed_specifications(manifest, manifest_path)
        try:
            return _load_processed_cache_fields(cache_stem, specifications, fields)
        except FileNotFoundError:
            # A replaced generation can disappear before a reader opens its maps.
            current = manifest_path.read_text(encoding="utf-8")
            if current == manifest:
                raise
            manifest = current


def _allocate(
        n: int, k: int, n_track_features: int,
        n_jet_features: int) -> dict[str, np.ndarray]:
    return {
        "X": np.empty((n, k, n_track_features), dtype=np.float32),
        "jet_X": np.empty((n, n_jet_features), dtype=np.float32),
        "mask": np.empty((n, k), dtype=np.bool_),
        "y": np.empty(n, dtype=np.int64),
        "origin": np.empty((n, k), dtype=np.int64),
        "truth_pair": np.empty((n, k, k), dtype=np.float32),
        "jet_pt": np.empty(n, dtype=np.float32),
        "jet_eta": np.empty(n, dtype=np.float32),
        "event_number": np.empty(n, dtype=np.int64),
        "source_index": np.empty(n, dtype=np.int64),
    }


def _normalization_path(config, bundle) -> Path:
    payload = b"\0".join((
        _source_identity(config.train_file).encode(),
        bundle.summary["index_sha256"]["a_train"].encode(),
        ",".join(config.track_fields).encode(),
        ",".join(config.jet_fields).encode(),
        str(config.top_k).encode(),
        json.dumps(config.normalization, sort_keys=True).encode(),
    ))
    digest = hashlib.sha256(payload).hexdigest()[:20]
    return Path(config.cache_dir) / f"normalization_{digest}.npz"


def _standardization_statistics(arrays, config):
    track_sum = np.zeros(len(config.track_fields), dtype=np.float64)
    track_square_sum = np.zeros(len(config.track_fields), dtype=np.float64)
    track_count = 0
    for start in range(0, len(arrays["X"]), 8192):
        stop = min(start + 8192, len(arrays["X"]))
        values = arrays["X"][start:stop][arrays["mask"][start:stop]]
        track_sum += values.sum(axis=0, dtype=np.float64)
        track_square_sum += np.square(
            values, dtype=np.float64).sum(axis=0, dtype=np.float64)
        track_count += len(values)
    if track_count == 0 or len(arrays["jet_X"]) == 0:
        raise ValueError("cannot derive normalization from an empty A-train sample")

    track_mean = track_sum / track_count
    track_variance = np.maximum(
        track_square_sum / track_count - np.square(track_mean), 0.0)
    jet_mean = arrays["jet_X"].mean(axis=0, dtype=np.float64)
    jet_variance = arrays["jet_X"].var(axis=0, dtype=np.float64)
    epsilon = float(config.normalization["epsilon"])
    track_std = np.sqrt(track_variance)
    jet_std = np.sqrt(jet_variance)
    track_std[track_std < epsilon] = 1.0
    jet_std[jet_std < epsilon] = 1.0
    return {
        "track_mean": track_mean.astype(np.float32),
        "track_std": track_std.astype(np.float32),
        "jet_mean": jet_mean.astype(np.float32),
        "jet_std": jet_std.astype(np.float32),
    }


def _apply_standardization(arrays, statistics):
    for start in range(0, len(arrays["X"]), 8192):
        stop = min(start + 8192, len(arrays["X"]))
        values = arrays["X"][start:stop]
        values -= statistics["track_mean"]
        values /= statistics["track_std"]
        values[~arrays["mask"][start:stop]] = 0.0
    arrays["jet_X"] -= statistics["jet_mean"]
    arrays["jet_X"] /= statistics["jet_std"]


def _load_statistics(path):
    with np.load(path) as values:
        required = {"track_mean", "track_std", "jet_mean", "jet_std"}
        if set(values.files) != required:
            raise ValueError(f"normalization cache schema mismatch: {path}")
        return {name: values[name] for name in required}


def _read_track_block(tracks, names, start, stop):
    """Read one contiguous track block.

    A single full-rowstruct read is markedly faster than an h5py field-subset
    read for compound datasets, because the subset conversion dominates.  Group
    layouts (field-per-dataset) keep using the explicit field reads.
    """
    if isinstance(tracks, h5py.Dataset):
        return tracks[start:stop]
    return _read_fields(tracks, names, start, stop)


def _process_selection(
        config, jet_block, track_block, selected, start, output_k, outputs,
        out_pos, track_fields, truth_vertex_field):
    """Fill one split's output buffers from an already-read source block.

    The selection and ordering are byte-for-byte the original per-split logic;
    ``selected`` must be the ascending source indices of one split that fall
    inside the block read into ``jet_block``/``track_block``.
    """
    local = selected - start
    flavour = jet_block["HadronConeExclTruthLabelID"][local]
    keep_flavour = np.isin(flavour, list(config.flavour_to_label))
    if not keep_flavour.any():
        return out_pos
    selected = selected[keep_flavour]
    local = local[keep_flavour]
    flavour = flavour[keep_flavour]

    valid = track_block["valid"][local].astype(bool)
    d0 = track_block["lifetimeSignedD0"][local].astype(np.float32)
    z0_sin_theta = track_block["z0SinTheta"][local].astype(np.float32)
    significance = track_block[
        "lifetimeSignedD0Significance"][local].astype(np.float32)
    keep = (
        valid
        & (np.abs(d0) < 3.5)
        & (np.abs(z0_sin_theta) < 5.0))
    rank = np.abs(significance)
    rank[~keep] = -np.inf
    order = np.argsort(-rank, axis=1)[:, :output_k]
    rows = np.arange(len(local))[:, None]
    top_mask = keep[rows, order]
    has_track = top_mask.any(axis=1)
    if not has_track.any():
        return out_pos

    selected = selected[has_track]
    local = local[has_track]
    flavour = flavour[has_track]
    order = order[has_track]
    top_mask = top_mask[has_track]
    rows = np.arange(len(local))[:, None]
    count = len(local)
    destination = slice(out_pos, out_pos + count)

    features = np.stack([
        track_block[name][local].astype(np.float32)
        for name in track_fields
    ], axis=-1)
    outputs["X"][destination] = np.where(
        top_mask[..., None], features[rows, order], 0.0)
    outputs["jet_X"][destination] = np.stack([
        jet_block[name][local].astype(np.float32)
        for name in config.jet_fields
    ], axis=-1)
    outputs["mask"][destination] = top_mask
    outputs["y"][destination] = np.asarray([
        config.flavour_to_label[int(value)] for value in flavour
    ], dtype=np.int64)
    origin = track_block[
        "ftagTruthOriginLabel"][local].astype(np.int64)[rows, order]
    vertex_index = track_block[
        truth_vertex_field][local].astype(np.int64)[rows, order]
    outputs["origin"][destination] = np.where(top_mask, origin, -1)
    truth_vertex_valid = top_mask & (vertex_index >= 0)
    valid_pair = (
        truth_vertex_valid[:, :, None]
        & truth_vertex_valid[:, None, :])
    same_vertex = vertex_index[:, :, None] == vertex_index[:, None, :]
    off_diagonal = ~np.eye(output_k, dtype=bool)[None, :, :]
    outputs["truth_pair"][destination] = np.where(
        valid_pair & off_diagonal, same_vertex.astype(np.float32), -1.0)
    outputs["jet_pt"][destination] = jet_block[
        "pt_btagJes"][local].astype(np.float32)
    outputs["jet_eta"][destination] = jet_block[
        "eta_btagJes"][local].astype(np.float32)
    outputs["event_number"][destination] = jet_block[
        "eventNumber"][local].astype(np.int64)
    outputs["source_index"][destination] = selected
    return out_pos + count


def _index_union(split_indices):
    if len(split_indices) == 1:
        return next(iter(split_indices.values()))
    return np.unique(np.concatenate(list(split_indices.values())))


def _plan_split_reads(config, pending, block_rows):
    """Validate the source and plan one chunk-aligned pass over the selected jets."""
    track_read_fields = _unique((
        *TRACK_AUX_FIELDS, config.truth_vertex["field"], *config.track_fields))
    with h5py.File(config.train_file, "r") as handle:
        jets, tracks = handle["jets"], handle["tracks"]
        _require_fields(jets, _unique((*JET_AUX_FIELDS, *config.jet_fields)), "jets")
        _require_fields(tracks, track_read_fields, "tracks")
        n_rows = _row_count(jets, JET_AUX_FIELDS[0])
        if _row_count(tracks, TRACK_AUX_FIELDS[0]) != n_rows:
            raise ValueError("jets and tracks must have the same first dimension")
        track_array = tracks["valid"] if isinstance(tracks, h5py.Group) else tracks
        output_k = min(config.top_k, track_array.shape[1])
        chunk_rows = track_array.chunks[0] if track_array.chunks else min(2048, max(n_rows, 1))
    split_indices = {
        name: _normalise_indices(indices, n_rows) for name, indices, _ in pending
    }
    union = _index_union(split_indices)
    jobs = [(start, stop, int(union[begin]), int(union[end - 1]))
            for begin, end, start, stop in _block_slices(union, n_rows, chunk_rows, block_rows)]
    return split_indices, jobs, output_k


def _read_split_blocks(payload):
    config, split_indices, jobs, output_k, progress = payload
    track_fields = list(config.track_fields)
    truth_vertex_field = config.truth_vertex["field"]
    track_read_fields = _unique((*TRACK_AUX_FIELDS, truth_vertex_field, *track_fields))
    jet_read_fields = _unique((*JET_AUX_FIELDS, *config.jet_fields))
    outputs = {
        name: _allocate(len(indices), output_k, len(track_fields), len(config.jet_fields))
        for name, indices in split_indices.items()
    }
    out_pos = dict.fromkeys(split_indices, 0)
    with h5py.File(config.train_file, "r") as handle:
        jets, tracks = handle["jets"], handle["tracks"]
        for start, stop, low, high in jobs:
            jet_block = _read_fields(jets, jet_read_fields, start, stop)
            track_block = _read_track_block(tracks, track_read_fields, start, stop)
            for name, indices in split_indices.items():
                left = int(np.searchsorted(indices, low, side="left"))
                right = int(np.searchsorted(indices, high, side="right"))
                if left < right:
                    out_pos[name] = _process_selection(
                        config, jet_block, track_block, indices[left:right], start, output_k,
                        outputs[name], out_pos[name], track_fields, truth_vertex_field)
                    if progress:
                        print(f"  {name}: {right:,}/{len(indices):,}")
    return {name: {key: value[:out_pos[name]] for key, value in output.items()}
            for name, output in outputs.items()}


def _read_raw_splits(config, pending, *, block_rows=None, progress=False, workers=1):
    split_indices, jobs, output_k = _plan_split_reads(config, pending, block_rows)
    if workers == 1 or len(jobs) <= 1:
        return _read_split_blocks((config, split_indices, jobs, output_k, progress))

    workers = min(workers, len(jobs))
    boundaries = [round(i * len(jobs) / workers) for i in range(workers + 1)]
    payloads = []
    for first, stop in zip(boundaries[:-1], boundaries[1:], strict=True):
        # Pass each process only the selected rows in its contiguous blocks.
        low, high = jobs[first][2], jobs[stop - 1][3]
        assigned = {
            name: indices[np.searchsorted(indices, low):np.searchsorted(indices, high, side="right")]
            for name, indices in split_indices.items()
        }
        payloads.append((config, assigned, jobs[first:stop], output_k, False))
    with ProcessPoolExecutor(max_workers=workers) as executor:
        partials = list(executor.map(_read_split_blocks, payloads))
    merged = {
        name: {key: np.concatenate([part[name][key] for part in partials])
               for key in partials[0][name]}
        for name in split_indices
    }
    if progress:
        for name, arrays in merged.items():
            print(f"  {name}: built {len(arrays['y']):,} rows")
    return merged


def default_cache_workers() -> int:
    """Sensible default parallelism for first-time processed-cache builds."""
    return max(1, min(os.cpu_count() or 1, 16))


def _validate_workers(workers) -> int:
    if not isinstance(workers, int) or isinstance(workers, bool) or workers < 1:
        raise ValueError("workers must be a positive integer")
    return workers


def _processed_split_entries(config, bundle, split_names):
    normalization_source = config.normalization["source_split"]
    normalization_index_sha256 = bundle.summary["index_sha256"][normalization_source]
    entries = []
    for name in split_names:
        if name not in bundle.arrays:
            raise KeyError(f"unknown post-refine split {name!r}")
        indices = np.asarray(bundle.arrays[name], dtype=np.int64)
        path = _cache_path(config, name, indices, normalization_index_sha256)
        entries.append((name, indices, path))
    return entries


def _build_processed_splits(config, bundle, entries, *, force, block_rows, progress, workers):
    pending = [entry for entry in entries
               if force or not _processed_manifest_path(entry[2]).exists()]
    if not pending:
        return

    stats_path = _normalization_path(config, bundle)
    source = config.normalization["source_split"]
    pending_names = [name for name, _, _ in pending]
    needs_source_statistics = (
        not stats_path.exists()) or (force and source in pending_names)

    if needs_source_statistics:
        source_entry = next(
            (entry for entry in pending if entry[0] == source), None)
        explicit_source = source_entry is not None
        if source_entry is None:
            source_entry = (
                source, np.asarray(bundle.arrays[source], dtype=np.int64), None)
        source_raw = _read_raw_splits(
            config, [source_entry], block_rows=block_rows, progress=progress,
            workers=workers)[source]
        statistics = _standardization_statistics(source_raw, config)
        _save_cache_atomic(str(stats_path), statistics)
        if explicit_source:
            _apply_standardization(source_raw, statistics)
            _save_processed_cache_atomic(source_entry[2], source_raw, force=force)
            pending = [entry for entry in pending if entry[0] != source]
        del source_raw
    else:
        statistics = _load_statistics(stats_path)

    if pending:
        raw = _read_raw_splits(
            config, pending, block_rows=block_rows, progress=progress,
            workers=workers)
        for name, _, path in pending:
            arrays = raw[name]
            _apply_standardization(arrays, statistics)
            _save_processed_cache_atomic(path, arrays, force=force)
        del raw

def load_processed_split(
        config, split_name: str, *, force: bool = False,
        block_rows: int | None = None, progress: bool = False,
        fields: tuple[str, ...] | list[str] | None = None, bundle=None):
    if bundle is None:
        bundle = load_split_bundle(config.split_dir, config=config)
    entries = _processed_split_entries(config, bundle, (split_name,))
    _build_processed_splits(
        config, bundle, entries, force=force, block_rows=block_rows,
        progress=progress, workers=1)
    return _load_processed_cache(entries[0][2], fields)


def load_processed_splits(
        config, split_names, *, force: bool = False,
        block_rows: int | None = None, progress: bool = False,
        workers: int = 1, bundle=None):
    """Read the normalization source first, then build the remaining splits together."""
    workers = _validate_workers(workers)
    if bundle is None:
        bundle = load_split_bundle(config.split_dir, config=config)
    entries = _processed_split_entries(config, bundle, split_names)
    _build_processed_splits(
        config, bundle, entries, force=force, block_rows=block_rows,
        progress=progress, workers=workers)
    cache_directory = str(Path(config.cache_dir).resolve())
    return {
        name: {
            "cache_directory": cache_directory,
            "retained_after_track_selection": len(_load_processed_cache(path, ("y",))["y"]),
        }
        for name, _, path in entries
    }


class JetTrackDataset(Dataset):
    def __init__(self, arrays: dict[str, np.ndarray]):
        self.tensors = {
            name: torch.from_numpy(value) for name, value in arrays.items()
        }

    def __len__(self):
        return len(self.tensors["y"])

    def __getitem__(self, index):
        return {name: value[index] for name, value in self.tensors.items()}


def create_loader(
        config, split_name: str, *, shuffle: bool | None = None,
        force: bool = False, block_rows: int | None = None,
        progress: bool = False, batch_size: int | None = None,
        fields: tuple[str, ...] | list[str] | None = None, bundle=None):
    from src.pipeline.experiment_config import dataloader_generator, seed_dataloader_worker

    arrays = load_processed_split(
        config, split_name, force=force, block_rows=block_rows,
        progress=progress, fields=fields, bundle=bundle)
    if shuffle is None:
        shuffle = split_name.endswith("train")
    split_offset = {
        "a_train": 0, "a_val": 1, "b_train": 2, "b_val": 3, "y_test": 4,
    }[split_name]
    loader = DataLoader(
        JetTrackDataset(arrays),
        batch_size=batch_size or config.batch_size,
        shuffle=shuffle,
        num_workers=config.num_workers,
        persistent_workers=config.num_workers > 0,
        pin_memory=torch.cuda.is_available(),
        generator=dataloader_generator(config.seed + split_offset),
        worker_init_fn=seed_dataloader_worker,
    )
    return loader, arrays
