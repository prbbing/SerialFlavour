"""Create and validate the event-disjoint A/B/Y split bundle."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import h5py
import numpy as np

from src.data import (
    _block_slices, _normalise_indices, _read_fields, _require_fields,
    _row_count, _save_cache_atomic,
)


SPLIT_VERSION = "parallel_refine_event_v2"
SPLIT_NAMES = ("a_train", "a_val", "b_train", "b_val", "y_test")


@dataclass(frozen=True)
class ParallelRefineSplits:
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
    reference_dir = getattr(config, "y_test_reference_split_dir", None)
    if reference_dir is not None:
        reference_path = Path(reference_dir).resolve()
        if reference_path == Path(config.split_dir).resolve():
            raise ValueError("Y-test reference must use a different split directory")
        reference = json.loads(
            (reference_path / "split_manifest.json").read_text(encoding="utf-8"))
        reference_request = reference["request"]
        expected_sizes = {**request["sizes"], **{
            name: reference_request["sizes"][name] for name in ("a_train", "b_train")}}
        if (reference.get("split_version") != SPLIT_VERSION
                or reference_request != {**request, "sizes": expected_sizes}):
            raise ValueError(f"Y-test reference does not match the data protocol: {reference_path}")
        request["y_test_reference"] = {
            "split_dir": str(reference_path),
            "index_sha256": reference["index_sha256"]["y_test"],
        }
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


def build_split_indices(
        config, flavours, event_numbers, jet_pt, jet_eta, *,
        y_test_indices=None) -> ParallelRefineSplits:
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
    reserved["y_test"], remaining = _reserve_natural(
        remaining, event_counts, config.y_test, "y_test")
    if shared_validation:
        reserved["a_val"], remaining = _reserve_natural(
            remaining, event_counts, config.a_val, "a_val")
        reserved["b_val"] = reserved["a_val"]
    else:
        reserved["b_val"], remaining = _reserve_natural(
            remaining, event_counts, config.b_val, "b_val")
    if config.b_train:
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
        if name == "y_test" and y_test_indices is not None:
            selected = np.asarray(y_test_indices)
            # The reference may select only part of the last reserved event.
            # Keep the full event reservation so no training split can use it.
            if (selected.shape != (requested,)
                    or not np.issubdtype(selected.dtype, np.integer)
                    or len(np.unique(selected)) != requested
                    or not np.isin(selected, candidates, assume_unique=True).all()):
                raise ValueError("Reference Y-test indices do not match the reserved test events")
        elif name.endswith("train"):
            candidate_labels = labels[candidate_mask]
            selected = _sample_kinematic_matched(
                config, candidates, candidate_labels, jet_pt, jet_eta,
                requested, rng)
        else:
            selected = rng.choice(
                candidates, size=requested, replace=False)
        arrays[name] = np.sort(selected.astype(np.int64, copy=False))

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
        "split_version": SPLIT_VERSION,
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
    return ParallelRefineSplits(arrays, summary)


def generate_split_bundle(config, *, force: bool = False) -> ParallelRefineSplits:
    output = Path(config.split_dir)
    index_path = output / "indices.npz"
    manifest_path = output / "split_manifest.json"
    if index_path.exists() and manifest_path.exists() and not force:
        return load_split_bundle(output, config=config)

    request = _split_request(config)
    y_test_indices = None
    if reference := request.get("y_test_reference"):
        bundle = load_split_bundle(reference["split_dir"])
        if bundle.summary["index_sha256"]["y_test"] != reference["index_sha256"]:
            raise ValueError("Reference Y-test split changed while preparing data")
        y_test_indices = bundle.y_test
    with h5py.File(config.train_file, "r") as handle:
        jets = handle["jets"]
        fields = (
            "HadronConeExclTruthLabelID", "eventNumber",
            "pt_btagJes", "eta_btagJes")
        _require_fields(jets, fields, "jets")
        values = _read_fields(jets, fields, 0, _row_count(jets, fields[0]))
    result = build_split_indices(
        config, values[fields[0]], values[fields[1]],
        values[fields[2]], values[fields[3]], y_test_indices=y_test_indices)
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
        directory: str | Path, *, config=None) -> ParallelRefineSplits:
    directory = Path(directory)
    with np.load(directory / "indices.npz") as values:
        arrays = {name: values[name] for name in SPLIT_NAMES}
    summary = json.loads(
        (directory / "split_manifest.json").read_text(encoding="utf-8"))
    if summary.get("split_version") != SPLIT_VERSION:
        raise ValueError("split bundle version mismatch")
    if config is not None and summary.get("request") != _split_request(config):
        raise ValueError(
            "split bundle does not match the active data configuration; "
            "use a new split_dir or regenerate with --force")
    for name, values in arrays.items():
        if _hash(values) != summary["index_sha256"][name]:
            raise ValueError(f"split index hash mismatch for {name}")
    return ParallelRefineSplits(arrays, summary)


def read_jet_fields(jets, fields, indices):
    n_rows = _row_count(jets, fields[0])
    indices = _normalise_indices(indices, n_rows)
    blocks = {field: [] for field in fields}
    for first, last, start, stop in _block_slices(indices, n_rows, 1, 65536):
        values = _read_fields(jets, fields, start, stop)
        local = indices[first:last] - start
        for field in fields:
            blocks[field].append(values[field][local])
    return tuple(np.concatenate(blocks[field]) for field in fields)


def _select_reused_events(config, parent, rng_seed):
    event_field = "eventNumber"
    flavour_field = "HadronConeExclTruthLabelID"
    with h5py.File(config.train_file, "r") as handle:
        jets = handle["jets"]
        train_events, flavours = read_jet_fields(
            jets, (event_field, flavour_field), parent.a_train)
        events, inverse, counts = np.unique(
            train_events, return_inverse=True, return_counts=True)
        event_sets = {"a_train": events}
        for name in ("a_val", "y_test"):
            (rows,) = read_jet_fields(jets, (event_field,), parent.arrays[name])
            event_sets[name] = np.unique(rows)
    for name, event_ids in event_sets.items():
        if _hash(event_ids) != parent.summary["event_sha256"][name]:
            raise ValueError(f"Parent event hash mismatch for {name}")

    order = np.random.default_rng(rng_seed).permutation(events.size)
    cumulative = np.cumsum(counts[order])
    prefix = int(np.searchsorted(cumulative, config.b_train, side="right"))
    deficit = config.b_train - (int(cumulative[prefix - 1]) if prefix else 0)
    tail = order[prefix:]
    singletons = tail[counts[tail] == 1][:deficit]
    if len(singletons) != deficit:
        raise ValueError("Cannot reach the requested jet count using whole events")
    chosen = np.zeros(events.size, dtype=bool)
    chosen[order[:prefix]] = True
    chosen[singletons] = True
    mask = chosen[inverse]
    selected_events = events[chosen]
    selected_flavours = flavours[mask]
    metadata = {
        "rng_seed": rng_seed,
        "parent_index_sha256": {
            name: parent.summary["index_sha256"][name] for name in event_sets
        },
        "selected_flavour_counts": {
            str(flavour): int(np.count_nonzero(selected_flavours == flavour))
            for flavour in config.flavour_to_label
        },
        "validation_event_overlap": int(np.intersect1d(
            selected_events, event_sets["a_val"], assume_unique=True).size),
        "y_test_event_overlap": int(np.intersect1d(
            selected_events, event_sets["y_test"], assume_unique=True).size),
    }
    return parent.a_train[mask], selected_events, metadata


def prepare_reused_split(config, selection) -> ParallelRefineSplits:
    """Publish a pinned whole-event subset of upstream A-train as B-train."""
    request = _split_request(config)
    parent_path = Path(selection["parent_split_dir"])
    destination = Path(config.split_dir)
    if destination.resolve() == parent_path.resolve():
        raise ValueError("Derived split needs a separate directory")
    parent = load_split_bundle(parent_path)
    parent_request = {**request, "sizes": {
        **request["sizes"], "b_train": selection.get("parent_b_train", 0),
    }}
    if parent.summary["request"] != parent_request:
        raise ValueError("Parent split does not match the upstream data settings")
    if not np.array_equal(parent.a_val, parent.b_val):
        raise ValueError("Expected the original shared validation split")

    if "file" in selection:
        with np.load(selection["file"], allow_pickle=False) as sample:
            indices = sample["jet_indices"]
            events = sample["event_numbers"]
            metadata = json.loads(sample["metadata_json"].item())
    else:
        indices, events, metadata = _select_reused_events(
            config, parent, selection["rng_seed"])
    if (_hash(indices) != selection["jet_index_sha256"]
            or _hash(events) != selection["event_sha256"]):
        raise ValueError("Refiner sample differs from the pinned event selection")
    if (len(indices) != config.b_train
            or not np.isin(indices, parent.a_train, assume_unique=True).all()):
        raise ValueError("Refiner train must be the configured subset of upstream train")
    source_hashes = parent.summary["index_sha256"]
    if (metadata["parent_index_sha256"]
            != {key: source_hashes[key] for key in ("a_train", "a_val", "y_test")}
            or metadata["validation_event_overlap"] != 0
            or metadata["y_test_event_overlap"] != 0):
        raise ValueError("Refiner selection provenance does not match the parent split")

    arrays = {**parent.arrays, "b_train": indices}
    summary = parent.summary
    summary["request"] = request
    summary["selected_jets"]["b_train"] = len(indices)
    summary["unique_events"]["b_train"] = len(events)
    summary["class_counts"]["b_train"] = {
        config.jet_class_names[label]: metadata["selected_flavour_counts"][str(flavour)]
        for flavour, label in config.flavour_to_label.items()
    }
    summary["index_sha256"]["b_train"] = selection["jet_index_sha256"]
    summary["event_sha256"]["b_train"] = selection["event_sha256"]
    # Since B is a subset of A, its overlap with the parent's holdouts is zero.
    summary["overlaps"]["a_train_b_train"] = {
        "jet_overlap": len(indices), "event_overlap": len(events),
    }
    summary["refiner_train_selection"] = {
        **selection, "parent": "a_train", "whole_events": True,
        "rng_seed": metadata["rng_seed"],
    }
    if not destination.exists():
        destination.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=destination.parent) as temp:
            pending = Path(temp) / "bundle"
            pending.mkdir()
            np.savez_compressed(pending / "indices.npz", **arrays)
            (pending / "split_manifest.json").write_text(
                json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            try:
                pending.rename(destination)
            except OSError:
                if not destination.is_dir():
                    raise
    published = load_split_bundle(destination, config=config)
    if published.summary != summary:
        raise ValueError(f"Existing derived split differs from the planned split: {destination}")
    return published
