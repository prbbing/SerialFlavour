"""Checkpoint-bound pair probabilities and frozen track embeddings for DNN-graph."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.parallel_refine.cache import (
    FeatureCacheWriter, read_feature_cache_arrays, sha256_array, sha256_file)
from src.parallel_refine.config import SeedRun, StudyConfig, active_parallel_config
from src.parallel_refine.splits import load_split_bundle


GRAPH_CACHE_VERSION = "parallel_refine_pair_graph_v1"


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


def graph_cache_directory(study, run, split, checkpoint, split_index_sha256):
    identity = (
        f"{GRAPH_CACHE_VERSION}_{sha256_file(checkpoint)[:12]}_"
        f"{split_index_sha256[:12]}")
    return Path(study.cache["graph_root"]) / run.output_name / split / identity


def graph_cache_writer(directory: Path, *, length: int, tracks: int,
                       embedding_dim: int, dtype: str):
    fields = {
        "pair_probs": ((length, tracks, tracks), dtype),
        "track_mask": ((length, tracks), "bool"),
        "track_embedding": ((length, tracks, embedding_dim), dtype),
    }
    return FeatureCacheWriter(directory, length, fields)


def _load_graph_arrays(directory, manifest):
    fields = ("pair_probs", "track_mask", "track_embedding")
    arrays = read_feature_cache_arrays(directory, manifest, fields)
    return GraphFeatureCache(directory=directory, manifest=manifest, **arrays)


def load_graph_cache(study: StudyConfig, run: SeedRun, split: str) -> GraphFeatureCache:
    checkpoint = study.checkpoint(run)
    if not checkpoint.is_file():
        raise FileNotFoundError(f"missing Parallel checkpoint: {checkpoint}")
    active_config = active_parallel_config(study, run)
    bundle = load_split_bundle(active_config.split_dir, config=active_config)
    split_hash = bundle.summary["index_sha256"][split]
    directory = graph_cache_directory(study, run, split, checkpoint, split_hash)
    if (directory / ".building").exists():
        raise RuntimeError(f"graph cache is still being built: {directory}")
    path = directory / "manifest.json"
    if not path.is_file():
        raise FileNotFoundError(
            f"missing graph cache: {directory}; run scripts/generate_cache.py")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    expected = {
        "version": GRAPH_CACHE_VERSION,
        "study_name": study.study_name,
        "parallel_seed": run.seed,
        "parallel_output_name": run.output_name,
        "split": split,
        "checkpoint_sha256": sha256_file(checkpoint),
        "split_index_sha256": split_hash,
        "top_k": int(active_config.top_k),
        "storage_dtype": study.cache.get("graph_dtype", "float32"),
    }
    mismatches = {key: (manifest.get(key), value) for key, value in expected.items()
                  if manifest.get(key) != value}
    if mismatches:
        raise ValueError(f"graph cache identity mismatch: {mismatches}")
    result = _load_graph_arrays(directory, manifest)
    if sha256_array(np.asarray(result.source_index)) != manifest["source_index_sha256"]:
        raise ValueError("graph cache source_index hash mismatch")
    return result
