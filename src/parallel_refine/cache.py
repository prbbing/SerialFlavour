"""Extract tabular and graph features from a frozen Transformer."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from src.parallel_refine.auxiliary_evaluation import (
    AuxiliaryAccumulator, read_auxiliary_statistics, write_auxiliary_statistics)
from src.parallel_refine.config import GRAPH_RECIPE
from src.parallel_refine.data import create_loader
from src.parallel_refine.feature_cache import FeatureCacheWriter, ThreadedWriter, graph_cache_writer
from src.parallel_refine.upstream import build_parallel, checkpoint_config, frozen_parallel_outputs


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
                         and GRAPH_RECIPE in study.refiners["recipes"])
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

    model = build_parallel(checkpoint_config(caches.checkpoint, config)).to(device)
    model.load_state_dict(torch.load(caches.checkpoint, map_location=device, weights_only=True))
    model.eval()
    auxiliary = AuxiliaryAccumulator(config.n_origin_classes, config.n_jet_classes) if need_auxiliary else None

    total = len(raw["y"])
    frozen_writer = graph_writer = None
    feature_names = feature_groups = None
    try:
        for batch in loader:
            output = frozen_parallel_outputs(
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
                        dtype=caches.dtype(graph=True)), threaded)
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
