"""Tabular and graph refiner models, data loaders, and checkpoint loading."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import json

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from src.models.extra_refiners import node_values
from src.pipeline.experiment_config import GRAPH_RECIPES, dataloader_generator, seed_dataloader_worker
from src.pipeline.feature_cache import FrozenFeatureCache, GraphFeatureCache


def _create_loader(dataset, *, batch_size, shuffle, num_workers, seed):
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers,
        persistent_workers=num_workers > 0, pin_memory=torch.cuda.is_available(),
        generator=dataloader_generator(seed), worker_init_fn=seed_dataloader_worker)


def fit_normalization(
        cache: FrozenFeatureCache, columns: np.ndarray,
        *, chunk_size: int = 65536) -> tuple[np.ndarray, np.ndarray]:
    total = np.zeros(len(columns), dtype=np.float64)
    square = np.zeros(len(columns), dtype=np.float64)
    count = 0
    for start in range(0, len(cache.labels), chunk_size):
        stop = min(start + chunk_size, len(cache.labels))
        values = np.asarray(cache.features[start:stop, columns], dtype=np.float64)
        if not np.isfinite(values).all():
            raise FloatingPointError("non-finite cached feature encountered")
        total += values.sum(axis=0)
        square += np.square(values).sum(axis=0)
        count += len(values)
    mean = total / max(count, 1)
    variance = np.maximum(square / max(count, 1) - np.square(mean), 0.0)
    std = np.sqrt(variance)
    std = np.where(std > 1e-8, std, 1.0)
    return mean.astype(np.float32), std.astype(np.float32)


def build_refiner_classifier(input_dim, hidden_dims, dropout, n_classes):
    layers = []
    current = input_dim
    for width in hidden_dims:
        layers.extend([nn.Linear(current, int(width)), nn.ReLU(), nn.Dropout(dropout)])
        current = int(width)
    layers.append(nn.Linear(current, n_classes))
    return nn.Sequential(*layers)


class CachedTabularDataset(Dataset):
    def __init__(self, cache: FrozenFeatureCache, columns: np.ndarray):
        # Materialise the selected columns once so each __getitem__ returns a
        # view instead of gathering columns from the (possibly mmap-backed)
        # table on every sample.  The selected block is at most a few tens of
        # megabytes for the configured B splits.
        self.columns = np.asarray(columns, dtype=np.int64)
        self.values = np.ascontiguousarray(
            np.asarray(cache.features)[:, self.columns], dtype=np.float32)
        self.labels = np.asarray(cache.labels, dtype=np.int64)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return (torch.from_numpy(self.values[index]),
                torch.tensor(int(self.labels[index]), dtype=torch.long))


def create_tabular_loader(
        cache, columns, *, batch_size, shuffle, num_workers, seed):
    return _create_loader(
        CachedTabularDataset(cache, columns), batch_size=batch_size, shuffle=shuffle,
        num_workers=num_workers, seed=seed)


def tabular_batch_inputs(batch):
    if isinstance(batch, dict):
        return (batch["values"],), batch["y"]
    values, target = batch
    return (values,), target


class TabularDNN(nn.Module):
    def __init__(
            self, input_dim: int, hidden_dims, dropout: float,
            mean, std, n_classes: int = 3):
        super().__init__()
        self.register_buffer("mean", torch.as_tensor(mean, dtype=torch.float32))
        self.register_buffer("std", torch.as_tensor(std, dtype=torch.float32))
        self.classifier = build_refiner_classifier(input_dim, hidden_dims, dropout, n_classes)

    def forward(self, values):
        return self.classifier((values - self.mean) / self.std)


def assert_cache_alignment(table: FrozenFeatureCache, graph: GraphFeatureCache):
    """Reject a graph/table pairing unless jet identity and labels agree."""
    if not np.array_equal(table.source_index, graph.source_index):
        raise ValueError("structured and graph cache source_index mismatch")
    if not np.array_equal(table.labels, graph.labels):
        raise ValueError("structured and graph cache labels mismatch")
    if not np.array_equal(table.event_number, graph.event_number):
        raise ValueError("structured and graph cache event_number mismatch")


def resolve_graph_config(graph_config, graph: GraphFeatureCache):
    """Resolve the graph output width against the frozen Transformer."""
    resolved = dict(graph_config)
    if resolved["output_dim"] == "track_embedding_dim":
        resolved["output_dim"] = int(graph.track_embedding.shape[-1])
    return resolved


class CachedGraphDataset(Dataset):
    def __init__(self, table, graph, context_columns, recipe=None):
        self.nodes = node_values(graph, recipe)
        assert_cache_alignment(table, graph)
        self.graph = graph
        # Small per-jet fields are materialised once so each sample only reads
        # the two large arrays (pair_probs, track_embedding) from
        # the mmap-backed cache.  The context block is a few tens of megabytes
        # and track_mask is one byte per track.
        self.context = np.ascontiguousarray(
            np.asarray(table.features)[:, np.asarray(context_columns, dtype=np.int64)],
            dtype=np.float32)
        self.track_mask = np.array(graph.track_mask, dtype=np.bool_, copy=True)
        self.labels = np.asarray(table.labels, dtype=np.int64)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return {
            "context": torch.from_numpy(self.context[index]),
            "pair_probs": torch.from_numpy(np.array(
                self.graph.pair_probs[index], dtype=np.float32, copy=True)),
            "track_mask": torch.from_numpy(self.track_mask[index]),
            "node_values": torch.from_numpy(np.array(
                self.nodes[index], dtype=np.float32, copy=True)),
            "y": torch.tensor(int(self.labels[index]), dtype=torch.long),
        }


def create_graph_loader(table, graph, context_columns, *, recipe=None, batch_size,
                        shuffle, num_workers, seed):
    return _create_loader(
        CachedGraphDataset(table, graph, context_columns, recipe), batch_size=batch_size,
        shuffle=shuffle, num_workers=num_workers, seed=seed)


def graph_batch_inputs(batch):
    return (batch["context"], batch["node_values"], batch["pair_probs"], batch["track_mask"]), batch["y"]


class WeightedPairMessageLayer(nn.Module):
    """Directed, scalar-edge message passing without a B×K×K×H tensor."""

    def __init__(self, hidden_dim: int, dropout: float):
        super().__init__()
        self.update = nn.Sequential(
            nn.Linear(3 * hidden_dim, hidden_dim), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(hidden_dim, hidden_dim))
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, values, adjacency, mask):
        # A[i,j] is the frozen probability that i and j are a matching pair.
        out_degree = adjacency.sum(-1, keepdim=True).clamp_min(1e-6)
        in_degree = adjacency.sum(-2, keepdim=True).clamp_min(1e-6)
        normalized = adjacency / torch.sqrt(out_degree * in_degree)
        outgoing = torch.bmm(normalized, values)
        incoming = torch.bmm(normalized.transpose(1, 2), values)
        update = self.update(torch.cat([values, outgoing, incoming], dim=-1))
        result = self.norm(values + update)
        return result * mask.unsqueeze(-1).to(result.dtype)


class PairGraphEncoder(nn.Module):
    """Encode graph-recipe node inputs and weighted pair topology."""

    def __init__(self, node_dim: int, hidden_dim: int, num_layers: int,
                 output_dim: int, dropout: float):
        super().__init__()
        self.node_projection = nn.Sequential(
            nn.Linear(node_dim, hidden_dim), nn.ReLU(), nn.LayerNorm(hidden_dim))
        self.layers = nn.ModuleList(
            WeightedPairMessageLayer(hidden_dim, dropout) for _ in range(num_layers))
        self.readout = nn.Sequential(
            nn.Linear(2 * hidden_dim, output_dim), nn.ReLU(), nn.LayerNorm(output_dim))

    def forward(self, node_values, pair_probs, track_mask):
        mask = track_mask.bool()
        tracks = mask.shape[1]
        eye = torch.eye(tracks, dtype=torch.bool, device=mask.device).unsqueeze(0)
        valid_pair = mask.unsqueeze(2) & mask.unsqueeze(1) & ~eye
        adjacency = pair_probs.float() * valid_pair.to(pair_probs.dtype)
        values = self.node_projection(node_values.float())
        values = values * mask.unsqueeze(-1).to(values.dtype)
        for layer in self.layers:
            values = layer(values, adjacency, mask)
        count = mask.sum(1, keepdim=True).clamp_min(1).to(values.dtype)
        mean = values.sum(1) / count
        maximum = values.masked_fill(~mask.unsqueeze(-1), float("-inf")).max(1).values
        maximum = torch.where(torch.isfinite(maximum), maximum, torch.zeros_like(maximum))
        return self.readout(torch.cat([mean, maximum], dim=-1))


class GraphDNNRefiner(nn.Module):
    """Combine pooled context with a graph built from frozen pair predictions."""

    def __init__(self, context_dim, node_dim, graph_config, mean, std,
                 n_classes: int = 3):
        super().__init__()
        self.register_buffer("mean", torch.as_tensor(mean, dtype=torch.float32))
        self.register_buffer("std", torch.as_tensor(std, dtype=torch.float32))
        self.encoder = PairGraphEncoder(
            node_dim, graph_config["hidden_dim"], graph_config["num_layers"],
            graph_config["output_dim"], graph_config["dropout"])
        self.classifier = build_refiner_classifier(
            context_dim + graph_config["output_dim"], graph_config["hidden_dims"],
            graph_config["dropout"], n_classes)

    def forward(self, context, node_values, pair_probs, track_mask):
        graph = self.encoder(node_values, pair_probs, track_mask)
        context = (context - self.mean) / self.std
        return self.classifier(torch.cat([context, graph], dim=-1))


@dataclass(frozen=True)
class RefinerType:
    config_key: str
    model_name: str
    evaluation_name: str
    best_checkpoint: str
    last_checkpoint: str
    columns_key: str
    feature_names_key: str
    batch_inputs: Callable

    @property
    def is_graph(self):
        return self.config_key == "graph"

    def create_loader(self, table, columns, graph=None, *, recipe=None, **options):
        if self.is_graph:
            return create_graph_loader(table, graph, columns, recipe=recipe, **options)
        return create_tabular_loader(table, columns, **options)

    def training_arrays(self, table, columns, graph, recipe):
        """Expose aligned fields without materializing the large graph arrays."""
        if self.is_graph:
            data = CachedGraphDataset(table, graph, columns, recipe)
            return {"context": data.context, "node_values": data.nodes,
                    "pair_probs": data.graph.pair_probs, "track_mask": data.track_mask,
                    "y": data.labels}
        data = CachedTabularDataset(table, columns)
        return {"values": data.values, "y": data.labels}

    def describe(self, recipe, columns, names, config, graph):
        description = {
            "model_type": self.model_name if self.is_graph else "tabular_dnn",
            "recipe": recipe,
            self.columns_key: np.asarray(columns, dtype=np.int64).tolist(),
            self.feature_names_key: list(names),
            "n_classes": 3,
        }
        if self.is_graph:
            description["node_dim"] = int(node_values(graph, recipe).shape[-1])
            description["graph_config"] = config
        else:
            description.update(
                input_dim=len(columns), hidden_dims=list(config["hidden_dims"]),
                dropout=float(config["dropout"]))
        return description

    def build(self, description, mean, std):
        if self.is_graph:
            return GraphDNNRefiner(
                len(description[self.columns_key]), description["node_dim"],
                description["graph_config"], mean, std, description["n_classes"])
        return TabularDNN(
            description["input_dim"], description["hidden_dims"], description["dropout"],
            mean, std, description["n_classes"])

    def load(self, directory, device):
        checkpoint = directory / self.best_checkpoint
        if not checkpoint.is_file():
            raise FileNotFoundError(f"missing locked {self.config_key} checkpoint: {checkpoint}")
        description = json.loads((directory / "model.json").read_text(encoding="utf-8"))
        with np.load(directory / "normalization.npz", allow_pickle=False) as normalization:
            model = self.build(description, normalization["mean"], normalization["std"]).to(device)
        model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
        model.eval()
        return model, description


TABULAR = RefinerType(
    config_key="dnn", model_name="dnn", evaluation_name="dnn", best_checkpoint="best_dnn.pt",
    last_checkpoint="last_dnn.pt", columns_key="columns", feature_names_key="feature_names",
    batch_inputs=tabular_batch_inputs)
GRAPH = RefinerType(
    config_key="graph", model_name="graph_dnn_refiner", evaluation_name="graph_dnn",
    best_checkpoint="best_graph_refiner.pt", last_checkpoint="last_graph_refiner.pt",
    columns_key="context_columns", feature_names_key="context_feature_names",
    batch_inputs=graph_batch_inputs)


def refiner_type(recipe):
    return GRAPH if recipe in GRAPH_RECIPES else TABULAR
