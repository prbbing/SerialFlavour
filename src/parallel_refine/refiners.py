"""Model descriptions, checkpoints and loaders shared by training and evaluation."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import json

import numpy as np
import torch

from src.parallel_refine.config import GRAPH_RECIPE
from src.parallel_refine.downstream import TabularDNN, create_tabular_loader, tabular_batch_inputs
from src.parallel_refine.graph_refiner import GraphDNNRefiner, create_graph_loader, graph_batch_inputs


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

    def create_loader(self, table, columns, graph=None, **options):
        if self.is_graph:
            return create_graph_loader(table, graph, columns, **options)
        return create_tabular_loader(table, columns, **options)

    def describe(self, recipe, columns, names, config, graph):
        description = {
            "model_type": self.model_name if self.is_graph else "tabular_dnn",
            "recipe": recipe,
            self.columns_key: np.asarray(columns, dtype=np.int64).tolist(),
            self.feature_names_key: list(names),
            "n_classes": 3,
        }
        if self.is_graph:
            description["node_dim"] = int(graph.track_embedding.shape[-1])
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
    return GRAPH if recipe == GRAPH_RECIPE else TABULAR
