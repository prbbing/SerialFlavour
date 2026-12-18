"""Check refiner inputs, model architecture, and learning-rate scheduling."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from src.models.downstream_refiners import (
    GraphDNNRefiner, create_graph_loader, graph_batch_inputs, resolve_graph_config)
from src.models.lr_scheduler import (
    create_lr_scheduler, resolve_lr_scheduler, step_lr_scheduler)
from src.pipeline.experiment_config import (
    DEFAULT_EXPERIMENT_CONFIG, FEATURE_RECIPES, load_study_config)
from src.pipeline.feature_cache import FrozenFeatureCache, build_feature_table


PAPER_RECIPES = ("DNN-embed", "DNN-origin", "DNN-pair", "DNN-ori-pair", "DNN-graph")


def test_paper_refiner_features_and_graph_architecture():
    embeddings = torch.ones(1, 2, 48)
    table = build_feature_table({
        "track_mask": torch.ones(1, 2, dtype=torch.bool),
        "flavour_probs": torch.full((1, 3), 1 / 3),
        "track_embedding": embeddings,
        "pool_attention": torch.full((1, 2, 1), 0.5),
        "pooled_embedding": embeddings.mean(dim=1),
        "origin_probs": torch.full((1, 2, 8), 1 / 8),
        "pair_probs": torch.full((1, 2, 2), 0.5),
    })
    cache = FrozenFeatureCache(
        directory=None, features=table.values.numpy(), labels=np.array([0]),
        source_index=np.array([10]), event_number=np.array([1]),
        manifest={"feature_names": table.names, "groups": table.groups},
    )
    pooled = [f"pooled_{index}" for index in range(48)]
    origin = [f"origin_attention_{index}" for index in range(8)]
    pair = [f"pair_weighted_embedding_{index}" for index in range(48)]
    statistics = ["pair_match_mean", "pair_match_max", "pair_match_sum"]
    assert list(FEATURE_RECIPES) == list(PAPER_RECIPES)
    assert cache.recipe_names("DNN-embed") == pooled
    assert cache.recipe_names("DNN-origin") == pooled + origin
    assert cache.recipe_names("DNN-pair") == pooled + pair + statistics
    assert cache.recipe_names("DNN-ori-pair") == pooled + origin + pair + statistics
    assert cache.recipe_names("DNN-graph") == pooled + origin + statistics

    study = load_study_config(DEFAULT_EXPERIMENT_CONFIG)
    assert tuple(study.refiners["recipes"]) == PAPER_RECIPES
    graph = SimpleNamespace(
        track_embedding=embeddings.numpy(), track_mask=np.ones((1, 2), dtype=bool),
        pair_probs=np.full((1, 2, 2), 0.5, dtype=np.float32),
        labels=cache.labels, source_index=cache.source_index, event_number=cache.event_number,
    )
    graph_config = resolve_graph_config(study.refiners["graph"], graph)
    assert (graph_config["num_layers"], graph_config["hidden_dim"]) == (1, 48)
    columns = cache.recipe_columns("DNN-graph")
    width = len(columns)
    model = GraphDNNRefiner(width, 48, graph_config, np.zeros(width), np.ones(width))
    assert model.classifier[0].in_features == 107
    assert sum(parameter.numel() for parameter in model.parameters()) == 40_867

    loader = create_graph_loader(cache, graph, columns, batch_size=1,
                                 shuffle=False, num_workers=0, seed=1)
    inputs, labels = graph_batch_inputs(next(iter(loader)))
    torch.testing.assert_close(inputs[1], embeddings)
    assert labels.tolist() == [0]
    assert model(*inputs).shape == (1, 3)


def test_plateau_patience_floor_and_epoch_lr():
    parameter = torch.nn.Parameter(torch.ones(1))
    optimiser = torch.optim.AdamW([parameter], lr=1e-3)
    scheduler, _ = create_lr_scheduler(
        optimiser, {"patience": 4, "min_lr": 2.5e-4}, default_patience=4)
    rows = [step_lr_scheduler(optimiser, scheduler, 1.0) for _ in range(17)]
    assert [i + 1 for i, row in enumerate(rows) if row["lr_reduced"]] == [6, 11]
    assert rows[5] == {"lr": 1e-3, "lr_next": 5e-4, "lr_reduced": True}
    assert rows[6]["lr"] == 5e-4
    assert rows[-1]["lr_next"] == 2.5e-4


@pytest.mark.parametrize("options", [None, {"enabled": False}])
def test_fixed_lr_compatibility(options):
    optimiser = torch.optim.AdamW([torch.nn.Parameter(torch.ones(1))], lr=1e-3)
    scheduler, config = create_lr_scheduler(optimiser, options, default_patience=4)
    assert scheduler is None and config["enabled"] is False
    for _ in range(20):
        assert step_lr_scheduler(optimiser, scheduler, 1.0) == {
            "lr": 1e-3, "lr_next": 1e-3, "lr_reduced": False}


def test_improvement_resets_scheduler_patience():
    optimiser = torch.optim.AdamW([torch.nn.Parameter(torch.ones(1))], lr=1e-3)
    scheduler, _ = create_lr_scheduler(optimiser, {"patience": 4}, default_patience=4)
    values = [1.0] * 5 + [0.8] * 6
    rows = [step_lr_scheduler(optimiser, scheduler, value) for value in values]
    assert [i + 1 for i, row in enumerate(rows) if row["lr_reduced"]] == [11]


@pytest.mark.parametrize("options", [
    {"patience": -1}, {"patience": True}, {"factor": 1}, {"factor": float("nan")},
    {"min_lr": 0.01}, {"threshold": -1}, {"enabled": "false"},
    {"type": "cosine"}, {"monitor": "y_test"}, {"cooldown": 0.5},
])
def test_invalid_scheduler_is_rejected(options):
    with pytest.raises(ValueError, match="lr_scheduler"):
        resolve_lr_scheduler(options, initial_lr=1e-3, default_patience=4)
