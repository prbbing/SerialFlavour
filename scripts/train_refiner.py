#!/usr/bin/env python3
"""Train the configured refiners on frozen Transformer features."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from src.config import seed_everything
from src.parallel_refine.cache import load_frozen_cache
from src.parallel_refine.config import GRAPH_RECIPE, load_study_config, write_experiment_manifest
from src.parallel_refine.downstream import (
    TabularDNN, create_tabular_loader, fit_normalization,
    save_dnn_description, tabular_batch_inputs)
from src.parallel_refine.graph_cache import load_graph_cache
from src.parallel_refine.graph_refiner import (
    GraphDNNRefiner, create_graph_loader, graph_batch_inputs,
    resolve_graph_config, save_graph_description)
from src.parallel_refine.refiner_training import (
    DNN_LAST_CHECKPOINT, GRAPH_LAST_CHECKPOINT, prepare_refiner_output, train_refiner)
from src.training import choose_device


def _train_one(study, run, recipe, downstream_seed, *, skip_complete):
    is_graph = recipe == GRAPH_RECIPE
    config = study.refiners["graph" if is_graph else "dnn"]
    marker = GRAPH_LAST_CHECKPOINT if is_graph else DNN_LAST_CHECKPOINT
    output = study.refiner_directory(run, recipe, downstream_seed)
    if not prepare_refiner_output(output, marker, skip_complete=skip_complete):
        return

    train_cache = load_frozen_cache(study, run, "b_train")
    val_cache = load_frozen_cache(study, run, "b_val")
    columns = train_cache.recipe_columns(recipe)
    names = train_cache.recipe_names(recipe)
    if not np.array_equal(columns, val_cache.recipe_columns(recipe)) or names != val_cache.recipe_names(recipe):
        raise ValueError(f"{recipe}: B-train/B-val feature schema mismatch")
    mean, std = fit_normalization(train_cache, columns)
    np.savez(output / "normalization.npz", mean=mean, std=std)

    graph_metadata = None
    if is_graph:
        train_graph = load_graph_cache(study, run, "b_train")
        val_graph = load_graph_cache(study, run, "b_val")
        node_dim = int(train_graph.track_embedding.shape[-1])
        if node_dim != val_graph.track_embedding.shape[-1]:
            raise ValueError("B-train/B-val graph embedding dimension mismatch")
        graph_metadata = {
            "requested_config": config,
            "graph_train_cache": train_graph.manifest,
            "graph_validation_cache": val_graph.manifest,
        }
        config = resolve_graph_config(config, train_graph)
        save_graph_description(
            output / "model.json", recipe=recipe, context_columns=columns,
            context_names=names, node_dim=node_dim, graph_config=config)
        make_loader, batch_inputs = create_graph_loader, graph_batch_inputs
        train_inputs = (train_cache, train_graph, columns)
        val_inputs = (val_cache, val_graph, columns)
        make_model, model_args = GraphDNNRefiner, (len(columns), node_dim, config, mean, std)
    else:
        save_dnn_description(
            output / "model.json", recipe=recipe, columns=columns,
            feature_names=names, config=config)
        make_loader, batch_inputs = create_tabular_loader, tabular_batch_inputs
        train_inputs, val_inputs = (train_cache, columns), (val_cache, columns)
        make_model = TabularDNN
        model_args = (len(columns), config["hidden_dims"], config["dropout"], mean, std)

    device = choose_device(config)
    seed_everything(downstream_seed, [device.index] if device.type == "cuda" else ())
    loader_options = {"batch_size": config["batch_size"], "num_workers": config.get("num_workers", 0)}
    train_loader = make_loader(*train_inputs, shuffle=True, seed=downstream_seed, **loader_options)
    val_loader = make_loader(*val_inputs, shuffle=False, seed=downstream_seed + 1000, **loader_options)
    model = make_model(*model_args).to(device)
    train_refiner(
        study, run, recipe, downstream_seed, model=model, config=config, device=device,
        training=(train_loader, train_cache), validation=(val_loader, val_cache),
        batch_inputs=batch_inputs, graph_metadata=graph_metadata)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", type=int, action="append")
    parser.add_argument("--downstream-seed", type=int, action="append")
    parser.add_argument("--recipe", action="append", help="Select a configured refiner. Repeat as needed.")
    parser.add_argument("--skip-complete", action="store_true")
    args = parser.parse_args(argv)
    study = load_study_config(args.config)
    if study.data["sizes"]["b_train"] == 0:
        parser.error("refiner training requires b_train > 0")
    enabled = study.refiners["recipes"]
    recipes = args.recipe or enabled
    unknown = set(recipes) - set(enabled)
    if unknown:
        parser.error(f"recipe(s) not enabled by config: {sorted(unknown)}")
    if len(set(recipes)) != len(recipes):
        parser.error("--recipe must select distinct recipes")
    runs = study.selected_seeds(args.seed)
    downstream_seeds = study.selected_downstream_seeds(args.downstream_seed)
    print(f"experiment_manifest={write_experiment_manifest(study)}")
    for run in runs:
        for recipe in recipes:
            for downstream_seed in downstream_seeds:
                _train_one(study, run, recipe, downstream_seed, skip_complete=args.skip_complete)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
