#!/usr/bin/env python3
"""Train Cartesian graph-DNN refiners on B."""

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
from src.parallel_refine.config import (
    GRAPH_RECIPES, graph_context_recipe, load_study_config,
    write_experiment_manifest)
from src.parallel_refine.downstream import fit_normalization
from src.parallel_refine.graph_cache import load_graph_cache
from src.parallel_refine.graph_refiner import (
    GraphDNNRefiner, create_graph_loader, graph_batch_inputs, graph_node_values,
    resolve_graph_config, save_graph_description)
from src.parallel_refine.refiner_training import (
    GRAPH_LAST_CHECKPOINT, prepare_refiner_output, train_refiner)
from src.refiner_names import canonical_refiner_name
from src.training import choose_device


def _train_one(study, run, recipe, downstream_seed, *, skip_complete):
    requested_config = study.refiners["graph"]
    output = study.refiner_directory(run, recipe, downstream_seed)
    if not prepare_refiner_output(output, GRAPH_LAST_CHECKPOINT, skip_complete=skip_complete):
        return

    train_table = load_frozen_cache(study, run, "b_train")
    val_table = load_frozen_cache(study, run, "b_val")
    train_graph = load_graph_cache(study, run, "b_train")
    val_graph = load_graph_cache(study, run, "b_val")
    config = resolve_graph_config(requested_config, train_graph, recipe=recipe)
    if train_graph.track_embedding.shape[-1] != val_graph.track_embedding.shape[-1]:
        raise ValueError("B-train/B-val graph embedding dimension mismatch")
    context_recipe = graph_context_recipe(recipe)
    context_columns = train_table.recipe_columns(context_recipe)
    if not np.array_equal(context_columns, val_table.recipe_columns(context_recipe)):
        raise ValueError("B-train/B-val graph context schema mismatch")
    mean, std = fit_normalization(train_table, context_columns)
    np.savez(output / "normalization.npz", mean=mean, std=std)
    node_dim = graph_node_values(train_graph, recipe, 0).shape[-1]
    save_graph_description(
        output / "model.json", recipe=recipe, context_columns=context_columns,
        context_names=train_table.recipe_names(context_recipe), node_dim=node_dim,
        graph_config=config)

    device = choose_device(config)
    seed_everything(
        downstream_seed, [device.index] if device.type == "cuda" else ())
    train_loader = create_graph_loader(
        train_table, train_graph, context_columns, recipe,
        batch_size=config["batch_size"], shuffle=True,
        num_workers=config.get("num_workers", 0), seed=downstream_seed)
    val_loader = create_graph_loader(
        val_table, val_graph, context_columns, recipe,
        batch_size=config["batch_size"], shuffle=False,
        num_workers=config.get("num_workers", 0), seed=downstream_seed + 1000)
    model = GraphDNNRefiner(
        len(context_columns), node_dim, config, mean, std).to(device)
    train_refiner(
        study, run, recipe, downstream_seed, model=model, config=config, device=device,
        training=(train_loader, train_table), validation=(val_loader, val_table),
        batch_inputs=graph_batch_inputs, graph_metadata={
            "requested_config": requested_config,
            "graph_train_cache": train_graph.manifest,
            "graph_validation_cache": val_graph.manifest,
        })


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", type=int, action="append")
    parser.add_argument(
        "--downstream-seed", type=int, action="append",
        help="Train only this refiner initialization seed; repeat as needed.")
    parser.add_argument("--recipe", type=canonical_refiner_name, action="append")
    parser.add_argument("--skip-complete", action="store_true")
    args = parser.parse_args(argv)
    study = load_study_config(args.config)
    print(f"experiment_manifest={write_experiment_manifest(study)}")
    recipes = args.recipe or [recipe for recipe in study.refiners["recipes"]
                              if recipe in GRAPH_RECIPES]
    unknown = set(recipes) - set(GRAPH_RECIPES)
    if unknown:
        raise ValueError(f"graph recipe(s) required, got: {sorted(unknown)}")
    downstream_seeds = study.selected_downstream_seeds(args.downstream_seed)
    for run in study.selected_seeds(args.seed):
        for recipe in recipes:
            for downstream_seed in downstream_seeds:
                _train_one(
                    study, run, recipe, downstream_seed,
                    skip_complete=args.skip_complete)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
