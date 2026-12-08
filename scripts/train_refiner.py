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
from src.io import write_json_atomic
from src.parallel_refine.config import load_study_config, write_experiment_manifest
from src.parallel_refine.downstream import fit_normalization
from src.parallel_refine.feature_cache import FeatureCaches
from src.parallel_refine.graph_refiner import resolve_graph_config
from src.parallel_refine.refiners import refiner_type
from src.parallel_refine.refiner_training import prepare_refiner_output, train_refiner
from src.training import choose_device


def _train_one(study, run, recipe, downstream_seed, *, skip_complete):
    refiner = refiner_type(recipe)
    config = study.refiners[refiner.config_key]
    output = study.refiner_directory(run, recipe, downstream_seed)
    if not prepare_refiner_output(output, refiner.last_checkpoint, skip_complete=skip_complete):
        return

    caches = FeatureCaches(study, run)
    train_cache, val_cache = (caches.frozen(split) for split in ("b_train", "b_val"))
    columns = train_cache.recipe_columns(recipe)
    names = train_cache.recipe_names(recipe)
    if not np.array_equal(columns, val_cache.recipe_columns(recipe)) or names != val_cache.recipe_names(recipe):
        raise ValueError(f"{recipe}: B-train/B-val feature schema mismatch")
    mean, std = fit_normalization(train_cache, columns)
    np.savez(output / "normalization.npz", mean=mean, std=std)

    train_graph = val_graph = graph_metadata = None
    if refiner.is_graph:
        train_graph, val_graph = (caches.graph(split) for split in ("b_train", "b_val"))
        if train_graph.track_embedding.shape[-1] != val_graph.track_embedding.shape[-1]:
            raise ValueError("B-train/B-val graph embedding dimension mismatch")
        graph_metadata = {
            "requested_config": config,
            "graph_train_cache": train_graph.manifest,
            "graph_validation_cache": val_graph.manifest,
        }
        config = resolve_graph_config(config, train_graph)
    description = refiner.describe(recipe, columns, names, config, train_graph)
    write_json_atomic(output / "model.json", description)

    device = choose_device(config)
    seed_everything(downstream_seed, [device.index] if device.type == "cuda" else ())
    options = {"batch_size": config["batch_size"], "num_workers": config.get("num_workers", 0)}
    train_loader = refiner.create_loader(
        train_cache, columns, train_graph, shuffle=True, seed=downstream_seed, **options)
    val_loader = refiner.create_loader(
        val_cache, columns, val_graph, shuffle=False, seed=downstream_seed + 1000, **options)
    model = refiner.build(description, mean, std).to(device)
    train_refiner(
        study, run, recipe, downstream_seed, model=model, config=config, device=device,
        training=(train_loader, train_cache), validation=(val_loader, val_cache),
        batch_inputs=refiner.batch_inputs, graph_metadata=graph_metadata)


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
