#!/usr/bin/env python3
"""Train Cartesian tabular-DNN replicates for frozen Parallel features on B."""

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
    FEATURE_RECIPES, load_study_config, write_experiment_manifest)
from src.parallel_refine.downstream import (
    TabularDNN, create_tabular_loader, fit_normalization,
    save_dnn_description, tabular_batch_inputs)
from src.parallel_refine.refiner_training import (
    DNN_LAST_CHECKPOINT, prepare_refiner_output, train_refiner)
from src.refiner_names import canonical_refiner_name
from src.training import choose_device


def _train_one(study, run, recipe, downstream_seed, *, skip_complete):
    config = study.refiners["dnn"]
    output = study.refiner_directory(run, recipe, downstream_seed)
    if not prepare_refiner_output(output, DNN_LAST_CHECKPOINT, skip_complete=skip_complete):
        return

    train_cache = load_frozen_cache(study, run, "b_train")
    val_cache = load_frozen_cache(study, run, "b_val")
    columns = train_cache.recipe_columns(recipe)
    if not np.array_equal(columns, val_cache.recipe_columns(recipe)):
        raise ValueError("B-train/B-val feature schema mismatch")
    mean, std = fit_normalization(train_cache, columns)
    np.savez(output / "normalization.npz", mean=mean, std=std)
    save_dnn_description(
        output / "model.json", recipe=recipe, columns=columns,
        feature_names=train_cache.recipe_names(recipe), config=config)

    device = choose_device(config)
    seed_everything(
        downstream_seed, [device.index] if device.type == "cuda" else ())
    train_loader = create_tabular_loader(
        train_cache, columns, batch_size=config["batch_size"], shuffle=True,
        num_workers=config.get("num_workers", 0), seed=downstream_seed)
    val_loader = create_tabular_loader(
        val_cache, columns, batch_size=config["batch_size"], shuffle=False,
        num_workers=config.get("num_workers", 0), seed=downstream_seed + 1000)
    model = TabularDNN(
        len(columns), config["hidden_dims"], config["dropout"], mean, std).to(device)
    train_refiner(
        study, run, recipe, downstream_seed, model=model, config=config, device=device,
        training=(train_loader, train_cache), validation=(val_loader, val_cache),
        batch_inputs=tabular_batch_inputs)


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
    if study.data["sizes"]["b_train"] == 0:
        raise ValueError(
            "cannot train a DNN for a Transformer-only configuration with "
            "b_train=0")
    print(f"experiment_manifest={write_experiment_manifest(study)}")
    enabled = [recipe for recipe in study.refiners["recipes"] if recipe in FEATURE_RECIPES]
    recipes = args.recipe or enabled
    unknown = set(recipes) - set(enabled)
    if unknown:
        raise ValueError(f"tabular recipe(s) not enabled by config: {sorted(unknown)}")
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
