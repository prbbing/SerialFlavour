#!/usr/bin/env python3
"""Evaluate locked Parallel and DNN predictions on cached Y."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from src.parallel_refine.cache import load_frozen_cache
from src.refiner_names import canonical_refiner_name
from src.parallel_refine.config import (
    GRAPH_RECIPES, graph_context_recipe, load_study_config,
    write_experiment_manifest, write_json_atomic)
from src.parallel_refine.downstream import create_tabular_loader, load_dnn, tabular_batch_inputs
from src.parallel_refine.graph_cache import load_graph_cache
from src.parallel_refine.graph_refiner import (
    create_graph_loader, graph_batch_inputs, load_graph_refiner)
from src.parallel_refine.metrics import write_prediction_result
from src.parallel_refine.plotting import (
    comparison_curves, plot_jet_evaluation, plot_rejection_comparison,
    write_dnn_seed_mean, write_parallel_seed_mean)
from src.parallel_refine.rejection_scan import build_scan
from src.training import choose_device


def _parallel_probabilities(cache):
    names = cache.manifest["feature_names"]
    columns = [names.index(f"jet_prob_{name}") for name in ("b", "c", "light")]
    return np.asarray(cache.features[:, columns], dtype=np.float32)


@torch.no_grad()
def _probability_table(models, loader, device, batch_inputs):
    """Score every downstream seed in one pass over the cached Y split."""
    collected = [[] for _ in models]
    for batch in loader:
        inputs, _ = batch_inputs(batch)
        inputs = tuple(value.to(device) for value in inputs)
        for model, parts in zip(models, collected, strict=True):
            parts.append(torch.softmax(model(*inputs), dim=-1).cpu())
    return [torch.cat(parts).numpy() for parts in collected]


def _write_manifest(path, *, study, run, recipe, downstream_seed, model, cache,
                    result, checkpoint, graph_cache=None):
    payload = {
        "evaluation_version": "parallel_refine_y_v1",
        "study_name": study.study_name,
        "experiment_config": str(study.path),
        "experiment_config_sha256": study.source_sha256,
        "experiment_markers": study.experiment_markers,
        "parallel_seed": run.seed,
        "downstream_seed": downstream_seed,
        "parallel_output_name": run.output_name,
        "parallel_checkpoint": str(study.checkpoint(run).resolve()),
        "downstream_model": model,
        "downstream_checkpoint": None if checkpoint is None else str(checkpoint.resolve()),
        "recipe": recipe,
        "split": "y_test",
        "feature_cache": cache.manifest,
        "result": result,
    }
    if graph_cache is not None:
        payload["graph_cache"] = graph_cache.manifest
    write_json_atomic(path, payload)


def _evaluate_parallel(study, run, cache, probabilities, prediction_data):
    from src.parallel_refine.auxiliary_evaluation import evaluate_parallel_auxiliary

    directory = study.parallel_evaluation_directory(run)
    auxiliary = evaluate_parallel_auxiliary(
        study, run, cache, directory, choose_device(study.parallel.get("training", {})))
    result = write_prediction_result(
        directory, model_name="parallel", split="y_test", probabilities=probabilities,
        metadata={"parallel_seed": run.seed}, auxiliary_metrics=auxiliary, **prediction_data)
    plot_jet_evaluation(prediction_data["y"], probabilities, directory)
    _write_manifest(
        directory / "evaluation_manifest.json", study=study, run=run,
        recipe=None, downstream_seed=None, model="parallel", cache=cache,
        result=result, checkpoint=study.checkpoint(run))
    write_json_atomic(directory / "rejection_scan.json", build_scan(directory))


def _evaluate_recipe(study, run, recipe, seeds, cache, parallel_probabilities, prediction_data):
    if recipe in GRAPH_RECIPES:
        kind = "graph_dnn"
        config = study.refiners["graph"]
        columns = cache.recipe_columns(graph_context_recipe(recipe))
        graph = load_graph_cache(study, run, "y_test")
        make_loader, loader_args = create_graph_loader, (cache, graph, columns, recipe)
        load_model, batch_inputs = load_graph_refiner, graph_batch_inputs
        checkpoint_name, column_key = "best_graph_refiner.pt", "context_columns"
    else:
        kind = "dnn"
        config = study.refiners["dnn"]
        columns = cache.recipe_columns(recipe)
        graph = None
        make_loader, loader_args = create_tabular_loader, (cache, columns)
        load_model, batch_inputs = load_dnn, tabular_batch_inputs
        checkpoint_name, column_key = "best_dnn.pt", "columns"

    device = choose_device(config)
    directories, checkpoints, models = [], [], []
    for seed in seeds:
        model_directory = study.refiner_directory(run, recipe, seed)
        checkpoint = model_directory / checkpoint_name
        if not checkpoint.is_file():
            raise FileNotFoundError(f"missing locked {recipe} checkpoint: {checkpoint}")
        model, description = load_model(model_directory, device)
        if (canonical_refiner_name(description["recipe"]) != recipe
                or not np.array_equal(columns, np.asarray(description[column_key], dtype=np.int64))):
            raise ValueError(f"{recipe} model/cache feature schema mismatch")
        directories.append(study.evaluation_directory(run, recipe, seed))
        checkpoints.append(checkpoint)
        models.append(model)

    loader = make_loader(
        *loader_args, batch_size=config["batch_size"], shuffle=False,
        num_workers=config.get("num_workers", 0), seed=0)
    tables = _probability_table(models, loader, device, batch_inputs)
    curve_sets = []
    y = prediction_data["y"]
    for seed, directory, checkpoint, probabilities in zip(seeds, directories, checkpoints, tables, strict=True):
        result = write_prediction_result(
            directory, model_name=kind, split="y_test", probabilities=probabilities,
            metadata={"parallel_seed": run.seed, "dnn_seed": seed, "recipe": recipe},
            **prediction_data)
        plot_jet_evaluation(y, probabilities, directory)
        result["comparison_artifacts"] = plot_rejection_comparison(
            y, parallel_probabilities, probabilities, directory)
        curve_sets.append(comparison_curves(y, parallel_probabilities, probabilities))
        _write_manifest(
            directory / "evaluation_manifest.json", study=study, run=run,
            recipe=recipe, downstream_seed=seed, model=kind, cache=cache,
            result=result, checkpoint=checkpoint, graph_cache=graph)
    if set(seeds) == set(study.downstream_seeds):
        write_dnn_seed_mean(run, recipe, directories, curve_sets)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", type=int, action="append")
    parser.add_argument(
        "--downstream-seed", type=int, action="append",
        help="Evaluate only this refiner initialization seed; repeat as needed.")
    parser.add_argument("--recipe", type=canonical_refiner_name, action="append")
    parser.add_argument(
        "--model",
        choices=("parallel", "dnn", "parallel_dnn"),
        default="parallel_dnn")
    parser.add_argument(
        "--aggregate-parallel-seeds", action="store_true",
        help=("Only write the cross-Parallel-seed rejection aggregates. Run "
              "this once after all per-seed evaluations have completed."))
    args = parser.parse_args(argv)
    study = load_study_config(args.config)
    print(f"experiment_manifest={write_experiment_manifest(study)}")
    recipes = args.recipe or study.refiners["recipes"]
    unknown = set(recipes) - set(study.refiners["recipes"])
    if unknown:
        raise ValueError(f"recipe(s) not enabled by config: {sorted(unknown)}")
    if args.aggregate_parallel_seeds:
        if args.model == "parallel":
            parser.error("--aggregate-parallel-seeds requires a DNN model")
        if args.seed or args.downstream_seed:
            parser.error(
                "--aggregate-parallel-seeds cannot be combined with seed selection")
        write_parallel_seed_mean(study, recipes)
        return 0
    downstream_seeds = study.selected_downstream_seeds(args.downstream_seed)

    for run in study.selected_seeds(args.seed):
        cache = load_frozen_cache(study, run, "y_test")
        prediction_data = {
            "y": np.asarray(cache.labels),
            "source_index": np.asarray(cache.source_index),
            "event_number": np.asarray(cache.event_number),
        }
        parallel_probabilities = _parallel_probabilities(cache)
        if args.model in {"parallel", "parallel_dnn"}:
            _evaluate_parallel(study, run, cache, parallel_probabilities, prediction_data)
        if args.model in {"dnn", "parallel_dnn"}:
            for recipe in recipes:
                _evaluate_recipe(
                    study, run, recipe, downstream_seeds, cache, parallel_probabilities, prediction_data)
    # A per-seed process must not write this shared aggregate: the parallel
    # runners launch one such process per Parallel seed.  The runner invokes
    # --aggregate-parallel-seeds once after its wait barrier instead.
    if (args.model in {"dnn", "parallel_dnn"}
            and args.seed is None and args.downstream_seed is None):
        write_parallel_seed_mean(study, recipes)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
