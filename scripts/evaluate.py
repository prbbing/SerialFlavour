#!/usr/bin/env python3
"""Evaluate the upstream Transformer and downstream refiners on held-out jets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from src.pipeline.checkpoints import training_state
from src.pipeline.data import write_json_atomic
from src.evaluation.auxiliary_task_evaluation import read_auxiliary_statistics, write_auxiliary_evaluation
from src.pipeline.experiment_config import load_study_config, write_experiment_manifest
from src.pipeline.feature_cache import FeatureCaches, generate_frozen_and_graph_cache, sha256_file
from src.evaluation.jet_metrics import (
    build_upstream_rejection_scan, evaluate_jet_predictions, rejection_curves, write_prediction_result)
from src.evaluation.evaluation_plots import plot_jet_evaluation
from src.models.downstream_refiners import refiner_type
from src.evaluation.rejection_comparison import (
    comparison_curves, write_downstream_seed_mean, write_upstream_seed_mean, write_rejection_comparison)
from src.pipeline.training_support import choose_device


def _upstream_probabilities(cache):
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
        "study_name": study.study_name,
        "experiment_config": str(study.path),
        "experiment_config_sha256": study.source_sha256,
        "upstream_seed": run.seed,
        "downstream_seed": downstream_seed,
        "upstream_output_name": run.output_name,
        "upstream_checkpoint": str(study.checkpoint(run).resolve()),
        "downstream_model": model,
        "downstream_checkpoint": None if checkpoint is None else str(checkpoint.resolve()),
        "downstream_checkpoint_sha256": sha256_file(checkpoint) if checkpoint else None,
        "recipe": recipe,
        "split": "y_test",
        "feature_cache": cache.manifest,
        "result": result,
    }
    if graph_cache is not None:
        payload["graph_cache"] = graph_cache.manifest
    write_json_atomic(path, payload)


def _evaluate_upstream(caches, cache, probabilities, prediction_data, evaluation, statistics):
    study, run = caches.study, caches.run
    directory = study.upstream_evaluation_directory(run)
    auxiliary = write_auxiliary_evaluation(caches, cache, statistics, directory)
    result = write_prediction_result(
        directory, model_name="upstream", split="y_test", probabilities=probabilities,
        metrics=evaluation.metrics, metadata={"upstream_seed": run.seed},
        auxiliary_metrics=auxiliary, **prediction_data)
    plot_jet_evaluation(prediction_data["y"], probabilities, evaluation, directory)
    _write_manifest(
        directory / "evaluation_manifest.json", study=study, run=run,
        recipe=None, downstream_seed=None, model=None, cache=cache,
        result=result, checkpoint=None)
    write_json_atomic(directory / "rejection_scan.json",
                      build_upstream_rejection_scan(directory, curves=evaluation.rejection))


def _evaluate_recipe(caches, recipe, seeds, cache, upstream_curves, prediction_data):
    study, run = caches.study, caches.run
    refiner = refiner_type(recipe)
    config = study.refiners[refiner.config_key]
    columns = cache.recipe_columns(recipe)
    names = cache.recipe_names(recipe)
    graph = caches.graph("y_test") if refiner.is_graph else None
    device = choose_device(config)
    directories, checkpoints, models = [], [], []
    for seed in seeds:
        model_directory = study.downstream_directory(run, recipe, seed)
        if training_state(model_directory / refiner.last_checkpoint) == "resume":
            raise ValueError(f"Incomplete refiner: {model_directory}")
        checkpoint = model_directory / refiner.best_checkpoint
        manifest = model_directory / "run_manifest.json"
        if manifest.is_file():
            saved = json.loads(manifest.read_text(encoding="utf-8"))
            if saved.get("train_cache", {}).get("checkpoint_sha256") != caches.checkpoint_sha256:
                raise ValueError(f"Upstream checkpoint mismatch at {model_directory}")
        model, description = refiner.load(model_directory, device)
        if (description["recipe"] != recipe
                or description[refiner.feature_names_key] != names
                or not np.array_equal(columns, np.asarray(description[refiner.columns_key], dtype=np.int64))):
            raise ValueError(f"{recipe} model/cache feature schema mismatch")
        directories.append(study.evaluation_directory(run, recipe, seed))
        checkpoints.append(checkpoint)
        models.append(model)

    loader = refiner.create_loader(
        cache, columns, graph, recipe=recipe, batch_size=config["batch_size"], shuffle=False,
        num_workers=config.get("num_workers", 0), seed=0)
    tables = _probability_table(models, loader, device, refiner.batch_inputs)
    curve_sets = []
    y = prediction_data["y"]
    for seed, directory, checkpoint, probabilities in zip(seeds, directories, checkpoints, tables, strict=True):
        evaluation = evaluate_jet_predictions(y, probabilities)
        result = write_prediction_result(
            directory, model_name=refiner.evaluation_name, split="y_test", probabilities=probabilities,
            metrics=evaluation.metrics,
            metadata={"upstream_seed": run.seed, "downstream_seed": seed, "recipe": recipe},
            **prediction_data)
        plot_jet_evaluation(y, probabilities, evaluation, directory)
        curves = comparison_curves(upstream_curves, evaluation.rejection)
        result["comparison_artifacts"] = write_rejection_comparison(curves, directory)
        curve_sets.append(curves)
        _write_manifest(
            directory / "evaluation_manifest.json", study=study, run=run,
            recipe=recipe, downstream_seed=seed, model=refiner.evaluation_name, cache=cache,
            result=result, checkpoint=checkpoint, graph_cache=graph)
    if set(seeds) == set(study.downstream_seeds):
        write_downstream_seed_mean(run, directories[0].parent, curve_sets)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", type=int, action="append")
    parser.add_argument(
        "--downstream-seed", type=int, action="append",
        help="Evaluate only this refiner initialization seed; repeat as needed.")
    parser.add_argument("--recipe", action="append")
    parser.add_argument(
        "--model",
        choices=("upstream", "downstream", "both"),
        default="both")
    parser.add_argument(
        "--aggregate-upstream-seeds", action="store_true",
        help=("Only write the cross-upstream-seed rejection aggregates. Run "
              "this once after all per-seed evaluations have completed."))
    args = parser.parse_args(argv)
    study = load_study_config(args.config)
    print(f"experiment_manifest={write_experiment_manifest(study)}")
    recipes = args.recipe or study.refiners["recipes"]
    unknown = set(recipes) - set(study.refiners["recipes"])
    if unknown:
        raise ValueError(f"recipe(s) not enabled by config: {sorted(unknown)}")
    if args.aggregate_upstream_seeds:
        if args.model == "upstream":
            parser.error("--aggregate-upstream-seeds requires downstream evaluation")
        if args.seed or args.downstream_seed:
            parser.error(
                "--aggregate-upstream-seeds cannot be combined with seed selection")
        try:
            write_upstream_seed_mean(study, recipes)
        except FileNotFoundError as error:
            parser.error(str(error))
        return 0
    downstream_seeds = study.selected_downstream_seeds(args.downstream_seed)

    evaluate_upstream = args.model in {"upstream", "both"}
    for run in study.selected_seeds(args.seed):
        caches = FeatureCaches(study, run)
        cache = caches.frozen("y_test")
        if evaluate_upstream:
            statistics = read_auxiliary_statistics(cache)
            if statistics is None:
                # Older feature caches can acquire statistics without replacing their arrays.
                cache, _ = generate_frozen_and_graph_cache(
                    caches, "y_test", choose_device(caches.config), include_graph=False)
                statistics = read_auxiliary_statistics(cache)
        prediction_data = {
            "y": np.asarray(cache.labels),
            "source_index": np.asarray(cache.source_index),
            "event_number": np.asarray(cache.event_number),
        }
        upstream_probabilities = _upstream_probabilities(cache)
        if evaluate_upstream:
            evaluation = evaluate_jet_predictions(prediction_data["y"], upstream_probabilities)
            _evaluate_upstream(caches, cache, upstream_probabilities, prediction_data, evaluation, statistics)
            upstream_curves = evaluation.rejection
        else:
            upstream_curves = rejection_curves(prediction_data["y"], upstream_probabilities)
        if args.model in {"downstream", "both"}:
            for recipe in recipes:
                _evaluate_recipe(caches, recipe, downstream_seeds, cache, upstream_curves, prediction_data)
    # A per-seed process must not write this shared aggregate: the
    # launcher starts one evaluation process per upstream seed.  The runner invokes
    # --aggregate-upstream-seeds once after its wait barrier instead.
    if (args.model in {"downstream", "both"}
            and args.seed is None and args.downstream_seed is None):
        write_upstream_seed_mean(study, recipes)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
