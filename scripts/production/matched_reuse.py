#!/usr/bin/env python3
"""Train refiners on a whole-event subset of a frozen 3M Transformer's training set."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from dataclasses import replace
from functools import partial
import json
import os
from pathlib import Path
import shlex
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.production import _commands
from scripts.production._refiner_jobs import (
    EVALUATION_SPLITS, TRAIN_SPLITS, cache_task, prune_feature_caches,
    refiner_checkpoints, training_tasks,
)
from scripts.production._scheduler import (
    Task, run_private_command as run_command, run_tasks, task_queue_order,
)
from src.parallel_refine.config import (
    EXPERIMENT_CONFIG_DIR, GRAPH_RECIPES, active_parallel_config, load_study_config,
)


CONFIG = (EXPERIMENT_CONFIG_DIR / "upstream_data_reuse"
          / "experiment1_ex_v2_p122k_n3m_a100_b000_refiner25.json")
SWEEP_RECIPES = ("DNN-ori-pair", "DNN-graph-104", "DNN-embed", "DNN-origin", "DNN-pair-no-statistics")


def sweep_configs():
    return [CONFIG.with_name(f"experiment1_ex_v2_p122k_n3m_a{a:03d}_b{100-a:03d}_refiner{100-a:02d}.json")
            for a in range(50, 100, 5)]


def sweep_has_pending_models(study, runs):
    return any(
        not all(path.is_file() for path in refiner_checkpoints(study, run, recipe, seed))
        for run in runs for recipe in SWEEP_RECIPES for seed in study.downstream_seeds
    )


def processed_task(study, stage, log_base, splits):
    processed = _commands.prepare_data(study.path, splits)
    return Task(f"{study.study_name}/prepare_{stage}",
                partial(run_command, processed, None, log_base / f"{stage}_data.log"),
                command=processed)


def build_tasks(study, runs, stage, log_base, *, evaluation_recipes=()):
    splits = TRAIN_SPLITS if stage == "train" else EVALUATION_SPLITS
    prep = processed_task(study, stage, log_base, splits)
    tasks = []
    seed_results = []
    for run in runs:
        prefix = f"{study.study_name}/seed{run.seed}"
        seed_logs = log_base / f"seed{run.seed}"
        cache_label = "b_cache" if stage == "train" else "y_cache"
        cache = cache_task(study, run, splits, log_base, (prep.name,), label=cache_label)
        consumers = []
        if stage == "train":
            recipes = sorted(study.refiners["recipes"], key=lambda recipe: recipe not in GRAPH_RECIPES)
            for recipe in recipes:
                consumers.extend(training_tasks(study, run, recipe, cache, log_base))
            tasks.append(Task(f"{prefix}/prune_train",
                              partial(prune_feature_caches, study, run, splits),
                              after=tuple(task.name for task in consumers)))
        else:
            command = _commands.evaluate(study.path, seed=run.seed, recipes=evaluation_recipes)
            consumer = Task(f"{prefix}/evaluate",
                            partial(run_command, command, log_path=seed_logs / "evaluate.log"),
                            after=(cache.name,), gpu=True, command=command)
            consumers.append(consumer)
            seed_results.append(consumer.name)
        if consumers:
            tasks.extend((cache, *consumers))

    if any(task.cache_build for task in tasks):
        tasks.insert(0, prep)
    if stage == "evaluate":
        after = tuple(seed_results)
        if len(runs) == len(study.seeds):
            command = _commands.evaluate(study.path, recipes=evaluation_recipes, aggregate=True)
            aggregate = Task(f"{study.study_name}/aggregate",
                             partial(run_command, command, None, log_base / "aggregate.log"),
                             after=after, command=command)
            tasks.append(aggregate)
            after = (aggregate.name,)
        tasks.extend(Task(f"{study.study_name}/seed{run.seed}/prune_y",
                          partial(prune_feature_caches, study, run, splits), after=after)
                     for run in runs)
    return tasks


def build_sweep_tasks(selected, log_root):
    tasks = []
    for study, runs in selected:
        log_base = log_root / study.study_name
        prep = processed_task(study, "train", log_base, TRAIN_SPLITS)
        study_priorities = []
        for run in runs:
            prefix = f"{study.study_name}/seed{run.seed}"
            structured = cache_task(study, run, TRAIN_SPLITS, log_base, (prep.name,),
                                    label="b_cache_structured", include_graph=False)
            graph = cache_task(study, run, TRAIN_SPLITS, log_base, (prep.name,),
                               label="b_cache_graph")
            dnn_jobs = []
            graph_jobs = []
            for priority, recipe in enumerate(SWEEP_RECIPES):
                is_graph = recipe in GRAPH_RECIPES
                jobs = graph_jobs if is_graph else dnn_jobs
                cache = graph if is_graph else structured
                jobs.extend(replace(task, priority=priority)
                            for task in training_tasks(study, run, recipe, cache, log_base))
            consumers = dnn_jobs + graph_jobs
            tasks.extend(consumers)
            dependencies = tuple(task.name for task in consumers)
            if consumers:
                earliest = min(task.priority for task in consumers)
                study_priorities.append(earliest)
                if dnn_jobs:
                    tasks.append(replace(structured, priority=earliest))
                if graph_jobs:
                    if dnn_jobs:
                        graph = replace(graph, after=(structured.name,))
                        graph_cleanup = Task(
                            f"{prefix}/prune_graph",
                            partial(prune_feature_caches, study, run, TRAIN_SPLITS, graph_only=True),
                            after=tuple(task.name for task in graph_jobs),
                            priority=graph_jobs[0].priority)
                        tasks.append(graph_cleanup)
                        dependencies += (graph_cleanup.name,)
                    tasks.append(replace(graph, priority=graph_jobs[0].priority))
            tasks.append(Task(f"{prefix}/prune_train",
                              partial(prune_feature_caches, study, run, TRAIN_SPLITS),
                              after=dependencies))
        if study_priorities:
            tasks.append(replace(prep, priority=min(study_priorities)))
    return tasks


def preflight(study, runs, stage, *, evaluation_recipes=()):
    parent_dir = Path(study.data["refiner_train_selection"]["parent_split_dir"])
    parent_manifest = json.loads((parent_dir / "split_manifest.json").read_text(encoding="utf-8"))
    for run in runs:
        checkpoint = study.checkpoint(run)
        saved_config = checkpoint.parent / "config.json"
        saved_split = checkpoint.parent / "split_manifest.json"
        for path in (checkpoint, saved_config, saved_split):
            if not path.is_file():
                raise FileNotFoundError(f"Missing upstream artifact: {path}")
        config = active_parallel_config(study, run)
        upstream = json.loads(saved_config.read_text(encoding="utf-8"))
        for key in ("train_file", "track_fields", "jet_fields", "top_k",
                    "truth_vertex", "normalization", "a_train"):
            if upstream.get(key) != getattr(config, key):
                raise ValueError(f"Upstream preprocessing differs for {key}: {saved_config}")
        if Path(upstream["split_dir"]) != parent_dir:
            raise ValueError(f"Checkpoint used a different upstream split: {saved_config}")
        upstream_manifest = json.loads(saved_split.read_text(encoding="utf-8"))
        if upstream_manifest["index_sha256"] != parent_manifest["index_sha256"]:
            raise ValueError(f"Checkpoint split indices differ from the parent split: {saved_split}")
        if stage == "evaluate":
            for recipe in evaluation_recipes or study.refiners["recipes"]:
                for seed in study.downstream_seeds:
                    for path in refiner_checkpoints(study, run, recipe, seed):
                        if not path.is_file():
                            raise FileNotFoundError(f"Train refiner before evaluation: {path}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, action="append",
                        help="Repeat to queue multiple experiments together or add to the allocation sweep.")
    parser.add_argument("--allocation-sweep", action="store_true",
                        help="Queue 3M 50/50 through 95/5 with cross-allocation recipe priorities.")
    parser.add_argument("--gpus", nargs="+", default=None,
                        help="Physical GPU IDs. Defaults to CUDA_VISIBLE_DEVICES or GPU 0.")
    parser.add_argument("--seed", type=int, action="append", help="Upstream seed. Repeat to select multiple.")
    parser.add_argument("--stage", choices=("prepare", "train", "evaluate", "all"), default="train",
                        help="Use all for training, locked Y evaluation and seed aggregation.")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    gpus = args.gpus or os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")
    if any(not gpu.isdecimal() for gpu in gpus) or len(set(gpus)) != len(gpus):
        parser.error("--gpus requires distinct numeric device IDs")

    configs = args.config or []
    if args.allocation_sweep:
        configs = [*sweep_configs(), *configs]
    studies = [load_study_config(path) for path in (configs or [CONFIG])]
    if (len({study.study_name for study in studies}) != len(studies)
            or len({study.refiner_output_directory.resolve() for study in studies}) != len(studies)):
        parser.error("Each configuration must have a distinct study name and refiner output directory")
    if args.allocation_sweep:
        for study in studies:
            missing = set(SWEEP_RECIPES) - set(study.refiners["recipes"])
            if missing:
                parser.error(f"{study.path} is missing sweep recipes: {sorted(missing)}")
    selected = [(study, study.selected_seeds(args.seed)) for study in studies]
    if args.allocation_sweep and args.stage == "train":
        pending = []
        for study, runs in selected:
            if sweep_has_pending_models(study, runs):
                pending.append((study, runs))
            else:
                print(f"Skipping completed allocation: {study.study_name}", flush=True)
        selected = pending
        if not selected:
            return 0
    log_root = ROOT / "logs/parallel_refine/experiment1_ex_v2/refiner25"
    evaluation_recipes = SWEEP_RECIPES if args.allocation_sweep else ()

    def plan_tasks(stage, selections):
        if args.allocation_sweep and stage == "train":
            return build_sweep_tasks(selections, log_root)
        return [task for study, runs in selections
                for task in build_tasks(study, runs, stage, log_root / study.study_name,
                                        evaluation_recipes=evaluation_recipes)]

    for study, runs in selected:
        print(f"Stage: {args.stage} | Config: {study.path}", flush=True)
        print(f"Derived split: {study.data['split_dir']}", flush=True)
        print(f"Results: {study.refiner_output_directory}", flush=True)
        for run in runs:
            print(f"Upstream seed {run.seed}: {study.checkpoint(run)}", flush=True)
    if args.dry_run:
        for stage in (("train", "evaluate") if args.stage == "all" else (args.stage,)):
            if stage == "prepare":
                for study in studies:
                    print(shlex.join([sys.executable, *_commands.prepare_data(study.path)]))
                continue
            print(f"Plan: {stage}", flush=True)
            for task in sorted(plan_tasks(stage, selected), key=task_queue_order):
                if task.command:
                    print(shlex.join([sys.executable, *task.command]))
                else:
                    print(task.name)
        return 0
    if args.stage == "prepare":
        for study in studies:
            command = _commands.prepare_data(study.path)
            run_command(command, None, log_root / study.study_name / "prepare_data.log")
        return 0

    import fcntl

    for study, runs in selected:
        preflight(study, runs, "train" if args.stage == "all" else args.stage,
                  evaluation_recipes=evaluation_recipes)
    with ExitStack() as stack:
        directories = sorted(study.refiner_output_directory.resolve() for study, _ in selected)
        for directory in directories:
            directory.mkdir(parents=True, exist_ok=True)
            lock_path = directory / ".refiner25.lock"
            lock = stack.enter_context(lock_path.open("a"))
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise SystemExit(f"Result directory is locked by another launcher: {lock_path}") from error
        if args.stage != "all":
            return int(not run_tasks(plan_tasks(args.stage, selected), gpus))

        trained = run_tasks(plan_tasks("train", selected), gpus)
        evaluable = []
        for study, runs in selected:
            try:
                preflight(study, runs, "evaluate", evaluation_recipes=evaluation_recipes)
            except (OSError, ValueError) as error:
                print(f"Evaluation pending for {study.study_name}: {error}", file=sys.stderr, flush=True)
            else:
                evaluable.append((study, runs))
        evaluated = run_tasks(plan_tasks("evaluate", evaluable), gpus)
        return int(not (trained and evaluated and len(evaluable) == len(selected)))


if __name__ == "__main__":
    raise SystemExit(main())
