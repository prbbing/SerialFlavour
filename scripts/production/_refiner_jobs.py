"""Build the common cache, training and evaluation jobs for frozen refiners."""

from dataclasses import replace
from functools import partial
from pathlib import Path
import shutil

from scripts.production import _commands
from scripts.production._scheduler import Task, run_private_command as run_command
from src.parallel_refine.cache_workspace import cache_workspace
from src.parallel_refine.config import GRAPH_RECIPES

TRAIN_SPLITS = ("b_train", "b_val")
EVALUATION_SPLITS = ("y_test",)


def require_upstream_artifacts(study, runs):
    """Check the frozen Transformer and split before scheduling downstream work."""
    for filename in ("indices.npz", "split_manifest.json"):
        path = Path(study.data["split_dir"]) / filename
        if not path.is_file():
            raise FileNotFoundError(f"missing original split: {path}")
    for run in runs:
        for path in (study.checkpoint(run), study.parallel_directory(run) / "last.pt"):
            if not path.is_file():
                raise FileNotFoundError(f"missing completed upstream artifact: {path}")


def refiner_checkpoints(study, run, recipe, seed):
    kind = "graph_refiner" if recipe in GRAPH_RECIPES else "dnn"
    directory = study.refiner_directory(run, recipe, seed)
    return directory / f"best_{kind}.pt", directory / f"last_{kind}.pt"


def stage_complete(study, run, stage, recipes):
    """Recognize finished upstream-seed stages from their published artifacts."""
    for recipe in recipes:
        if stage == "evaluate":
            recipe_dir = study.evaluation_directory(run, recipe, study.downstream_seeds[0]).parent
            if not (recipe_dir / "rejection_comparison_dnn_seed_mean.json").is_file():
                return False
        for seed in study.downstream_seeds:
            if stage == "train":
                directory = study.refiner_directory(run, recipe, seed)
                _, marker = refiner_checkpoints(study, run, recipe, seed)
                required = ("run_manifest.json", marker.name)
            else:
                directory = study.evaluation_directory(run, recipe, seed)
                required = ("evaluation_manifest.json",)
            if not all((directory / file).is_file() for file in required):
                return False
    return True


def prune_feature_caches(study, run, splits, *, graph_only=False):
    keys = ("graph_root",) if graph_only else ("root", "graph_root")
    roots = dict.fromkeys(Path(study.cache[key]).resolve() for key in keys if key in study.cache)
    if graph_only:
        # If both families share a root, keep the split until its last consumer.
        roots.pop(Path(study.cache["root"]).resolve(), None)
    for root in roots:
        workspace = cache_workspace(root, study.study_name)
        for split in splits:
            directory = workspace / run.output_name / split
            if not directory.is_relative_to(workspace) or directory.resolve() != directory:
                raise ValueError(f"Expected a private feature-cache directory: {directory}")
            if directory.is_dir():
                shutil.rmtree(directory)
                print(f"Removed private feature cache: {directory}", flush=True)


def cache_task(study, run, splits, log_base, after, *, label, include_graph=True):
    build = _commands.generate_cache(study.path, run.seed, splits, include_graph=include_graph)
    return Task(f"{study.study_name}/seed{run.seed}/{label}",
                partial(run_command, build, log_path=log_base / f"seed{run.seed}" / f"{label}.log"),
                after=after, gpu=True, cache_build=True, command=build)


def training_tasks(study, run, recipe, cache, log_base):
    for seed in study.downstream_seeds:
        best, last = refiner_checkpoints(study, run, recipe, seed)
        if best.is_file() and last.is_file():
            continue
        if last.is_file():
            raise FileNotFoundError(f"Completion marker exists but best checkpoint is missing: {best}")
        command = _commands.train_refiner(study.path, run.seed, (recipe,), downstream_seed=seed)
        label = f"{recipe}_dnn_seed{seed}"
        yield Task(f"{study.study_name}/seed{run.seed}/{label}",
                   partial(run_command, command, log_path=log_base / f"seed{run.seed}" / f"{label}.log"),
                   after=(cache.name,), gpu=True, command=command)


def aggregate_path(study, recipe):
    return (study.evaluation_results_directory / recipe
            / "rejection_comparison_parallel_seed_mean.json")


def build_phase(study, recipe, log_base, *, prepare_processed, prefetch_y_cache=False):
    graph = recipe in GRAPH_RECIPES
    tasks = []
    completed = []
    for run in study.seeds:
        if stage_complete(study, run, "evaluate", (recipe,)):
            continue
        train = cache_task(study, run, TRAIN_SPLITS, log_base, (),
                           label="b_cache", include_graph=graph)
        models = list(training_tasks(study, run, recipe, train, log_base))
        if models:
            tasks.extend((train, *models))
        models_done = tuple(model.name for model in models)
        y_ready = (train.name,) if prefetch_y_cache and models else models_done
        y_cache = cache_task(study, run, EVALUATION_SPLITS, log_base, y_ready,
                             label="y_cache", include_graph=graph)
        evaluation_ready = (y_cache.name,)
        if prefetch_y_cache:
            # Give B caches and runnable models priority over speculative Y work.
            y_cache = replace(y_cache, priority=1)
            evaluation_ready += models_done
        command = _commands.evaluate(study.path, model="dnn", seed=run.seed, recipes=(recipe,))
        name = f"{study.study_name}/seed{run.seed}/evaluate"
        tasks.extend((y_cache, Task(name, partial(
            run_command, command, log_path=log_base / f"seed{run.seed}" / "evaluate.log"),
            after=evaluation_ready, gpu=True, command=command)))
        completed.append(name)

    if prepare_processed and tasks:
        command = _commands.prepare_data(study.path, (*TRAIN_SPLITS, *EVALUATION_SPLITS))
        name = f"{study.study_name}/prepare_processed"
        tasks = [replace(task, after=(name, *task.after)) if task.cache_build else task
                 for task in tasks]
        tasks.insert(0, Task(name, partial(
            run_command, command, None, log_base / "processed.log"), command=command))

    command = _commands.evaluate(study.path, model="dnn", recipes=(recipe,), aggregate=True)
    tasks.append(Task(f"{study.study_name}/aggregate", partial(
        run_command, command, None, log_base / "aggregate.log"),
        after=tuple(completed), command=command))
    return tasks
