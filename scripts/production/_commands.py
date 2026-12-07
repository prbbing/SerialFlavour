"""Build commands for the repository's data, training and evaluation entrypoints."""

from src.parallel_refine.config import GRAPH_RECIPES


def prepare_data(config, splits=(), *, workers=None):
    command = ["scripts/prepare_data.py", "--config", str(config)]
    if splits:
        command.append("--build-processed-caches")
    if workers is not None:
        command.extend(("--workers", str(workers)))
    for split in splits:
        command.extend(("--processed-split", split))
    return command


def generate_cache(config, seed, splits, *, include_graph=True, force=False):
    command = ["scripts/generate_cache.py", "--config", str(config), "--seed", str(seed)]
    for split in splits:
        command.extend(("--split", split))
    if not include_graph:
        command.append("--no-graph")
    if force:
        command.append("--force")
    return command


def train_refiner(config, seed, recipes, *, downstream_seed=None, skip_complete=True):
    script = "train_graph_refiner.py" if recipes[0] in GRAPH_RECIPES else "train_dnn.py"
    command = [f"scripts/{script}", "--config", str(config), "--seed", str(seed)]
    if downstream_seed is not None:
        command.extend(("--downstream-seed", str(downstream_seed)))
    for recipe in recipes:
        command.extend(("--recipe", recipe))
    if skip_complete:
        command.append("--skip-complete")
    return command


def train_transformer(config, seed, patience, *, skip_complete):
    command = ["scripts/train_parallel.py", "--config", str(config), "--seed", str(seed),
               "--patience", str(patience)]
    if skip_complete:
        command.append("--skip-complete")
    return command


def evaluate(config, *, model="parallel_dnn", seed=None, recipes=(), aggregate=False):
    command = ["scripts/evaluate.py", "--config", str(config)]
    if seed is not None:
        command.extend(("--seed", str(seed)))
    command.extend(("--model", model))
    if aggregate:
        command.append("--aggregate-parallel-seeds")
    for recipe in recipes:
        command.extend(("--recipe", recipe))
    return command
