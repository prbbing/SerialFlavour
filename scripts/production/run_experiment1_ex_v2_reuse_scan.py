#!/usr/bin/env python3
"""Scan whole-event training reuse for frozen 100/0 Transformers."""

from __future__ import annotations

import argparse
from dataclasses import replace
from functools import partial
import json
import os
from pathlib import Path
import shlex
import shutil
import sys
from tempfile import TemporaryDirectory

from run_experiment1_ex_v2_refiner25 import (
    CONFIG, EVALUATION_SPLITS, ROOT, TRAIN_SPLITS, Task,
    cache_task, preflight, prepare_split, prune_feature_caches, read_jet_fields,
    run_command, run_tasks, training_tasks,
)
from run_experiment1_ex_v2_refine import stage_complete
from src.parallel_refine.config import (
    GRAPH_107_RECIPE, GRAPH_RECIPES, active_parallel_config, load_study_config,
)


PARENT = CONFIG.with_name("experiment1_ex_v2_p122k_n3m_a100_b000.json")
PERCENTS = tuple(range(5, 101, 5))
# Preserve the published configuration identities and their cached features.
CONFIG_RECIPES = (
    "F1_embed", "F3_embed_aux_104", "FG1_48d", "F2_origin", "F2_vertex",
    "DNN-pair-99", "F3_embed_aux", GRAPH_107_RECIPE,
)
ORI_PAIR = ("DNN-ori-pair (107)", "F3_embed_aux")
TRAINING_ORDER = (
    ORI_PAIR,
    ("DNN-origin", "F2_origin"),
    ("DNN-pair-99", "DNN-pair-99"),
    ("DNN-graph-107", GRAPH_107_RECIPE),
    ("DNN-graph", "FG1_48d"),
)
SCAN = f"{PARENT.stem}_reuse_scan_v2"
# Keep the established sample and split identities when the recipe list changes.
SAMPLE_VERSION = "reuse_scan_v1"
SAMPLE_SEED = 42


def nested_event_masks(counts, targets, seed):
    """Grow one random event ordering to exact jet counts at every target."""
    import numpy as np

    order = np.random.default_rng(seed).permutation(len(counts))
    selected = np.zeros(len(counts), dtype=bool)
    previous = 0
    for target in targets:
        remaining = order[~selected[order]]
        cumulative = np.cumsum(counts[remaining])
        increment = target - previous
        prefix = np.searchsorted(cumulative, increment, side="right")
        deficit = increment - (int(cumulative[prefix - 1]) if prefix else 0)
        tail = remaining[prefix:]
        singletons = tail[counts[tail] == 1][:deficit]
        if len(singletons) != deficit:
            raise ValueError(f"Cannot reach {target:,} jets using whole events")
        selected[remaining[:prefix]] = True
        selected[singletons] = True
        yield selected.copy()
        previous = target


def scan_name(parent):
    return f"{parent.study_name}_reuse_scan_v2"


def total_m(parent):
    return parent.experiment_markers["variables"]["total_dataset_jets"] // 1_000_000


def training_order(parent):
    # Keep the original 3M campaign and restrict the new scans to DNN-ori-pair.
    return TRAINING_ORDER if total_m(parent) == 3 else (ORI_PAIR,)


def processed_directory(parent):
    base = Path(parent.data["processed_cache_dir"]).resolve()
    directory = base / ".supplementary-refine" / scan_name(parent)
    if directory.resolve() != directory:
        raise ValueError(f"Expected a private processed-cache directory: {directory}")
    return directory


def derived_config(parent, percent, sample_file, target, index_hash, event_hash):
    raw = json.loads(parent.path.read_text(encoding="utf-8"))
    name = f"{scan_name(parent)}_r{percent:03d}"
    split_root = Path(parent.data["split_dir"]).parent / f"{parent.study_name}_{SAMPLE_VERSION}"
    recipes = (list(CONFIG_RECIPES) if total_m(parent) == 3 else
               [recipe for _, recipe in training_order(parent)])
    experiment = raw["experiment"]
    experiment["name"] = name
    experiment["upstream_experiment_name"] = parent.study_name
    markers = experiment["markers"]
    markers["label"] = f"Experiment 1 EX V2 | {total_m(parent)}M 100/0 | A-train reuse {percent}%"
    markers["tags"] = ["experiment-1-ex-v2", "upstream-train-reuse"]
    markers["comparison_group"] = scan_name(parent)
    markers["variables"].update(
        b_train_jets=target, refiner_train_reuse_percent=percent,
        dnn_enabled=True, refiner_recipes=",".join(recipes),
    )
    overrides = raw["overrides"]
    overrides["refiners"] = {"recipes": recipes}
    data = overrides["data"]
    data["split_dir"] = str(split_root / f"r{percent:03d}")
    data["processed_cache_dir"] = str(processed_directory(parent))
    data["sizes"]["b_train"] = target
    data["refiner_train_selection"] = {
        "parent_split_dir": parent.data["split_dir"],
        "file": str(sample_file),
        "jet_index_sha256": index_hash,
        "event_sha256": event_hash,
    }
    return parent.path.with_name(f"{name}.json"), raw


def prepare_scan(parent):
    import h5py
    import numpy as np

    from src.parallel_refine.config import write_json_atomic
    from src.parallel_refine.splits import _hash, load_split_bundle

    config = active_parallel_config(parent, parent.seeds[0], stage="data")
    source = load_split_bundle(config.split_dir, config=config)
    seed_dir = Path(config.split_dir).parent / f"{parent.study_name}_{SAMPLE_VERSION}"
    seed_dir.mkdir(parents=True, exist_ok=True)
    event_field = "eventNumber"
    with h5py.File(config.train_file, "r") as handle:
        jets = handle["jets"]
        event_rows, flavours = read_jet_fields(
            jets, (event_field, "HadronConeExclTruthLabelID"), source.a_train)
        events, inverse, counts = np.unique(
            event_rows, return_inverse=True, return_counts=True)
        for split in ("a_val", "y_test"):
            (rows,) = read_jet_fields(jets, (event_field,), source.arrays[split])
            holdout = np.unique(rows)
            if (_hash(holdout) != source.summary["event_sha256"][split]
                    or np.intersect1d(events, holdout, assume_unique=True).size):
                raise ValueError(f"Invalid parent holdout for {split}")
    if _hash(events) != source.summary["event_sha256"]["a_train"]:
        raise ValueError("Parent a_train event hash differs from the dataset")

    targets = [len(source.a_train) * percent // 100 for percent in PERCENTS]
    masks = nested_event_masks(counts, targets, SAMPLE_SEED)
    for percent, target, mask in zip(PERCENTS, targets, masks, strict=True):
        selected_rows = mask[inverse]
        indices, selected_events = source.a_train[selected_rows], events[mask]
        if len(indices) != target:
            raise RuntimeError(f"Unexpected train size for {percent}%: {len(indices)}")
        sample_file = seed_dir / f"r{percent:03d}.npz"
        path, raw = derived_config(
            parent, percent, sample_file, target, _hash(indices), _hash(selected_events))
        if path.exists() and json.loads(path.read_text(encoding="utf-8")) != raw:
            raise ValueError(f"Existing scan config differs: {path}")
        if not sample_file.exists():
            metadata = {
                "rng_seed": SAMPLE_SEED,
                "parent_index_sha256": {
                    name: source.summary["index_sha256"][name]
                    for name in ("a_train", "a_val", "y_test")
                },
                "selected_flavour_counts": {
                    str(flavour): int(np.count_nonzero(flavours[selected_rows] == flavour))
                    for flavour in config.flavour_to_label
                },
                "validation_event_overlap": 0,
                "y_test_event_overlap": 0,
            }
            with TemporaryDirectory(dir=seed_dir) as temp:
                pending = Path(temp) / sample_file.name
                np.savez_compressed(pending, jet_indices=indices,
                                    event_numbers=selected_events,
                                    metadata_json=json.dumps(metadata))
                pending.replace(sample_file)
        if not path.exists():
            write_json_atomic(path, raw)
        study = load_study_config(path)
        prepare_split(study)
        yield study


def aggregate_path(study, recipe):
    return (study.evaluation_results_directory / recipe
            / "rejection_comparison_parallel_seed_mean.json")


def build_phase(study, recipe, log_base, *, prefetch_y_cache=False,
                prepare_processed=None):
    graph = recipe in GRAPH_RECIPES
    evaluation = ["scripts/evaluate.py", "--config", str(study.path),
                  "--model", "dnn", "--recipe", recipe]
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
        command = [*evaluation, "--seed", str(run.seed)]
        name = f"{study.study_name}/seed{run.seed}/evaluate"
        tasks.extend((y_cache, Task(name, partial(
            run_command, command, log_path=log_base / f"seed{run.seed}" / "evaluate.log"),
            after=evaluation_ready, gpu=True, command=command)))
        completed.append(name)

    if prepare_processed is None:
        prepare_processed = recipe == ORI_PAIR[1] or graph
    if prepare_processed and tasks:
        command = ["scripts/prepare_data.py", "--config", str(study.path),
                   "--build-processed-caches"]
        for split in (*TRAIN_SPLITS, *EVALUATION_SPLITS):
            command.extend(("--processed-split", split))
        name = f"{study.study_name}/prepare_processed"
        tasks = [replace(task, after=(name, *task.after)) if task.cache_build else task
                 for task in tasks]
        tasks.insert(0, Task(name, partial(
            run_command, command, None, log_base / "processed.log"), command=command))

    command = [*evaluation, "--aggregate-parallel-seeds"]
    tasks.append(Task(f"{study.study_name}/aggregate", partial(
        run_command, command, None, log_base / "aggregate.log"),
        after=tuple(completed), command=command))
    return tasks


def prune_processed_train(directory, study):
    from src.parallel_refine.data import _cache_path
    from src.parallel_refine.splits import load_split_bundle

    config = active_parallel_config(study, study.seeds[0], stage="data")
    if Path(config.cache_dir) != directory:
        raise ValueError(f"Unexpected processed cache root: {config.cache_dir}")
    indices = load_split_bundle(config.split_dir, config=config).b_train
    stem = _cache_path(config, "b_train", indices).name
    # The sweep lock spans all producers and consumers of this private directory.
    for pattern in (f"{stem}.*", f".{stem}.*"):
        for path in directory.glob(pattern):
            path.unlink()


def run_scan(parent, studies, gpu_ids, log_root):
    directory = processed_directory(parent)
    failures = []
    order = training_order(parent)
    for label, recipe in order:
        last_recipe = recipe == order[-1][1]
        print(f"Starting {label} ({recipe})", flush=True)
        for study in studies:
            percent = study.experiment_markers["variables"]["refiner_train_reuse_percent"]
            aggregate = aggregate_path(study, recipe)
            print(f"{label} | {percent}% | {aggregate}", flush=True)
            if not aggregate.is_file():
                tasks = build_phase(study, recipe, log_root / recipe / f"r{percent:03d}")
                if not run_tasks(tasks, gpu_ids) or not aggregate.is_file():
                    failures.append(f"{study.study_name}/{recipe}")
                    print(f"Failed: {failures[-1]}", file=sys.stderr, flush=True)
            if recipe in GRAPH_RECIPES or last_recipe:
                for run in study.seeds:
                    prune_feature_caches(
                        study, run, (*TRAIN_SPLITS, *EVALUATION_SPLITS),
                        graph_only=not last_recipe)
            prune_processed_train(directory, study)
        completed = sum(aggregate_path(study, recipe).is_file() for study in studies)
        print(f"Completed {label}: {completed}/{len(PERCENTS)} ratios", flush=True)
    if directory.is_dir():
        shutil.rmtree(directory)
    return failures


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--total-m", type=int, nargs="+", choices=(1, 3, 5), default=[3],
                        help="1 and 5 run DNN-ori-pair only. 3 retains the original full sweep.")
    parser.add_argument("--gpus", nargs="+", default=None, help="Physical GPU IDs.")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    gpu_ids = args.gpus or os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")
    if any(not gpu.isdecimal() for gpu in gpu_ids) or len(set(gpu_ids)) != len(gpu_ids):
        parser.error("--gpus requires distinct numeric device IDs")

    failures = []
    for size in dict.fromkeys(args.total_m):
        try:
            failures.extend(run_budget(size, gpu_ids, args.dry_run, args.prepare_only))
        except Exception as exc:
            failures.append(f"{size}M: {exc}")
            print(f"Failed: {failures[-1]}", file=sys.stderr, flush=True)
    if failures:
        print("Failed scans:", *failures, sep="\n", file=sys.stderr)
        return 1
    return 0


def run_budget(size, gpu_ids, dry_run, prepare_only):
    parent = load_study_config(CONFIG.with_name(
        f"experiment1_ex_v2_p122k_n{size}m_a100_b000.json"))
    if total_m(parent) != size or parent.data["sizes"]["a_train"] != size * 700_000:
        raise ValueError(f"Unexpected training budget: {parent.path}")
    if dry_run:
        train_size = parent.data["sizes"]["a_train"]
        for label, recipe in training_order(parent):
            for percent in PERCENTS:
                print(f"{size}M | {label} ({recipe}) | {percent:3}% | {train_size * percent // 100:,} jets")
        return []

    import fcntl

    log_root = ROOT / "logs/parallel_refine/experiment1_ex_v2" / scan_name(parent)
    log_root.mkdir(parents=True, exist_ok=True)
    with (log_root / ".launcher.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f"{size}M reuse scan already active")
        studies = list(prepare_scan(parent))
        for study in studies:
            preflight(study, study.seeds, "train")
        if not prepare_only:
            print(f"Launcher: {shlex.join([sys.executable, *sys.argv])}", flush=True)
            return run_scan(parent, studies, gpu_ids, log_root)
    return []


if __name__ == "__main__":
    raise SystemExit(main())
