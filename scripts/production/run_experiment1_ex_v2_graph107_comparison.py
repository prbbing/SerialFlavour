#!/usr/bin/env python3
"""Run disjoint DNN-graph-107 allocation sweeps and the 3M fixed-100/0 reuse sweep."""

from __future__ import annotations

import argparse
from dataclasses import replace
from functools import partial
import json
from pathlib import Path
import posixpath
import shutil
from subprocess import CalledProcessError
import sys
import time

from run_experiment1_ex_v2_refine import preflight, write_extension_config
from run_experiment1_ex_v2_refiner25 import (
    EVALUATION_SPLITS, ROOT, TRAIN_SPLITS, preflight as preflight_reuse,
    prune_feature_caches, run_tasks,
)
from run_experiment1_ex_v2_reuse_scan import (
    PARENT, SCAN, aggregate_path, build_phase, prune_processed_train,
)
from src.parallel_refine.config import GRAPH_107_RECIPE, load_study_config, runtime_path


PERCENTS = range(5, 51, 5)
MIN_FREE_GIB = 200


def cache_filesystem(directory):
    """Find the mount even before the private cache directory is created."""
    directory = Path(directory).resolve()
    while not directory.exists() and directory != directory.parent:
        directory = directory.parent
    return directory


def campaign_name(total_m):
    return f"experiment1_ex_v2_p122k_n{total_m}m_graph107_comparison_v1"


def plans_for(group, processed_cache, total_m=3):
    for percent in PERCENTS:
        allocation = f"{100 - percent:03d}_b{percent:03d}"
        if group == "disjoint":
            source = PARENT.with_name(f"experiment1_ex_v2_p122k_n{total_m}m_a{allocation}.json")
        else:
            source = PARENT.with_name(f"{SCAN}_r{percent:03d}.json")
        raw = json.loads(source.read_text(encoding="utf-8"))
        path = source.with_name(f"{source.stem}_graph107_comparison_v1.json")
        experiment = raw["experiment"]
        experiment.setdefault("upstream_experiment_name", experiment["name"])
        experiment["name"] = path.stem
        experiment.pop("refiner_output_experiment_name", None)
        markers = experiment["markers"]
        markers["comparison_group"] = campaign_name(total_m)
        markers["label"] = f"{total_m}M DNN-graph-107 | {group} | {100 - percent}/{percent}"
        markers["variables"]["refiner_recipes"] = GRAPH_107_RECIPE
        raw["overrides"]["refiners"] = {"recipes": [GRAPH_107_RECIPE]}
        # The same Y indices can have different A-train normalization statistics.
        raw["overrides"]["data"]["processed_cache_dir"] = posixpath.join(
            processed_cache, experiment["upstream_experiment_name"])
        if path.exists() and json.loads(path.read_text(encoding="utf-8")) != raw:
            raise ValueError(f"Existing graph comparison configuration differs: {path}")
        yield percent, path, raw


def run_cache_with_retries(task, retries, gpu):
    """Restart a failed cache subprocess before releasing its dependent tasks."""
    for attempt in range(retries + 1):
        try:
            return task.action(gpu)
        except CalledProcessError:
            if attempt == retries:
                raise
            delay = 15 * (attempt + 1)
            print(f"Retry {attempt + 1}/{retries} in {delay}s: {task.name} on GPU {gpu}", flush=True)
            time.sleep(delay)


def run_allocation(study, group, log_base, gpus, retries):
    result = aggregate_path(study, GRAPH_107_RECIPE)
    preflight(study, study.seeds, "train")
    if group == "reused":
        preflight_reuse(study, study.seeds, "train")
    tasks = [
        replace(task, action=partial(run_cache_with_retries, task, retries))
        if task.cache_build else task
        for task in build_phase(study, GRAPH_107_RECIPE, log_base, prefetch_y_cache=True)
    ]
    if not run_tasks(tasks, gpus) or not result.is_file():
        raise RuntimeError(f"Missing completed aggregate: {result}")


def prune_allocation(study, directory, group):
    for run in study.seeds:
        prune_feature_caches(study, run, (*TRAIN_SPLITS, *EVALUATION_SPLITS))
    cache = directory / study.upstream_experiment_name
    if cache.resolve() != cache:
        raise ValueError(f"Expected a private upstream cache directory: {cache}")
    if group == "disjoint":
        if cache.is_dir():
            shutil.rmtree(cache)
    else:
        prune_processed_train(cache, study)


def run_campaign(plans, directory, log_root, gpus, retries):
    """Return None when the disk threshold stops the queue between allocations."""
    completed = 0
    failed = []
    space_path = cache_filesystem(directory)
    for group, items in plans.items():
        print(f"Starting {group}", flush=True)
        group_completed = 0
        for percent, path, raw in items:
            allocation = f"{group} | {100 - percent}/{percent}"
            print(f"{allocation} | {path.stem}", flush=True)
            study = None
            try:
                write_extension_config(path, raw)
                study = load_study_config(path)
                if not aggregate_path(study, GRAPH_107_RECIPE).is_file():
                    free_bytes = shutil.disk_usage(space_path).free
                    if free_bytes <= MIN_FREE_GIB * 2**30:
                        print(f"Stopped before {allocation}: {free_bytes / 2**30:.2f} GiB free on "
                              f"{space_path}; requires more than {MIN_FREE_GIB} GiB. "
                              f"Completed: {completed + group_completed}; failed: {len(failed)}.",
                              flush=True)
                        return None
                    run_allocation(study, group, log_root / group / f"b{percent:03d}", gpus, retries)
            except (OSError, ValueError, RuntimeError) as error:
                failed.append(allocation)
                print(f"Failed {allocation}: {error}; continuing with the queue",
                      file=sys.stderr, flush=True)
            else:
                group_completed += 1
            if study is not None:
                try:
                    prune_allocation(study, directory, group)
                except (OSError, ValueError) as error:
                    print(f"Cache cleanup failed for {allocation}: {error}",
                          file=sys.stderr, flush=True)
        completed += group_completed
        print(f"Completed {group}: {group_completed}/{len(items)} allocations", flush=True)
    if directory.is_dir():
        try:
            shutil.rmtree(directory)
        except OSError as error:
            print(f"Cache cleanup failed for {directory}: {error}", file=sys.stderr, flush=True)
    print(f"Completed campaign: {completed} allocations; failed: {len(failed)}", flush=True)
    for allocation in failed:
        print(f"Failed allocation: {allocation}", file=sys.stderr, flush=True)
    return 0 if completed else 1


def run_locked_campaign(campaign, plans, cache_path, gpus, retries, wait_for_active):
    import fcntl

    directory = Path(cache_path)
    if directory.resolve() != directory:
        raise ValueError(f"Expected a private processed-cache directory: {directory}")
    log_root = ROOT / "logs/parallel_refine/experiment1_ex_v2" / campaign
    log_root.mkdir(parents=True, exist_ok=True)
    with (log_root / ".launcher.lock").open("a") as lock:
        if wait_for_active:
            print(f"Waiting for any active campaign launcher to release its lock: {campaign}", flush=True)
        lock_mode = fcntl.LOCK_EX if wait_for_active else fcntl.LOCK_EX | fcntl.LOCK_NB
        fcntl.flock(lock, lock_mode)
        return run_campaign(plans, directory, log_root, gpus, retries)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--total-m", nargs="+", type=int, choices=(1, 3, 5), default=[3],
                        help="Dataset sizes, in queue order. 1M and 5M run disjoint only.")
    parser.add_argument("--gpus", nargs="+", default=["0"], help="Physical GPU IDs.")
    parser.add_argument("--cache-retries", type=int, default=2,
                        help="Additional attempts for a failed B/Y cache subprocess (default: 2).")
    parser.add_argument("--wait-for-active", action="store_true",
                        help="Wait for the current campaign launcher to exit, then resume.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--prepare-configs-only", action="store_true")
    args = parser.parse_args(argv)
    if any(not gpu.isdecimal() for gpu in args.gpus) or len({int(gpu) for gpu in args.gpus}) != len(args.gpus):
        parser.error("--gpus requires distinct numeric IDs")
    if args.cache_retries < 0:
        parser.error("--cache-retries must be nonnegative")
    if len(set(args.total_m)) != len(args.total_m):
        parser.error("--total-m requires distinct dataset sizes")
    gpus = [str(int(gpu)) for gpu in args.gpus]

    campaigns = []
    for total_m in args.total_m:
        baseline = PARENT.with_name(f"experiment1_ex_v2_p122k_n{total_m}m_a100_b000.json")
        parent = load_study_config(baseline, relocate_paths=False)
        campaign = campaign_name(total_m)
        cache_path = posixpath.join(parent.data["processed_cache_dir"], ".supplementary-refine", campaign)
        groups = ("disjoint", "reused") if total_m == 3 else ("disjoint",)
        plans = {group: list(plans_for(group, cache_path, total_m)) for group in groups}
        campaigns.append((campaign, plans, runtime_path(cache_path)))
        print(f"{total_m}M 100/0: frozen Transformer baseline; zero downstream training jets.", flush=True)
        for group, items in plans.items():
            for percent, path, raw in items:
                jets = raw["overrides"]["data"]["sizes"]["b_train"]
                print(f"{group} | {100 - percent}/{percent} | {jets:,} jets | {path.name}", flush=True)
    if args.dry_run:
        return 0
    if args.prepare_configs_only:
        for _, plans, _ in campaigns:
            for items in plans.values():
                for _, path, raw in items:
                    write_extension_config(path, raw)
                    load_study_config(path)
        return 0

    exit_codes = []
    for campaign, plans, cache_path in campaigns:
        status = run_locked_campaign(
            campaign, plans, cache_path, gpus, args.cache_retries, args.wait_for_active)
        if status is None:
            return 0
        exit_codes.append(status)
    return int(all(exit_codes))


if __name__ == "__main__":
    raise SystemExit(main())
