#!/usr/bin/env python3
"""Extend the 3M disjoint allocation sweep from 45/55 through 5/95."""

from __future__ import annotations

import argparse
from dataclasses import replace
from functools import partial
import json
import os
from pathlib import Path
import shutil
import sys
import time

from run_experiment1_ex_recipe_queue import discover_external_parallels, pid_state

from run_experiment1_ex_v2_graph107_comparison import (
    DATA_MOUNT, MIN_FREE_GIB, prune_allocation, run_cache_with_retries,
)
from run_experiment1_ex_v2_refine import preflight
from run_experiment1_ex_v2_refiner25 import (
    EVALUATION_SPLITS, ROOT, TRAIN_SPLITS, Task, run_command, run_tasks,
)
from run_experiment1_ex_v2_reuse_scan import PARENT, aggregate_path, build_phase
from src.parallel_refine.config import GRAPH_107_RECIPE, load_study_config


CAMPAIGN = "experiment1_ex_v2_p122k_n3m_disjoint_extension"
REFERENCE = PARENT.with_name("experiment1_ex_v2_p122k_n3m_a050_b050.json")
RECIPES = ("F1_embed", "F2_origin", "DNN-pair-99", "F3_embed_aux", GRAPH_107_RECIPE)
A_PERCENTS = range(45, 0, -5)
UPSTREAM_SPLITS = ("a_train", "a_val")


def load_plans(reference):
    cache_root = reference.data["processed_cache_dir"] + "/.supplementary-refine/" + CAMPAIGN
    split_root = reference.data["split_dir"].rsplit("/", 1)[0]
    prefix = reference.study_name.removesuffix("_a050_b050")
    studies = []
    for a in A_PERCENTS:
        suffix = f"_a{a:03d}_b{100-a:03d}"
        name = prefix + suffix
        study = load_study_config(REFERENCE.with_name(f"{name}.json"))
        sizes = {**reference.data["sizes"], "a_train": 21000 * a,
                 "b_train": 21000 * (100-a)}
        expected_data = {**reference.data, "sizes": sizes,
                         "split_dir": f"{split_root}/experiment1_ex_v2_n3m{suffix}",
                         "processed_cache_dir": f"{cache_root}/{name}"}
        if (study.study_name != name or study.upstream_experiment_name != name
                or study.refiner_output_experiment_name != name
                or study.output_directory.parent != reference.output_directory.parent
                or study.data != expected_data or study.parallel != reference.parallel
                or study.seeds != reference.seeds or study.cache != reference.cache
                or study.refiners != {**reference.refiners, "recipes": list(RECIPES)}):
            raise ValueError(f"Unexpected settings for {study.path}")
        studies.append((a, study))
    return studies, Path(cache_root)


def check_split(study, y_hash):
    manifest = Path(study.data["split_dir"]) / "split_manifest.json"
    split = json.loads(manifest.read_text(encoding="utf-8"))
    hashes = split["index_sha256"]
    if (hashes["y_test"] != y_hash or hashes["a_val"] != hashes["b_val"]
            or split["overlaps"]["a_train_b_train"] != {"jet_overlap": 0, "event_overlap": 0}):
        raise ValueError(f"Expected the common 3M Y-test, shared validation and disjoint A/B: {manifest}")


def upstream_complete(study, run):
    return (study.checkpoint(run).is_file()
            and (study.parallel_directory(run) / "last.pt").is_file())


def prepare_data(study, splits, workers, log):
    command = ["scripts/prepare_data.py", "--config", str(study.path),
               "--build-processed-caches", "--workers", str(workers)]
    for split in splits:
        command.extend(("--processed-split", split))
    run_command(command, None, log)


def train_upstream(study, run, seed_log, retries, gpu):
    command = ["scripts/production/run_experiment1_ex_seed.py", "--config", str(study.path),
               "--seed", str(run.seed), "--stage", "parallel", "--log-dir", str(seed_log),
               "--retries", str(retries), "--gpus", gpu]
    run_command(command, gpu, seed_log / "worker.log")
    preflight(study, (run,), "train")


def await_upstream(study, run, pid, gpu):
    print(f"Adopted {study.study_name} seed {run.seed} on GPU {gpu} (PID {pid})", flush=True)
    while pid_state(pid) not in (None, "Z", "X"):
        time.sleep(5)
    preflight(study, (run,), "train")


def report_invalid_configuration(error):
    raise error


def prune_upstream_processed(study):
    # The other recipes still use B/Y and the A-train normalization statistics.
    directory = Path(study.data["processed_cache_dir"])
    for split in UPSTREAM_SPLITS:
        for pattern in (f"{split}_*", f".{split}_*"):
            for path in directory.glob(pattern):
                path.unlink()


class RecipeQueue:
    """Overlap at most two allocations of one recipe, draining admitted work on low disk."""

    def __init__(self, recipe, cache_root, y_hash, log_root, gpus, workers, retries, failed_upstream):
        self.recipe = recipe
        self.cache_root = cache_root
        self.y_hash = y_hash
        self.log_root = log_root
        self.gpus = gpus
        self.workers = workers
        self.retries = retries
        self.failed_upstream = failed_upstream
        self.disk_stop = False
        self.admitted = set()

    def admit(self, study, label, prepare_a, log):
        if self.disk_stop:
            raise RuntimeError(f"Deferred {label} after the disk stop")
        free = shutil.disk_usage(DATA_MOUNT).free / 2**30
        if free <= MIN_FREE_GIB:
            self.disk_stop = True
            raise RuntimeError(f"Stopped before {label}: {free:.1f} GiB free on {DATA_MOUNT}")
        self.admitted.add(study.study_name)
        print(f"Admitted {label}", flush=True)
        if prepare_a:
            prepare_data(study, UPSTREAM_SPLITS, self.workers, log)
        check_split(study, self.y_hash)

    def finish(self, study, label):
        if study.study_name not in self.admitted:
            return
        result = aggregate_path(study, self.recipe)
        if result.is_file():
            print(f"Aggregate: {result}", flush=True)
        if not all(upstream_complete(study, run) for run in study.seeds):
            self.failed_upstream.add(study.study_name)
        try:
            if self.recipe == RECIPES[-1] or study.study_name in self.failed_upstream:
                prune_allocation(study, self.cache_root, "disjoint")
        except (OSError, ValueError) as error:
            print(f"Cache cleanup failed for {label}: {error}", file=sys.stderr, flush=True)

    def allocation_tasks(self, a, study, external, after_finished):
        recipe = self.recipe
        prefix = study.study_name
        label = f"{recipe} | {a}/{100-a}"
        log = self.log_root / f"a{a:03d}_b{100-a:03d}"
        prep_a = f"{prefix}/prepare_upstream"
        prep_b = f"{prefix}/prepare_{recipe}"
        upstream = {}
        needs_a = False
        for run in study.seeds:
            name = f"{prefix}/parallel_seed{run.seed}"
            existing = external.get((prefix, run.seed))
            if existing is not None:
                gpu, pid = existing
                upstream[run.seed] = Task(
                    name, partial(await_upstream, study, run, pid),
                    gpu=True, priority=-10, pinned_gpu=gpu)
            elif not upstream_complete(study, run):
                needs_a = True
                upstream[run.seed] = Task(
                    name, partial(train_upstream, study, run, log / "parallel" / f"seed{run.seed}",
                                  self.retries),
                    after=(prep_a,), gpu=True, priority=1)
        tasks = [Task(prep_a, partial(self.admit, study, label, needs_a,
                                      log / "parallel" / "prepare_upstream.log"),
                      after_finished=after_finished), *upstream.values()]
        try:
            phase = build_phase(study, recipe, log / recipe,
                                prefetch_y_cache=True, prepare_processed=False)
        except (OSError, ValueError, RuntimeError) as error:
            phase = [Task(f"{prefix}/invalid_configuration",
                          partial(report_invalid_configuration, error), after=(prep_a,))]
        if any(task.cache_build for task in phase):
            tasks.append(Task(
                prep_b, partial(prepare_data, study, (*TRAIN_SPLITS, *EVALUATION_SPLITS),
                                self.workers, log / recipe / "processed.log"),
                after=(prep_a,), priority=-1))
        seed_dependencies = {
            f"{prefix}/seed{seed}": task.name for seed, task in upstream.items()
        }
        for task in phase:
            if task.cache_build:
                seed = task.name.rsplit("/", 1)[0]
                upstream_dep = (seed_dependencies[seed],) if seed in seed_dependencies else ()
                task = replace(task, action=partial(run_cache_with_retries, task, self.retries),
                               after=(prep_b, *upstream_dep, *task.after),
                               priority=2 if task.priority else 0)
            elif task.name.endswith("/aggregate"):
                task = replace(task, after=(prep_a, *task.after,
                                             *(worker.name for worker in upstream.values())),
                               priority=-3)
            tasks.append(task)
        if upstream:
            tasks.append(Task(
                f"{prefix}/prune_upstream", partial(prune_upstream_processed, study),
                after=(prep_a,), after_finished=tuple(task.name for task in upstream.values()),
                priority=-2))
        tasks.append(Task(f"{prefix}/finished", partial(self.finish, study, label),
                          after_finished=tuple(task.name for task in tasks), priority=-4))
        return tasks

    def run(self, studies):
        pending = []
        for a, study in studies:
            if aggregate_path(study, self.recipe).is_file():
                if self.recipe == RECIPES[-1]:
                    try:
                        prune_allocation(study, self.cache_root, "disjoint")
                    except (OSError, ValueError) as error:
                        print(f"Cache cleanup failed for {study.study_name}: {error}",
                              file=sys.stderr, flush=True)
            elif study.study_name not in self.failed_upstream:
                pending.append((a, study))
        names = {str(study.path.resolve()): study.study_name for _, study in pending}
        external = discover_external_parallels(names, self.gpus) if pending else {}
        tasks = []
        finished = []
        for a, study in pending:
            # Admit one lookahead allocation while the current one is active.
            after = (finished[-2],) if len(finished) >= 2 else ()
            allocation = self.allocation_tasks(a, study, external, after)
            tasks.extend(allocation)
            finished.append(allocation[-1].name)
        run_tasks(tasks, self.gpus)


def run_campaign(studies, cache_root, y_hash, log_root, gpus, workers, retries):
    failed_upstream = set()
    disk_stop = False
    for recipe in RECIPES:
        print(f"Starting {recipe}", flush=True)
        queue = RecipeQueue(recipe, cache_root, y_hash, log_root, gpus, workers, retries, failed_upstream)
        queue.run(studies)
        if queue.disk_stop:
            disk_stop = True
            break
    remaining = [
        f"{recipe} | {a}/{100-a}" for recipe in RECIPES for a, study in studies
        if not aggregate_path(study, recipe).is_file()
    ]
    total = len(studies) * len(RECIPES)
    completed = total - len(remaining)
    print(f"Completed {completed}/{total} configurations; remaining: {len(remaining)}", flush=True)
    for label in remaining:
        print(f"Incomplete: {label}", file=sys.stderr, flush=True)
    return 0 if completed or disk_stop else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", nargs="+", help="Physical GPU IDs. Defaults to CUDA_VISIBLE_DEVICES or 0.")
    parser.add_argument("--prepare-workers", type=int, default=8)
    parser.add_argument("--retries", type=int, default=2, help="Additional upstream and B/Y cache attempts.")
    parser.add_argument("--dry-run", action="store_true", help="Validate and print the queue without writing files.")
    args = parser.parse_args(argv)
    gpu_ids = args.gpus or os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")
    if any(not gpu.isdecimal() for gpu in gpu_ids) or len({int(gpu) for gpu in gpu_ids}) != len(gpu_ids):
        parser.error("--gpus requires distinct numeric device IDs")
    if args.prepare_workers < 1 or args.retries < 0:
        parser.error("--prepare-workers must be positive and --retries nonnegative")
    gpus = [str(int(gpu)) for gpu in gpu_ids]

    reference = load_study_config(REFERENCE)
    studies, cache_root = load_plans(reference)
    if args.dry_run:
        for recipe in RECIPES:
            for a, study in studies:
                sizes = study.data["sizes"]
                print(f"{recipe} | {a}/{100-a} | A {sizes['a_train']:,} | B {sizes['b_train']:,} | {study.path.name}")
        print("45 upstream trainings, 1125 downstream trainings, 45 recipe aggregates.")
        return 0

    import fcntl

    log_root = ROOT / "logs/parallel_refine/experiment1_ex_v2" / CAMPAIGN
    log_root.mkdir(parents=True, exist_ok=True)
    with (log_root / ".launcher.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.exit(1, "The 3M disjoint extension already has an active launcher.\n")
        for a, study in studies:
            directory = Path(study.data["processed_cache_dir"])
            if directory.parent != cache_root or directory.resolve() != directory:
                raise ValueError(f"Expected a private cache directory at {a}/{100-a}: {directory}")
        reference_manifest = Path(reference.data["split_dir"]) / "split_manifest.json"
        y_hash = json.loads(reference_manifest.read_text(encoding="utf-8"))["index_sha256"]["y_test"]
        return run_campaign(studies, cache_root, y_hash, log_root, gpus, args.prepare_workers, args.retries)


if __name__ == "__main__":
    raise SystemExit(main())
