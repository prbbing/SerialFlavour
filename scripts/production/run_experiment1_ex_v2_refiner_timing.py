#!/usr/bin/env python3
"""Benchmark downstream training with one job per selected GPU."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
from functools import partial
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import shlex
import signal
from statistics import mean, stdev
import subprocess
import sys
from threading import Event
from time import perf_counter

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.production.run_experiment1_ex_v2_refiner25 import (
    TRAIN_SPLITS, Task, refiner_checkpoints, run_tasks)
from src.refiner_names import canonical_refiner_name, refiner_output_id
from src.parallel_refine.config import (
    EXPERIMENT_CONFIG_DIR,
    GRAPH_RECIPES, load_study_config, write_experiment_manifest, write_json_atomic)


CONFIG = (EXPERIMENT_CONFIG_DIR / "training_time"
          / "experiment1_ex_v2_p122k_n3m_a075_b025_refiner_timing.json")
THREAD_ENV = {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
SAMPLE_SECONDS = 1.0


def gpu_rows(fields, *, gpu=None, compute=False):
    query = "compute-apps" if compute else "gpu"
    command = ["nvidia-smi", f"--query-{query}={fields}", "--format=csv,noheader,nounits"]
    if gpu is not None:
        command.extend(("-i", gpu))
    result = subprocess.check_output(command, text=True, timeout=10)
    return [[value.strip() for value in row.split(",")]
            for row in result.strip().splitlines() if row.strip() != "No running processes found"]


def gpu_jobs(uuid):
    return {int(pid): int(memory) for pid, memory in
            gpu_rows("pid,used_memory", gpu=uuid, compute=True)}


def process_group_usage(group):
    rows = subprocess.check_output(
        ["ps", "-e", "-o", "pid=,pgid=,rss="], text=True, timeout=10)
    return {int(pid): int(rss) for pid, pgid, rss in
            (row.split() for row in rows.splitlines()) if int(pgid) == group}


def sample_gpu(gpu, group, elapsed):
    utilization, memory = gpu_rows("utilization.gpu,memory.used", gpu=gpu)[0]
    gpu_processes = gpu_jobs(gpu)
    group_rss = process_group_usage(group)
    foreign = sorted(gpu_processes.keys() - group_rss.keys())
    return {
        "elapsed_seconds": round(elapsed, 3),
        "gpu_util_percent": int(utilization),
        "card_memory_used_mib": int(memory),
        "job_gpu_memory_mib": sum(gpu_processes.get(pid, 0) for pid in group_rss),
        "group_rss_sum_kib": sum(group_rss.values()),
        "other_gpu_pids": foreign,
    }


@contextmanager
def managed_process(command, **kwargs):
    with subprocess.Popen(command, start_new_session=True, **kwargs) as process:
        try:
            yield process
        finally:
            if process.poll() is None:
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    process.wait()
                except ProcessLookupError:
                    process.wait()


def execute(command, log_path, stop, gpu=None, *, samples=None):
    if stop.is_set():
        raise RuntimeError("Timing campaign interrupted")
    if gpu is not None:
        occupied = gpu_jobs(gpu)
        if occupied:
            raise RuntimeError(f"GPU {gpu} has existing CUDA processes: {sorted(occupied)}")
    exe = [sys.executable, *command]
    time_path = log_path.with_suffix(".time")
    if samples is not None:
        exe = ["/usr/bin/time", "-o", str(time_path), "-f", "%U %S %M", *exe]
    env = {**os.environ, **THREAD_ENV, "CUDA_VISIBLE_DEVICES": gpu or ""}
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"{gpu or 'CPU'}: {shlex.join(exe)} (log: {log_path})", flush=True)
    with log_path.open("a", encoding="utf-8") as log:
        log.write(f"\nCOMMAND: {shlex.join(exe)}\n")
        log.flush()
        started = perf_counter()
        with managed_process(exe, cwd=ROOT, env=env, stdout=log,
                             stderr=subprocess.STDOUT) as process:
            while process.poll() is None:
                if stop.is_set():
                    raise RuntimeError("Timing campaign interrupted")
                if samples is not None:
                    sample = sample_gpu(gpu, process.pid, perf_counter() - started)
                    samples.append(sample)
                    if sample["other_gpu_pids"]:
                        raise RuntimeError(f"GPU {gpu} contention: {sample['other_gpu_pids']}")
                try:
                    process.wait(timeout=SAMPLE_SECONDS)
                except subprocess.TimeoutExpired:
                    pass
            elapsed = perf_counter() - started
            if process.returncode:
                raise subprocess.CalledProcessError(process.returncode, exe)
        if samples is not None:
            occupied = gpu_jobs(gpu)
            if occupied:
                raise RuntimeError(f"GPU {gpu} has CUDA processes after training: {sorted(occupied)}")
            user, system, max_rss = time_path.read_text(encoding="utf-8").split()
            return {"process_wall_seconds": elapsed, "cpu_user_seconds": float(user),
                    "cpu_system_seconds": float(system), "max_single_process_rss_kib": int(max_rss)}
    return {"process_wall_seconds": elapsed}


def cache_command(study, run):
    return ["scripts/generate_cache.py", "--config", str(study.path), "--seed", str(run.seed),
            *[token for split in TRAIN_SPLITS for token in ("--split", split)]]


def train_command(study, run, recipe, seed):
    trainer = "train_graph_refiner.py" if recipe in GRAPH_RECIPES else "train_dnn.py"
    return [f"scripts/{trainer}", "--config", str(study.path), "--seed", str(run.seed),
            "--recipe", recipe, "--downstream-seed", str(seed)]


def run_training(study, run, recipe, seed, command, path, devices, stop, gpu):
    directory = study.refiner_directory(run, recipe, seed)
    path.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    attempt = path / timestamp
    if directory.exists():
        # Trainers require empty outputs. Preserve any results from an interrupted attempt.
        archive = attempt / "previous_refiner"
        archive.parent.mkdir(parents=True)
        directory.rename(archive)
    samples = []
    record = {"status": "failed", "recipe": recipe, "upstream_seed": run.seed,
              "downstream_seed": seed, "checkpoint": str(study.checkpoint(run)),
              "started_at_utc": timestamp, "gpu": devices[gpu], "samples": samples,
              "sample_interval_seconds": SAMPLE_SECONDS}
    try:
        record.update(execute(command, attempt / "train.log", stop, gpu=gpu, samples=samples))
        if not any(sample["job_gpu_memory_mib"] for sample in samples):
            raise RuntimeError("No CUDA memory use was observed for the trainer")
        if not all(p.is_file() for p in refiner_checkpoints(study, run, recipe, seed)):
            raise RuntimeError("Training did not produce both checkpoints")
        history = json.loads((directory / "training_history.json").read_text(encoding="utf-8"))
        epochs = history["epochs"]
        manifest = json.loads((directory / "run_manifest.json").read_text(encoding="utf-8"))
        if not epochs or len(epochs) != manifest["training_summary"]["epochs_completed"]:
            raise RuntimeError("Training history does not match the completed run")
        record.update({
            "status": "complete",
            "epochs": len(epochs),
            "epoch_seconds": sum(row["epoch_seconds"] for row in epochs),
            "train_samples": manifest["training_summary"]["train_samples"],
            "validation_samples": manifest["training_summary"]["validation_samples"],
            "mean_sampled_gpu_util_percent": mean(row["gpu_util_percent"] for row in samples),
            "peak_sampled_job_gpu_memory_mib": max(row["job_gpu_memory_mib"] for row in samples),
            "peak_sampled_group_rss_sum_kib": max(row["group_rss_sum_kib"] for row in samples),
        })
    except Exception as error:
        record["error"] = str(error)
        raise
    finally:
        record["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
        write_json_atomic(attempt / "resources.json", record)
        if record["status"] == "complete":
            write_json_atomic(path / "completed.json", record)


def summarize(path, jobs):
    runs = []
    for run, recipe, directory, _ in jobs:
        complete = directory / "completed.json"
        latest = complete if complete.is_file() else max(directory.glob("*/resources.json"), default=None)
        if latest is not None:
            record = json.loads(latest.read_text(encoding="utf-8"))
            runs.append({key: value for key, value in record.items() if key != "samples"})
        else:
            runs.append({"status": "pending", "recipe": recipe, "upstream_seed": run.seed})
    for row in runs:
        row["recipe"] = canonical_refiner_name(row["recipe"])
    recipes = {}
    for recipe in dict.fromkeys(row["recipe"] for row in runs):
        times = [row["epoch_seconds"] for row in runs
                 if row["recipe"] == recipe and row["status"] == "complete"]
        recipes[recipe] = {"completed": len(times), "mean_epoch_sum_seconds": mean(times) if times else None,
                           "sd_epoch_sum_seconds": stdev(times) if len(times) > 1 else None}
    write_json_atomic(path / "summary.json", {"runs": runs, "by_recipe": recipes})


def run_campaign(study, path, jobs, preparations, gpu_ids, stop):
    devices = {uuid: {"index": index, "name": name, "uuid": uuid,
                      "driver": driver, "memory_total_mib": int(memory)}
               for index, name, uuid, driver, memory in
               gpu_rows("index,name,uuid,driver_version,memory.total") if index in gpu_ids}
    if len(devices) != len(gpu_ids):
        raise ValueError("Some --gpus IDs do not belong to this host")
    idle = [uuid for uuid in devices if not gpu_jobs(uuid)]
    if not idle:
        raise RuntimeError("The selected GPUs all have CUDA processes")
    print(f"Selected idle GPUs: {[devices[uuid]['index'] for uuid in idle]}", flush=True)
    for run in study.seeds:
        if not study.checkpoint(run).is_file():
            raise FileNotFoundError(study.checkpoint(run))
    write_experiment_manifest(study)
    setup = ["scripts/prepare_data.py", "--config", str(study.path), "--build-processed-caches",
             *[token for split in TRAIN_SPLITS for token in ("--processed-split", split)]]
    execute(setup, path / "prepare_processed.log", stop)
    # Complete feature preparation before timing so extraction cannot compete with training.
    prepare_tasks = [
        Task(f"cache/{run.seed}", partial(execute, command, path / f"prepare_seed{run.seed}.log",
                                         stop), gpu=True)
        for run, command in preparations]
    if not run_tasks(prepare_tasks, idle):
        return 1

    write_json_atomic(path / "host.json", {
        "hostname": platform.node(), "platform": platform.platform(), "python": platform.python_version(),
        "torch": version("torch"), "cpu_affinity": sorted(os.sched_getaffinity(0)),
        "thread_env": THREAD_ENV, "gpus": list(devices.values()),
    })
    seed, = study.downstream_seeds
    tasks = [
        Task(f"{recipe}/seed{run.seed}", partial(
            run_training, study, run, recipe, seed, command, directory, devices, stop),
            gpu=True, priority=study.refiners["recipes"].index(recipe))
        for run, recipe, directory, command in jobs if not (directory / "completed.json").is_file()]
    return 0 if run_tasks(tasks, idle) else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", nargs="+", metavar="ID", help="Physical nvidia-smi GPU indices")
    parser.add_argument("--dry-run", action="store_true", help="Print the plan without accessing GPUs or writing outputs")
    args = parser.parse_args(argv)
    study = load_study_config(CONFIG)
    seed, = study.downstream_seeds
    path = study.output_directory / "timing"
    preparations = [(run, cache_command(study, run)) for run in study.seeds]
    jobs = [(run, recipe, path / refiner_output_id(recipe) / run.output_name, train_command(study, run, recipe, seed))
            for recipe in study.refiners["recipes"] for run in study.seeds]
    if args.dry_run:
        print(f"Output: {study.output_directory}")
        for run, command in preparations:
            print(f"Checkpoint: {study.checkpoint(run)}")
            print(f"PREPARE: {shlex.join(command)}")
        for _, _, _, command in jobs:
            print(f"TRAIN: {shlex.join(command)}")
        return 0
    if not args.gpus or len(set(args.gpus)) != len(args.gpus):
        parser.error("Training needs unique physical GPU IDs in --gpus")

    import fcntl

    stop = Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    path.mkdir(parents=True, exist_ok=True)
    with (path / ".launcher.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.exit(1, "This timing campaign already has an active launcher.\n")
        try:
            if all((directory / "completed.json").is_file() for _, _, directory, _ in jobs):
                print("All timing runs are complete.", flush=True)
                return 0
            return run_campaign(study, path, jobs, preparations, args.gpus, stop)
        finally:
            summarize(path, jobs)


if __name__ == "__main__":
    raise SystemExit(main())
