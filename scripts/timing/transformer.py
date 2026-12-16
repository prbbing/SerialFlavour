#!/usr/bin/env python3
"""Measure paired 3M Transformer training runs on three exclusive GPUs."""

from __future__ import annotations

import argparse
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
import sys
from threading import Event

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.timing.resources import SAMPLE_SECONDS, THREAD_ENV, execute, gpu_jobs, gpu_rows
from src.pipeline.experiment_config import load_study_config, write_experiment_manifest
from src.pipeline.data import write_json_atomic
from src.runtime.scheduler import Job, schedule

CONFIG_DIR = ROOT / "scripts/timing/configs"
ALLOCATIONS = ("a075_b025", "a100_b000")


def prepare_command(study):
    return ["scripts/prepare_data.py", "--config", str(study.path), "--build-processed-caches",
            "--processed-split", "a_train", "--processed-split", "a_val"]


def train_command(study, seed):
    return ["scripts/train_upstream.py", "--config", str(study.path), "--seed", str(seed),
            "--patience", str(study.upstream["training"]["epochs"])]


def training_record(study, run, stop, directory, allocation, gpu_info, gpu):
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    attempt = directory / stamp
    model_dir = study.upstream_directory(run)
    if model_dir.exists():
        attempt.mkdir(parents=True)
        model_dir.rename(attempt / "previous_transformer")

    samples = []
    record = {
        "status": "failed", "allocation": allocation, "seed": run.seed,
        "config_sha256": study.source_sha256, "gpu": gpu_info[gpu],
        "started_at_utc": stamp, "sample_interval_seconds": SAMPLE_SECONDS,
        "samples": samples,
    }
    try:
        record.update(execute(train_command(study, run.seed), attempt / "train.log",
                              stop, gpu, samples=samples))
        if not any(sample["job_gpu_memory_mib"] for sample in samples):
            raise RuntimeError("No CUDA memory use was observed for the trainer")
        if not (study.checkpoint(run).is_file() and (model_dir / "last.pt").is_file()):
            raise RuntimeError("Training did not produce both checkpoints")
        epochs = json.loads((model_dir / "training_history.json").read_text(encoding="utf-8"))["epochs"]
        manifest = json.loads((model_dir / "run_manifest.json").read_text(encoding="utf-8"))
        training = manifest["training_summary"]
        if len(epochs) != training["epochs_completed"] or len(epochs) != study.upstream["training"]["epochs"]:
            raise RuntimeError("Incomplete Transformer training history")
        record.update({
            "status": "complete", "epochs": len(epochs),
            "epoch_seconds": sum(row["epoch_seconds"] for row in epochs),
            "train_samples": training["train_samples"],
            "validation_samples": training["validation_samples"],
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
            write_json_atomic(directory / "completed.json", record)


def timing_directory(output, allocation, run):
    return output / allocation / run.output_name


def summarize(output, studies):
    results = {}
    for allocation, study in studies.items():
        runs = {}
        for run in study.seeds:
            directory = timing_directory(output, allocation, run)
            complete = directory / "completed.json"
            latest = complete if complete.is_file() else max(directory.glob("*/resources.json"), default=None)
            row = json.loads(latest.read_text(encoding="utf-8")) if latest else {"status": "pending"}
            row.pop("samples", None)
            runs[str(run.seed)] = row
        times = [row["epoch_seconds"] for row in runs.values() if row["status"] == "complete"]
        results[allocation] = {
            "runs": runs, "completed": len(times),
            "mean_epoch_sum_seconds": mean(times) if times else None,
            "sd_epoch_sum_seconds": stdev(times) if len(times) > 1 else None,
        }
    first, second = (results[key]["runs"] for key in ALLOCATIONS)
    deltas = {seed: second[seed]["epoch_seconds"] - row["epoch_seconds"]
              for seed, row in first.items()
              if row["status"] == second[seed]["status"] == "complete"}
    write_json_atomic(output / "summary.json", {
        "by_allocation": results, "paired_100_0_minus_75_25_seconds": deltas,
    })


def build_tasks(studies, output, devices, assignment, stop):
    tasks = []
    for priority, (allocation, study) in enumerate(studies.items()):
        for run in study.seeds:
            directory = timing_directory(output, allocation, run)
            if (directory / "completed.json").is_file():
                continue
            # The second allocation can start on this seed's GPU as soon as it frees.
            after = () if priority == 0 else tuple(
                task.name for task in tasks if task.name == f"{ALLOCATIONS[0]}/{run.seed}")
            tasks.append(Job(
                f"{allocation}/{run.seed}", (),
                partial(training_record, study, run, stop, directory, allocation, devices),
                pinned_gpu=assignment[str(run.seed)],
                after_finished=after,
            ))
    return tasks


def run_campaign(studies, output, gpu_ids, stop):
    devices = {index: {"index": index, "uuid": uuid, "name": name, "driver": driver,
                       "memory_total_mib": int(memory)}
               for index, uuid, name, driver, memory in
               gpu_rows("index,uuid,name,driver_version,memory.total")}
    if any(index not in devices for index in gpu_ids):
        raise ValueError("Some --gpus IDs do not belong to this host")
    selected = [devices[index] for index in gpu_ids]
    assignment = {str(run.seed): gpu["uuid"]
                  for run, gpu in zip(studies[ALLOCATIONS[0]].seeds, selected, strict=True)}
    setup = output / "gpu_assignment.json"
    if setup.is_file() and json.loads(setup.read_text(encoding="utf-8")) != assignment:
        raise ValueError("Use the original --gpus order to resume the paired runs")
    devices_by_uuid = {gpu["uuid"]: gpu for gpu in selected}
    tasks = build_tasks(studies, output, devices_by_uuid, assignment, stop)
    if not tasks:
        return 0
    required = [uuid for uuid in assignment.values() if any(task.pinned_gpu == uuid for task in tasks)]
    busy = [devices_by_uuid[uuid]["index"] for uuid in required if gpu_jobs(uuid)]
    if busy:
        raise RuntimeError(f"Waiting for free benchmark GPUs: occupied indices {busy}")

    write_json_atomic(setup, assignment)
    write_json_atomic(output / "host.json", {
        "hostname": platform.node(), "platform": platform.platform(), "python": platform.python_version(),
        "torch": version("torch"), "cpu_affinity": sorted(os.sched_getaffinity(0)),
        "thread_env": THREAD_ENV, "gpus": selected,
    })
    for allocation, study in studies.items():
        if any(task.name.startswith(f"{allocation}/") for task in tasks):
            write_experiment_manifest(study)
            execute(prepare_command(study), output / f"prepare_{allocation}.log", stop)
    return int(any(s != "ok" for s in schedule(tasks, required).values()))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", nargs=3, metavar="ID",
                        help="Three physical nvidia-smi GPU indices, in seed 1/2/3 order")
    parser.add_argument("--dry-run", action="store_true", help="Print the plan without accessing GPUs or writing outputs")
    args = parser.parse_args(argv)
    studies = {a: load_study_config(CONFIG_DIR / f"transformer_{a}.json")
               for a in ALLOCATIONS}
    output = studies[ALLOCATIONS[0]].output_directory.parent / "timing"
    if args.dry_run:
        print(f"Summary: {output / 'summary.json'}")
        for study in studies.values():
            print(f"Output: {study.output_directory}")
            print(f"PREPARE: {shlex.join(prepare_command(study))}")
            for index, run in enumerate(study.seeds):
                device = f"GPU {args.gpus[index]}" if args.gpus else f"GPU slot {index + 1}"
                print(f"TRAIN [{device}]: {shlex.join(train_command(study, run.seed))}")
        return 0
    if args.gpus is None or len(set(args.gpus)) != 3:
        parser.error("Training requires three distinct physical --gpus IDs")

    if not sys.platform.startswith("linux"):
        parser.error("GPU benchmarks require Linux, nvidia-smi, ps and GNU time")
    import fcntl

    stop = Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".launcher.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.exit(1, "This timing campaign already has an active launcher.\n")
        try:
            return run_campaign(studies, output, args.gpus, stop)
        finally:
            summarize(output, studies)


if __name__ == "__main__":
    raise SystemExit(main())
