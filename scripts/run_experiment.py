#!/usr/bin/env python3
"""Run one experiment or a collection of independent experiments."""
import argparse
import json
import os
from pathlib import Path
import sys
import signal
from threading import Event

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.pipeline.data import write_json_atomic
from src.pipeline.experiment_config import DEFAULT_EXPERIMENT_CONFIG, load_study_config
from src.runtime.experiment import plan
from src.runtime.scheduler import schedule
from src.runtime.workspace import reserve


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, action="append", help="JSON file or directory, repeatable")
    parser.add_argument("--mode", choices=["auto", "full", "upstream-only", "downstream-only",
                                          "evaluate-only"], default="auto")
    parser.add_argument("--gpus", nargs="+", default=os.getenv("GPU_SLOTS", "0").split())
    parser.add_argument("--workers", type=int, help="Preprocessing workers")
    parser.add_argument("--downstream-workers", type=int, default=1,
                        help="Concurrent seeds per GPU for one upstream seed and recipe")
    parser.add_argument("--graph-workers", type=int,
                        help="Override concurrent downstream seeds per GPU for graph recipes")
    parser.add_argument("--serial-prepare", action="store_true",
                        help="Use one dedicated CPU slot for all data preparation jobs")
    parser.add_argument("--min-free-gib", type=int, default=0)
    parser.add_argument("--cache-retries", type=int, default=1)
    parser.add_argument("--keep-cache", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--shared-queue", action="store_true",
                        help="Share GPU slots across configurations, respecting per-seed parent dependencies")
    options = parser.parse_args()
    if options.graph_workers is not None and options.graph_workers < 1:
        parser.error("--graph-workers must be positive")
    if options.downstream_workers < 1:
        parser.error("--downstream-workers must be positive")
    options.stop = Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: options.stop.set())
    if not options.gpus or not all(g.isdecimal() for g in options.gpus):
        parser.error("Provide numeric GPU slots")
    if min(options.min_free_gib, options.cache_retries) < 0:
        parser.error("Disk and retry limits must be nonnegative")
    inputs = options.config or [Path(os.getenv("POST_REFINE_EXPERIMENT_CONFIG") or DEFAULT_EXPERIMENT_CONFIG)]
    paths = []
    for path in inputs:
        files = sorted(path.rglob("*.json")) if path.is_dir() else [path]
        if not files:
            parser.error(f"No experiments in {path}")
        paths.extend(files)
    failures = []
    # Resolve selected parents before frozen children without adding unrequested jobs.
    def order(path):
        try:
            experiment = json.loads(path.read_text(encoding="utf-8"))["experiment"]
            return bool(experiment.get("upstream_from"))
        except (ValueError, KeyError, OSError, TypeError, AttributeError):
            return False

    ordered = sorted(dict.fromkeys(paths), key=order)
    if options.shared_queue:
        from src.runtime.collection import run_collection
        return run_collection(ordered, options)
    for path in ordered:
        if options.stop.is_set():
            return 130
        try:
            study = load_study_config(path)
            print(f"{path} -> {study.output_directory} | GPUs {options.gpus}")
            if options.dry_run:
                jobs = plan(study, options)
                print(f"{len(jobs)} jobs")
                print("JetSet:", study.data["train_file"], "splits:", study.data["sizes"])
                print("Upstream source:", study.upstream_from or study.study_name)
                for job in jobs:
                    print(job.name, "<-", ", ".join(job.requires))
                continue
            if study.upstream_from or options.mode in ("downstream-only", "evaluate-only"):
                if not any(study.checkpoint(run).is_file() for run in study.seeds):
                    raise FileNotFoundError(f"No upstream checkpoints under {study.checkpoint(study.seeds[0]).parent.parent}")
            with reserve(study, cleanup=not options.keep_cache) as owned:
                jobs = plan(study, options, owned)
                if not jobs:
                    print("All configured results are complete.")
                    continue
                status = schedule(jobs, options.gpus)
                write_json_atomic(study.output_directory / "logs" / "status.json", status)
                failures.extend(f"{path}: {name}: {state}" for name, state in status.items()
                                if state != "ok")
        except Exception as error:
            failures.append(f"{path}: {error}")
    if options.stop.is_set():
        return 130
    if failures:
        print("\nFailed or blocked:\n" + "\n".join(failures), file=sys.stderr)
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
