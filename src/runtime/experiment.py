"""Build one dependency graph per experiment using the existing stage CLIs."""
import json
import os
from pathlib import Path
import shutil
import signal
from uuid import uuid4
import subprocess
import sys
from functools import partial
from statistics import mean, stdev

from src.pipeline.data import write_json_atomic

ROOT = Path(__file__).resolve().parents[2]


def execute(command, gpu, stream, stop):
    with subprocess.Popen(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT,
                          start_new_session=os.name == "posix",
                          env=dict(os.environ, CUDA_VISIBLE_DEVICES=gpu)) as process:
        while process.poll() is None:
            if stop.wait(0.5):
                if os.name == "posix":
                    try:
                        os.killpg(process.pid, signal.SIGTERM)
                        process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                else:
                    process.terminate()
                raise InterruptedError("Run interrupted")
        return process.returncode


def run_stage(study, options, name, script, args, checkpoint, gpu):
    log = study.output_directory / "logs" / f"{name}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    if options.stop.is_set():
        raise InterruptedError("Run interrupted")
    if checkpoint is not None:
        output = checkpoint.parent
        # Only archive partial directories previously claimed by this launcher.
        ticket = log.with_suffix(".pending")
        # A resumable trainer validates its own configuration and data before writing.
        if output.exists() and not checkpoint.is_file():
            if not ticket.exists() or ticket.read_text() != study.source_sha256:
                raise FileExistsError(f"Unmanaged partial output preserved at {output}")
            archive = study.output_directory / "interrupted" / f"{name}_{uuid4().hex}"
            archive.parent.mkdir(parents=True, exist_ok=True)
            output.rename(archive)
        ticket.write_text(study.source_sha256)
    command = [sys.executable, f"scripts/{script}.py", "--config", str(study.path), *map(str, args)]
    cache_stage = script in ("prepare_data", "generate_cache")
    retries = options.cache_retries if cache_stage else 0
    with log.open("a", encoding="utf-8") as stream:
        for attempt in range(retries + 1):
            if cache_stage:
                for directory in (study.data["processed_cache_dir"], study.cache["root"],
                                  study.cache["graph_root"]):
                    path = Path(directory)
                    while not path.exists():
                        path = path.parent
                    if shutil.disk_usage(path).free < options.min_free_gib * 2**30:
                        raise OSError(f"Insufficient free space at {path}")
            device = f"GPU {gpu}" if gpu else "CPU"
            print(f"{device}, attempt {attempt + 1}: {command}", file=stream, flush=True)
            code = execute(command, gpu, stream, options.stop)
            if code == 0:
                if checkpoint is not None:
                    ticket.unlink(missing_ok=True)
                return
    raise RuntimeError(f"exit {code}, see {log}")


def ensure_table(study, options, name, run, splits, args, gpu):
    from src.pipeline.feature_cache import FeatureCaches
    caches = FeatureCaches(study, run)
    if not all((caches.directory(split) / "manifest.json").is_file() for split in splits):
        run_stage(study, options, name, "generate_cache", (*args, "--no-graph"), None, gpu)


def aggregate_upstream(study, gpu):
    scans = [json.loads((study.upstream_evaluation_directory(run) / "rejection_scan.json")
                        .read_text(encoding="utf-8"))["curves"] for run in study.seeds]
    curves = []
    for rows in zip(*scans, strict=True):
        key = ("signal", "background", "target_signal_efficiency")
        point = {k: rows[0][k] for k in key}
        if any(any(row[k] != point[k] for k in key) for row in rows):
            raise ValueError("Inconsistent rejection grids")
        values = [row["upstream_rejection"] for row in rows]
        finite = [v for v in values if v is not None]
        curves.append(dict(point, per_seed=values, finite_seeds=len(finite),
                           mean=mean(finite) if finite else None,
                           sample_sd=stdev(finite) if len(finite) > 1 else None))
    write_json_atomic(study.evaluation_results_directory / "upstream_rejection_mean.json",
                      {"seeds": [run.seed for run in study.seeds], "curves": curves})


def problem(error, gpu):
    raise RuntimeError(str(error))


def plan(study, options, owned=(), *, pending_parents=None):
    """Skip verified outputs before scheduling any cache or training work."""
    from src.models.downstream_refiners import refiner_type
    from .scheduler import Job
    from .preflight import current_summary, evaluated, trained, upstream_hash
    from .workspace import release
    from src.pipeline.experiment_config import GRAPH_RECIPES

    mode = options.mode
    downstream = study.data["sizes"]["b_train"] > 0 and mode != "upstream-only"
    if mode == "downstream-only" and not downstream:
        raise ValueError("downstream-only requires B-train")
    if study.upstream_from and mode in ("full", "upstream-only"):
        raise ValueError("Cannot train the upstream of a frozen-parent configuration")
    train_up = not study.upstream_from and mode in ("auto", "full", "upstream-only")
    train_down = downstream and mode != "evaluate-only"
    recipes = study.refiners["recipes"] if downstream else ()
    jobs, cleanup = [], []
    required = set()
    readers = {"a": [], "b": [], "y": []}
    results = {key: [] for key in (None, *recipes)}

    def add(name, deps, script, *args, checkpoint=None, gpu_group=None):
        action = partial(run_stage, study, options, name, script, args, checkpoint)
        jobs.append(Job(name, tuple(deps), action, gpu_group=gpu_group,
                        cpu_only=script == "prepare_data" and getattr(options, "serial_prepare", False)))
        return name

    def prune(kind, splits, consumers, run=None):
        if owned and consumers:
            name = f"prune_{kind}_{splits[0]}" + (f"_{run.seed}" if run else "")
            cleanup.append(Job(name, (), partial(release, owned, kind, splits, run),
                               after_finished=tuple(consumers)))

    for run in study.seeds:
        seed = run.seed
        args = ("--seed", seed)
        try:
            digest = upstream_hash(study, run, evaluation_only=mode == "evaluate-only",
                                   reuse=mode == "downstream-only")
            if not digest and not train_up and not options.dry_run and seed not in (pending_parents or {}):
                raise FileNotFoundError(f"Missing complete upstream: {study.checkpoint(run)}")
        except (ValueError, OSError, KeyError) as exc:
            name = f"invalid_upstream_{seed}"
            jobs.append(Job(name, (), partial(problem, exc)))
            for group in results.values():
                group.append(name)
            continue

        parent = "prepare"
        if not digest and train_up:
            required.update(("a_train", "a_val"))
            parent = add(f"upstream_{seed}", ["prepare"], "train_upstream", *args,
                         "--skip-complete", checkpoint=study.upstream_directory(run) / "last.pt")
            readers["a"].append(parent)

        # A failed refiner must not block the Transformer or another recipe.
        seed_start = len(jobs)
        requests = set()
        consumers = {key: [] for key in ("b", "b_graph", "y", "y_graph")}

        def features(group, graph=False):
            requests.add((group, graph))
            return f"cache_{group}{'_graph' if graph else ''}_{seed}"

        if not evaluated(study, run, digest):
            task = add(f"evaluate_upstream_{seed}", [features("y")], "evaluate", *args,
                       "--model", "upstream")
            consumers["y"].append(task)
            results[None].append(task)

        for recipe in recipes:
            graph = recipe in GRAPH_RECIPES
            training, missing = [], []
            for ds in study.downstream_seeds:
                name = f"{recipe}_{seed}_{ds}"
                try:
                    ready = trained(study, run, recipe, ds, digest)
                    if not ready and mode == "evaluate-only":
                        # Evaluation only needs best weights, including archived runs.
                        model = study.downstream_directory(run, recipe, ds)
                        refiner = refiner_type(recipe)
                        ready = ((model / refiner.best_checkpoint).is_file()
                                 and not (model / refiner.last_checkpoint).exists())
                        if not options.dry_run and not ready:
                            raise FileNotFoundError(model)
                    if ready and evaluated(study, run, digest, recipe, ds):
                        continue
                except (ValueError, OSError, KeyError) as exc:
                    jobs.append(Job(name, (), partial(problem, exc)))
                    results[recipe].append(name)
                    continue
                if train_down and not ready:
                    directory = study.downstream_directory(run, recipe, ds)
                    workers = getattr(options, "downstream_workers", 1)
                    if graph and getattr(options, "graph_workers", None) is not None:
                        workers = options.graph_workers
                    group = f"{recipe}_{seed}_batch{len(training) // workers}" if workers > 1 else None
                    training.append(add(name, [features("b", graph)], "train_downstream", *args,
                                        "--recipe", recipe, "--downstream-seed", ds, "--skip-complete",
                                        gpu_group=group,
                                        checkpoint=directory / refiner_type(recipe).last_checkpoint))
                missing.append(ds)
            if not missing:
                continue
            consumers["b"].extend(training)
            if graph:
                consumers["b_graph"].extend(training)
            selected = [arg for ds in missing for arg in ("--downstream-seed", ds)]
            task = add(f"evaluate_{recipe}_{seed}", [features("y", graph), *training],
                       "evaluate", *args, "--model", "downstream", "--recipe", recipe, *selected)
            results[recipe].append(task)
            consumers["y"].append(task)
            if graph:
                consumers["y_graph"].append(task)

        for group, splits in (("b", ("b_train", "b_val")), ("y", ("y_test",))):
            graph = (group, True) in requests
            if not graph and (group, False) not in requests:
                continue
            required.update(splits)
            # Publish structured and graph fields in one Transformer pass.
            # If graph storage fails, retry structured features independently.
            flags = [arg for split in splits for arg in ("--split", split)]
            name = f"cache_{group}_{seed}"
            if graph:
                graph_job = features(group, True)
                add(graph_job, [parent], "generate_cache", *args, *flags)
                readers[group].append(graph_job)
                if (group, False) in requests:
                    action = partial(ensure_table, study, options, name, run, splits, args + tuple(flags))
                    jobs.append(Job(name, (parent,), action, after_finished=(graph_job,)))
                    readers[group].append(name)
            else:
                readers[group].append(add(name, [parent], "generate_cache", *args, *flags, "--no-graph"))
            prune("pair_graph", splits, consumers[group + "_graph"], run)
            prune("frozen_features", splits, consumers[group], run)
        # Prefer consuming this seed's cache before opening the next seed's.
        jobs[seed_start:] = sorted(jobs[seed_start:], key=lambda job: not job.name.startswith("cache_"))

    for group, splits in (("a", ("a_train", "a_val")), ("b", ("b_train", "b_val")), ("y", ("y_test",))):
        prune("processed", splits, readers[group])
    if required:
        flags = [arg for split in sorted(required) for arg in ("--processed-split", split)]
        if getattr(options, "workers", None) is not None:
            flags.extend(["--workers", options.workers])
        add("prepare", (), "prepare_data", "--build-processed-caches", *flags)
        jobs.insert(0, jobs.pop())

    root = study.evaluation_results_directory
    scans = [study.upstream_evaluation_directory(r) / "rejection_scan.json" for r in study.seeds]
    if results[None] or not current_summary(root / "upstream_rejection_mean.json", scans):
        jobs.append(Job("aggregate_upstream", tuple(results[None]), partial(aggregate_upstream, study)))
    for recipe in recipes:
        sources = [study.evaluation_directory(r, recipe, ds) / "rejection_comparison.json"
                   for r in study.seeds for ds in study.downstream_seeds]
        summary = root / recipe / "rejection_comparison_upstream_seed_mean.json"
        means = [src.parent.parent / "rejection_comparison_downstream_seed_mean.json" for src in sources]
        if results[recipe] or not current_summary(summary, sources) or not all(p.is_file() for p in means):
            add(f"aggregate_{recipe}", results[recipe], "evaluate", "--recipe", recipe,
                "--aggregate-upstream-seeds")
    jobs.sort(key=lambda job: 0 if job.name == "prepare" else
              1 if job.name.startswith("upstream_") else 2)
    return cleanup + jobs
