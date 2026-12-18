"""Schedule multiple experiments on one set of GPU slots."""
from contextlib import ExitStack
from dataclasses import replace
import sys

from src.pipeline.data import write_json_atomic
from src.pipeline.experiment_config import load_study_config
from .experiment import plan
from .scheduler import schedule
from .workspace import reserve


def qualify(jobs, prefix, parents):
    """Connect each frozen feature producer to its own Transformer seed."""
    for job in jobs:
        deps = tuple(prefix + key for key in job.requires)
        if job.name.startswith("cache_"):
            seed = int(job.name.rsplit("_", 1)[1])
            if seed in parents:
                deps += (parents[seed],)
        yield replace(job, name=prefix + job.name, requires=deps,
                      gpu_group=prefix + job.gpu_group if job.gpu_group else None,
                      after_finished=tuple(prefix + key for key in job.after_finished))


def run_collection(paths, options, *, initial_jobs=(), producers=None):
    """Plan parents first. Hold output locks until all consumers have drained."""
    producers = dict(producers or {})
    groups, failures = {}, []
    jobs = list(initial_jobs)
    with ExitStack() as stack:
        for index, path in enumerate(paths):
            if options.stop.is_set():
                return 130
            try:
                study = load_study_config(path)
                prefix = f"{index}/{study.study_name}/"
                owned = () if options.dry_run else stack.enter_context(
                    reserve(study, cleanup=not options.keep_cache))
                parents = {run.seed: producers[study.checkpoint(run)] for run in study.seeds
                           if study.upstream_from and study.checkpoint(run) in producers}
                planned = plan(study, options, owned, pending_parents=parents)
                batch = list(qualify(planned, prefix, parents))
                names = {job.name for job in planned}
                if not study.upstream_from:
                    for run in study.seeds:
                        key = f"upstream_{run.seed}"
                        if key in names:
                            producers[study.checkpoint(run)] = prefix + key
                print(f"{path} -> {study.output_directory} | {len(batch)} jobs")
                if batch:
                    groups[prefix] = study.output_directory
                    jobs.extend(batch)
            except Exception as error:
                failures.append(f"{path}: {error}")
                print(failures[-1], file=sys.stderr, flush=True)
        if options.dry_run:
            for job in jobs:
                print(job.name, "<-", ", ".join(job.requires))
        elif jobs:
            status = schedule(jobs, options.gpus)
            for prefix, root in groups.items():
                result = {key[len(prefix):]: state for key, state in status.items()
                          if key.startswith(prefix)}
                write_json_atomic(root / "logs" / "status.json", result)
            failures.extend(f"{key}: {state}" for key, state in status.items() if state != "ok")
    if options.stop.is_set():
        return 130
    if failures:
        print("Failed or blocked:\n" + "\n".join(failures), file=sys.stderr)
    return int(bool(failures))
