"""Run dependent CPU and GPU jobs and capture subprocess logs."""

from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass
from functools import partial
import os
from pathlib import Path
import shlex
import subprocess
from subprocess import CalledProcessError
import sys
import time
from typing import Callable

from src.parallel_refine.cache_workspace import PRIVATE_CACHE_ENV

ROOT = Path(__file__).resolve().parents[2]
MIN_FREE_GIB = 200


@dataclass(frozen=True)
class Task:
    name: str
    action: Callable
    after: tuple[str, ...] = ()
    gpu: bool = False
    cache_build: bool = False
    command: list[str] | None = None
    priority: int = 0
    after_finished: tuple[str, ...] = ()
    pinned_gpu: str | None = None


def run_command(command, gpu, log_path, python=sys.executable, *, private_cache=False):
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "" if gpu is None else str(gpu)}
    if private_cache:
        env[PRIVATE_CACHE_ENV] = "1"
    if "--downstream-seed" in command:
        env.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    full = [python, *command]
    log_path.parent.mkdir(parents=True, exist_ok=True)
    device = "CPU" if gpu is None else f"GPU {gpu}"
    print(f"{device}: {shlex.join(full)} (log: {log_path})", flush=True)
    with log_path.open("a", encoding="utf-8") as log:
        log.write(f"\nCOMMAND: {shlex.join(full)}\n")
        log.flush()
        subprocess.run(full, cwd=ROOT, env=env, stdout=log,
                       stderr=subprocess.STDOUT, check=True)


run_private_command = partial(run_command, private_cache=True)


def run_tasks(tasks, gpus):
    # Prefer the highest-priority ready task, then training over another cache build.
    pending = {task.name: task for task in sorted(tasks, key=task_queue_order)}
    free_gpus = list(gpus)
    cpu_free = True
    active = {}
    outcomes = {}
    with ThreadPoolExecutor(max_workers=len(gpus) + 1) as pool:
        while pending or active:
            progressed = False
            for name, task in list(pending.items()):
                if any(dep not in outcomes for dep in (*task.after, *task.after_finished)):
                    continue
                if any(not outcomes[dep] for dep in task.after):
                    print(f"Blocked by failed dependency: {name}", file=sys.stderr, flush=True)
                    outcomes[name] = False
                elif task.gpu and free_gpus and (task.pinned_gpu is None or task.pinned_gpu in free_gpus):
                    gpu = task.pinned_gpu if task.pinned_gpu is not None else free_gpus[0]
                    free_gpus.remove(gpu)
                    active[pool.submit(task.action, gpu)] = (name, gpu)
                elif not task.gpu and cpu_free:
                    cpu_free = False
                    active[pool.submit(task.action)] = (name, None)
                else:
                    continue
                del pending[name]
                progressed = True
            if not active:
                if pending and not progressed:
                    raise RuntimeError(f"Unresolved task dependencies: {list(pending)}")
                continue
            completed, _ = wait(active, return_when=FIRST_COMPLETED)
            for future in completed:
                name, gpu = active.pop(future)
                if gpu is None:
                    cpu_free = True
                else:
                    free_gpus.append(gpu)
                error = future.exception()
                outcomes[name] = error is None
                if error is not None:
                    print(f"Failed {name}: {error}", file=sys.stderr, flush=True)
    return all(outcomes.values())


def task_queue_order(task):
    return task.priority, task.cache_build


def cache_filesystem(directory):
    """Find the mount even before the private cache directory is created."""
    directory = Path(directory).resolve()
    while not directory.exists() and directory != directory.parent:
        directory = directory.parent
    return directory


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
