"""Run ready jobs on available GPU slots. Each job owns one slot."""
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class Job:
    name: str
    requires: tuple[str, ...]
    action: Callable[[str], None]
    pinned_gpu: str | None = None
    after_finished: tuple[str, ...] = ()


def schedule(jobs, slots):
    pending = {job.name: job for job in jobs}
    if len(pending) != len(jobs) or not slots:
        raise ValueError("Expected unique job names and at least one slot")
    free = list(reversed(slots))
    running, status = {}, {}
    with ThreadPoolExecutor(max_workers=len(slots)) as pool:
        while pending or running:
            previous = len(pending)
            for name, job in list(pending.items()):
                if not free:
                    break
                if not all(key in status for key in (*job.requires, *job.after_finished)):
                    continue
                if job.pinned_gpu is not None and job.pinned_gpu not in free:
                    continue
                del pending[name]
                if any(status[key] != "ok" for key in job.requires):
                    status[name] = "blocked"
                    continue
                gpu = job.pinned_gpu if job.pinned_gpu is not None else free[-1]
                free.remove(gpu)
                print(f"GPU {gpu} | {name}", flush=True)
                running[pool.submit(job.action, gpu)] = (name, gpu)
            if not running:
                if pending and len(pending) < previous:
                    continue
                if pending:
                    raise ValueError(f"Unresolved dependencies: {list(pending)}")
                break
            for future in wait(running, return_when=FIRST_COMPLETED).done:
                name, gpu = running.pop(future)
                free.append(gpu)
                try:
                    future.result()
                    status[name] = "ok"
                except Exception as error:
                    status[name] = f"failed: {error}"
                    print(name, status[name], flush=True)
    return status
