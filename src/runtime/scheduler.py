"""Run ready jobs on available GPU slots. Optional CPU preparation jobs share one separate slot."""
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
    gpu_group: str | None = None
    cpu_only: bool = False


def _run_group(batch, gpu):
    # The outer scheduler holds the slot until every subprocess has exited.
    def run(job):
        try:
            job.action(gpu)
            return "ok"
        except Exception as error:
            return f"failed: {error}"

    if len(batch) == 1:
        return [run(batch[0])]
    with ThreadPoolExecutor(max_workers=len(batch)) as pool:
        return list(pool.map(run, batch))


def schedule(jobs, slots):
    pending = {job.name: job for job in jobs}
    if len(pending) != len(jobs) or not slots:
        raise ValueError("Expected unique job names and at least one slot")
    free = list(reversed(slots))
    cpu_available = any(job.cpu_only for job in jobs)
    groups = {}
    for job in jobs:
        if job.cpu_only and (job.pinned_gpu is not None or job.gpu_group is not None):
            raise ValueError("CPU jobs cannot reserve a GPU")
        if job.gpu_group is not None:
            batch = groups.setdefault(job.gpu_group, [])
            if batch and (batch[0].requires, batch[0].after_finished, batch[0].pinned_gpu) != (
                    job.requires, job.after_finished, job.pinned_gpu):
                raise ValueError(f"Incompatible jobs in {job.gpu_group}")
            batch.append(job)
    running, status = {}, {}
    with ThreadPoolExecutor(max_workers=len(slots) + int(cpu_available)) as pool:
        while pending or running:
            previous = len(pending)
            for name, job in list(pending.items()):
                if not (cpu_available if job.cpu_only else free):
                    continue
                if name not in pending:
                    continue
                if not all(key in status for key in (*job.requires, *job.after_finished)):
                    continue
                if job.pinned_gpu is not None and job.pinned_gpu not in free:
                    continue
                del pending[name]
                if any(status[key] != "ok" for key in job.requires):
                    status[name] = "blocked"
                    continue
                if job.cpu_only:
                    cpu_available = False
                    gpu = ""  # Hide CUDA devices from the preparation process.
                else:
                    gpu = job.pinned_gpu if job.pinned_gpu is not None else free[-1]
                    free.remove(gpu)
                batch = groups.get(job.gpu_group, [job])
                for member in batch:
                    pending.pop(member.name, None)
                    device = f"GPU {gpu}" if gpu else "CPU"
                    print(f"{device} | {member.name}", flush=True)
                running[pool.submit(_run_group, batch, gpu)] = (batch, gpu)
            if not running:
                if pending and len(pending) < previous:
                    continue
                if pending:
                    raise ValueError(f"Unresolved dependencies: {list(pending)}")
                break
            for future in wait(running, return_when=FIRST_COMPLETED).done:
                batch, gpu = running.pop(future)
                if batch[0].cpu_only:
                    cpu_available = True
                else:
                    free.append(gpu)
                for member, result in zip(batch, future.result(), strict=True):
                    status[member.name] = result
                    if result != "ok":
                        print(member.name, result, flush=True)
    return status
