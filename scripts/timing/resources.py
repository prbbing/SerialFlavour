"""Linux process-group and GPU measurements for isolated training runs."""
from contextlib import contextmanager
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[2]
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
