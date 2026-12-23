"""Record Linux host counters and per-process GPU samples until a runner exits."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import shutil
import subprocess
import time


def process(pid):
    root = Path("/proc") / str(pid)
    try:
        stat = (root / "stat").read_text().rsplit(")", 1)[1].split()
        if stat[0] == "Z":
            return None
        io = dict(line.split(": ") for line in (root / "io").read_text().splitlines())
        return dict(pid=pid, state=stat[0], start=stat[19], cpu_ticks=int(stat[11]) + int(stat[12]),
                    rss_pages=int(stat[21]), read_bytes=int(io["read_bytes"]),
                    write_bytes=int(io["write_bytes"]), major_faults=int(stat[9]),
                    name=(root / "comm").read_text().strip())
    except (OSError, IndexError, KeyError):
        return None


def descendants(pid):
    stack = [pid]
    seen = set()
    while stack:
        current = stack.pop()
        if current in seen:
            continue
        seen.add(current)
        entry = process(current)
        if entry:
            yield entry
            for path in Path(f"/proc/{current}/task").glob("*/children"):
                try:
                    stack.extend(map(int, path.read_text().split()))
                except OSError:
                    pass


def sample(pid, disk):
    row = {"time": datetime.now().astimezone().isoformat(timespec="seconds"),
           "monotonic_s": time.monotonic(), "runner": pid,
           "processes": list(descendants(pid)), "free_bytes": shutil.disk_usage(disk).free,
           "cpu_ticks": list(map(int, Path("/proc/stat").read_text().splitlines()[0].split()[1:])),
           "memory_kib": {}, "disks": {}}
    for line in Path("/proc/meminfo").read_text().splitlines():
        key, value = line.split(":")
        if key in ("MemAvailable", "SwapFree", "Cached", "Dirty", "MemTotal"):
            row["memory_kib"][key] = int(value.split()[0])
    for line in Path("/proc/diskstats").read_text().splitlines():
        fields = line.split()
        if fields[2].startswith(("sd", "nvme", "vd", "dm-")):
            row["disks"][fields[2]] = list(map(int, fields[3:14]))
    commands = {
        "gpu": ["--query-gpu=index,utilization.gpu,memory.used,memory.free,power.draw",
                "--format=csv,noheader,nounits"],
        "gpu_processes": ["pmon", "-s", "um", "-c", "1"]}
    for key, args in commands.items():
        try:
            output = subprocess.check_output(["nvidia-smi", *args], text=True, timeout=8)
            row[key] = output.strip().splitlines()
        except (OSError, subprocess.SubprocessError) as error:
            row[key + "_error"] = str(error)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pid", required=True, type=int)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--interval", type=float, default=10)
    args = parser.parse_args()
    initial = process(args.pid)
    if not initial or args.interval <= 0:
        parser.error("Expected a live runner PID and positive interval")
    with args.output.open("a", encoding="utf-8") as stream:
        while (process(args.pid) or {}).get("start") == initial["start"]:
            row = sample(args.pid, args.output.parent)
            print(json.dumps(row), file=stream, flush=True)
            time.sleep(max(0, args.interval - (time.monotonic() - row["monotonic_s"])))


if __name__ == "__main__":
    main()
