"""Time an experiment or an individual training stage, optionally sampling GPUs."""
import argparse
import csv
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time


def sample():
    command = ["nvidia-smi", "--query-gpu=index,uuid,utilization.gpu,memory.used",
               "--format=csv,noheader,nounits"]
    result = subprocess.run(command, capture_output=True, text=True, check=True, timeout=5)
    return list(csv.reader(result.stdout.splitlines(), skipinitialspace=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New timing directory")
    parser.add_argument("--interval", type=float, default=1.0)
    parser.add_argument("stage", choices=("run_experiment", "train_upstream", "train_downstream"))
    parser.add_argument("args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.interval <= 0:
        parser.error("interval must be positive")
    args.output.mkdir(parents=True, exist_ok=False)
    command = [sys.executable, str(Path(__file__).resolve().parents[1] / (args.stage + ".py")), *args.args]
    monitor = bool(shutil.which("nvidia-smi"))
    peaks = {}
    started = time.perf_counter()
    with (args.output / "devices.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["elapsed_s", "gpu", "uuid", "utilization_pct", "memory_used_mib"])
        with subprocess.Popen(command) as process:
            while process.poll() is None:
                if monitor:
                    try:
                        for index, uuid, util, memory in sample():
                            writer.writerow([time.perf_counter() - started, index, uuid, util, memory])
                            if memory.isdigit():
                                peaks[uuid] = max(peaks.get(uuid, 0), int(memory))
                        stream.flush()
                    except (OSError, subprocess.SubprocessError, ValueError) as error:
                        print(f"GPU sampling disabled: {error}", file=sys.stderr)
                        monitor = False
                try:
                    process.wait(timeout=args.interval)
                except subprocess.TimeoutExpired:
                    pass
    report = {"command": command, "exit_code": process.returncode,
              "elapsed_s": time.perf_counter() - started, "device_peak_mib": peaks}
    (args.output / "timing.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return process.returncode


if __name__ == "__main__":
    raise SystemExit(main())
