"""Extract completed training costs from one or more experiment directories."""
import argparse
import csv
import json
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", type=Path, nargs="+")
    args = parser.parse_args()
    writer = csv.writer(sys.stdout)
    writer.writerow(["run", "parameters", "epochs", "training_seconds", "mean_epoch_seconds"])
    count = 0
    for root in args.roots:
        for path in sorted(root.rglob("run_manifest.json")):
            data = json.loads(path.read_text(encoding="utf-8"))
            if "training_summary" not in data:
                continue
            summary = data["training_summary"]
            with (path.parent / "training_history.csv").open(encoding="utf-8", newline="") as stream:
                times = [float(row["epoch_seconds"]) for row in csv.DictReader(stream)]
            if not times or len(times) != summary["epochs_completed"]:
                raise ValueError(f"Incomplete training history: {path}")
            writer.writerow([path.parent, data["parameters"], len(times),
                             summary["wall_seconds"], sum(times) / len(times)])
            count += 1
    if not count:
        parser.error("No completed training manifests found")


if __name__ == "__main__":
    main()
