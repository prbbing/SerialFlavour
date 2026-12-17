#!/usr/bin/env python3
"""Train the upstream Transformer on A-train and validate on A-val."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pipeline.experiment_config import load_study_config, write_experiment_manifest
from src.pipeline.upstream_training import train_upstream


def _positive_int(value: str) -> int:
    """Parse a strictly positive command-line integer."""
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", type=int, action="append")
    parser.add_argument(
        "--patience", type=_positive_int, default=100,
        help=("Stop after this many consecutive epochs without a lower "
              "validation jet cross-entropy (default: 100, which does not "
              "stop early for the standard 100-epoch configuration)."))
    parser.add_argument(
        "--skip-complete", action="store_true",
        help="Skip completed seeds. Interrupted seeds resume automatically.")
    args = parser.parse_args(argv)
    study = load_study_config(args.config)
    if getattr(study, "upstream_from", None):
        parser.error("This experiment uses a frozen parent Transformer")
    print(f"experiment_manifest={write_experiment_manifest(study)}")
    selected = study.selected_seeds(args.seed)

    for run in selected:
        train_upstream(study, run, patience=args.patience, skip_complete=args.skip_complete)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
