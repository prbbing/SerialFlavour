#!/usr/bin/env python3
"""Train the configured refiners on frozen Transformer features."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pipeline.experiment_config import load_study_config, write_experiment_manifest
from src.pipeline.downstream_training import train_downstream


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", type=int, action="append")
    parser.add_argument("--downstream-seed", type=int, action="append")
    parser.add_argument("--recipe", action="append", help="Select a configured refiner. Repeat as needed.")
    parser.add_argument("--skip-complete", action="store_true")
    args = parser.parse_args(argv)
    study = load_study_config(args.config)
    if study.data["sizes"]["b_train"] == 0:
        parser.error("refiner training requires b_train > 0")
    enabled = study.refiners["recipes"]
    recipes = args.recipe or enabled
    unknown = set(recipes) - set(enabled)
    if unknown:
        parser.error(f"recipe(s) not enabled by config: {sorted(unknown)}")
    if len(set(recipes)) != len(recipes):
        parser.error("--recipe must select distinct recipes")
    runs = study.selected_seeds(args.seed)
    downstream_seeds = study.selected_downstream_seeds(args.downstream_seed)
    print(f"experiment_manifest={write_experiment_manifest(study)}")
    for run in runs:
        for recipe in recipes:
            for downstream_seed in downstream_seeds:
                train_downstream(study, run, recipe, downstream_seed, skip_complete=args.skip_complete)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
