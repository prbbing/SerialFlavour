#!/usr/bin/env python3
"""Scan whole-event training reuse for the frozen 3M 100/0 Transformer."""

from __future__ import annotations

import argparse
import json
import os
import posixpath
from pathlib import Path
import shlex
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.production._refiner_jobs import (
    EVALUATION_SPLITS, TRAIN_SPLITS, aggregate_path, build_phase, prune_feature_caches,
)
from scripts.production._scheduler import run_tasks
from scripts.production.matched_reuse import preflight
from src.parallel_refine.config import (
    EXPERIMENT_CONFIG_DIR, GRAPH_107_RECIPE, GRAPH_RECIPES,
    active_parallel_config, allocation_config_path, load_study_config,
)


PARENT = allocation_config_path(3, 100)
REUSE_CONFIG_DIR = EXPERIMENT_CONFIG_DIR / "upstream_data_reuse"
PERCENTS = tuple(range(5, 101, 5))
# Preserve the published configuration identities and their cached features.
CONFIG_RECIPES = (
    "DNN-embed", "DNN-ori-pair-104", "DNN-graph-104", "DNN-origin", "DNN-pair-no-statistics",
    "DNN-pair", "DNN-ori-pair", GRAPH_107_RECIPE,
)
PAPER_RECIPES = ("DNN-embed", "DNN-ori-pair")
SCAN = f"{PARENT.stem}_reuse_scan_v2"
# Keep the established sample and split identities when the recipe list changes.
SPLIT_SCAN = f"{PARENT.stem}_reuse_scan_v1"
SAMPLE_SEED = 42


def nested_event_masks(counts, targets, seed):
    """Grow one random event ordering to exact jet counts at every target."""
    import numpy as np

    order = np.random.default_rng(seed).permutation(len(counts))
    selected = np.zeros(len(counts), dtype=bool)
    previous = 0
    for target in targets:
        remaining = order[~selected[order]]
        cumulative = np.cumsum(counts[remaining])
        increment = target - previous
        prefix = np.searchsorted(cumulative, increment, side="right")
        deficit = increment - (int(cumulative[prefix - 1]) if prefix else 0)
        tail = remaining[prefix:]
        singletons = tail[counts[tail] == 1][:deficit]
        if len(singletons) != deficit:
            raise ValueError(f"Cannot reach {target:,} jets using whole events")
        selected[remaining[:prefix]] = True
        selected[singletons] = True
        yield selected.copy()
        previous = target


def processed_directory(parent):
    base = Path(parent.data["processed_cache_dir"]).resolve()
    directory = base / ".supplementary-refine" / SCAN
    if directory.resolve() != directory:
        raise ValueError(f"Expected a private processed-cache directory: {directory}")
    return directory


def derived_config(parent, percent, sample_file, target, index_hash, event_hash):
    raw = json.loads(PARENT.read_text(encoding="utf-8"))
    name = f"{SCAN}_r{percent:03d}"
    split_root = posixpath.join(posixpath.dirname(parent.data["split_dir"]), SPLIT_SCAN)
    recipes = list(CONFIG_RECIPES)
    experiment = raw["experiment"]
    experiment["name"] = name
    experiment["upstream_experiment_name"] = parent.study_name
    markers = experiment["markers"]
    markers["label"] = f"Experiment 1 EX V2 | 3M 100/0 | A-train reuse {percent}%"
    markers["tags"] = ["experiment-1-ex-v2", "upstream-train-reuse"]
    markers["comparison_group"] = SCAN
    markers["variables"].update(
        b_train_jets=target, refiner_train_reuse_percent=percent,
        dnn_enabled=True, refiner_recipes=",".join(recipes),
    )
    overrides = raw["overrides"]
    overrides["refiners"] = {"recipes": recipes}
    data = overrides["data"]
    data["split_dir"] = posixpath.join(split_root, f"r{percent:03d}")
    data["processed_cache_dir"] = posixpath.join(
        parent.data["processed_cache_dir"], ".supplementary-refine", SCAN)
    data["sizes"]["b_train"] = target
    data["refiner_train_selection"] = {
        "parent_split_dir": parent.data["split_dir"],
        "file": str(sample_file),
        "jet_index_sha256": index_hash,
        "event_sha256": event_hash,
    }
    return REUSE_CONFIG_DIR / f"{name}.json", raw


def prepare_scan(parent, percents=PERCENTS):
    import h5py
    import numpy as np

    from src.parallel_refine.config import write_json_atomic
    from src.parallel_refine.splits import (
        _hash, load_split_bundle, prepare_reused_split, read_jet_fields,
    )

    config = active_parallel_config(parent, parent.seeds[0], stage="data")
    source = load_split_bundle(config.split_dir, config=config)
    seed_dir = Path(config.split_dir).parent / SPLIT_SCAN
    seed_dir.mkdir(parents=True, exist_ok=True)
    event_field = "eventNumber"
    with h5py.File(config.train_file, "r") as handle:
        jets = handle["jets"]
        event_rows, flavours = read_jet_fields(
            jets, (event_field, "HadronConeExclTruthLabelID"), source.a_train)
        events, inverse, counts = np.unique(
            event_rows, return_inverse=True, return_counts=True)
        for split in ("a_val", "y_test"):
            (rows,) = read_jet_fields(jets, (event_field,), source.arrays[split])
            holdout = np.unique(rows)
            if (_hash(holdout) != source.summary["event_sha256"][split]
                    or np.intersect1d(events, holdout, assume_unique=True).size):
                raise ValueError(f"Invalid parent holdout for {split}")
    if _hash(events) != source.summary["event_sha256"]["a_train"]:
        raise ValueError("Parent a_train event hash differs from the dataset")

    # Generate the same checked-in study definitions in every storage location.
    declared_parent = load_study_config(parent.path, relocate_paths=False)
    declared_scan = posixpath.join(
        posixpath.dirname(declared_parent.data["split_dir"]), SPLIT_SCAN)
    targets = [len(source.a_train) * percent // 100 for percent in PERCENTS]
    masks = nested_event_masks(counts, targets, SAMPLE_SEED)
    for percent, target, mask in zip(PERCENTS, targets, masks, strict=True):
        # Evaluate every nested 5% step so the checked-in event hashes are independent of the subset requested.
        if percent not in percents:
            continue
        selected_rows = mask[inverse]
        indices, selected_events = source.a_train[selected_rows], events[mask]
        if len(indices) != target:
            raise RuntimeError(f"Unexpected train size for {percent}%: {len(indices)}")
        sample_file = seed_dir / f"r{percent:03d}.npz"
        path, raw = derived_config(
            declared_parent, percent, posixpath.join(declared_scan, sample_file.name),
            target, _hash(indices), _hash(selected_events))
        if path.exists() and json.loads(path.read_text(encoding="utf-8")) != raw:
            raise ValueError(f"Existing scan config differs: {path}")
        if not sample_file.exists():
            metadata = {
                "rng_seed": SAMPLE_SEED,
                "parent_index_sha256": {
                    name: source.summary["index_sha256"][name]
                    for name in ("a_train", "a_val", "y_test")
                },
                "selected_flavour_counts": {
                    str(flavour): int(np.count_nonzero(flavours[selected_rows] == flavour))
                    for flavour in config.flavour_to_label
                },
                "validation_event_overlap": 0,
                "y_test_event_overlap": 0,
            }
            with TemporaryDirectory(dir=seed_dir) as temp:
                pending = Path(temp) / sample_file.name
                np.savez_compressed(pending, jet_indices=indices,
                                    event_numbers=selected_events,
                                    metadata_json=json.dumps(metadata))
                pending.replace(sample_file)
        if not path.exists():
            write_json_atomic(path, raw)
        study = load_study_config(path)
        active = active_parallel_config(study, study.seeds[0], stage="data")
        prepare_reused_split(active, study.data["refiner_train_selection"])
        yield study


def prune_processed_train(directory, study):
    from src.parallel_refine.data import _cache_path
    from src.parallel_refine.splits import load_split_bundle

    config = active_parallel_config(study, study.seeds[0], stage="data")
    if Path(config.cache_dir) != directory:
        raise ValueError(f"Unexpected processed cache root: {config.cache_dir}")
    indices = load_split_bundle(config.split_dir, config=config).b_train
    stem = _cache_path(config, "b_train", indices).name
    # The sweep lock spans all producers and consumers of this private directory.
    for pattern in (f"{stem}.*", f".{stem}.*"):
        for path in directory.glob(pattern):
            path.unlink()


def run_scan(parent, studies, gpu_ids, log_root, *, recipes=PAPER_RECIPES):
    directory = processed_directory(parent)
    failed = []
    for recipe in recipes:
        last_recipe = recipe == recipes[-1]
        completed = 0
        print(f"Starting {recipe}", flush=True)
        for study in studies:
            percent = study.experiment_markers["variables"]["refiner_train_reuse_percent"]
            label = f"{recipe} | {percent}%"
            aggregate = aggregate_path(study, recipe)
            print(f"{label} | {aggregate}", flush=True)
            try:
                if not aggregate.is_file():
                    tasks = build_phase(
                        study, recipe, log_root / recipe / f"r{percent:03d}",
                        prepare_processed=recipe == "DNN-ori-pair" or recipe in GRAPH_RECIPES)
                    if not run_tasks(tasks, gpu_ids) or not aggregate.is_file():
                        raise RuntimeError("missing completed aggregate")
            except (OSError, ValueError, RuntimeError) as error:
                failed.append(label)
                print(f"Failed {label}: {error}", file=sys.stderr, flush=True)
            else:
                completed += 1
            try:
                if recipe in GRAPH_RECIPES or last_recipe:
                    for run in study.seeds:
                        prune_feature_caches(
                            study, run, (*TRAIN_SPLITS, *EVALUATION_SPLITS),
                            graph_only=not last_recipe)
                prune_processed_train(directory, study)
            except (OSError, ValueError) as error:
                print(f"Cache cleanup failed for {label}: {error}", file=sys.stderr, flush=True)
        print(f"Completed {recipe}: {completed}/{len(studies)} ratios", flush=True)
    if directory.is_dir() and not any(directory.iterdir()):
        directory.rmdir()
    for label in failed:
        print(f"Failed reuse run: {label}", file=sys.stderr, flush=True)
    return int(bool(failed))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", nargs="+", default=None, help="Physical GPU IDs.")
    parser.add_argument("--recipe", action="append", choices=CONFIG_RECIPES,
                        help="Select one recipe. Repeat to train several in the given order.")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--step", choices=(5, 10), type=int, default=10,
                           help="Reuse grid spacing in percentage points (default: 10, as in the paper).")
    selection.add_argument("--percent", choices=PERCENTS, type=int, action="append",
                           help="Select an individual reused fraction; repeat as needed.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare-only", action="store_true")
    mode.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    gpu_ids = args.gpus or os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")
    if any(not gpu.isdecimal() for gpu in gpu_ids) or len({int(gpu) for gpu in gpu_ids}) != len(gpu_ids):
        parser.error("--gpus requires distinct numeric device IDs")

    gpu_ids = [str(int(gpu)) for gpu in gpu_ids]
    recipes = tuple(args.recipe) if args.recipe else PAPER_RECIPES
    if len(set(recipes)) != len(recipes):
        parser.error("--recipe requires distinct recipes")
    if args.percent and len(set(args.percent)) != len(args.percent):
        parser.error("--percent requires distinct fractions")
    percents = tuple(sorted(args.percent)) if args.percent else tuple(range(args.step, 101, args.step))

    parent = load_study_config(PARENT)
    if args.dry_run:
        print(f"Frozen upstream: {parent.study_name}; A-train is reused on the original Y-test split")
        for percent in percents:
            study = load_study_config(REUSE_CONFIG_DIR / f"{SCAN}_r{percent:03d}.json")
            target = parent.data["sizes"]["a_train"] * percent // 100
            if study.upstream_experiment_name != parent.study_name or study.data["sizes"]["b_train"] != target:
                raise ValueError(f"Unexpected fixed reuse study: {study.path}")
        for recipe in recipes:
            for percent in percents:
                print(f"{recipe} | {percent:3}% | {parent.data['sizes']['a_train'] * percent // 100:,} jets")
        return 0

    import fcntl

    log_root = ROOT / "logs/parallel_refine/experiment1_ex_v2" / SCAN
    log_root.mkdir(parents=True, exist_ok=True)
    with (log_root / ".launcher.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.exit(1, "The 3M reuse scan already has an active launcher.\n")
        studies = list(prepare_scan(parent, percents))
        if args.prepare_only:
            return 0
        for study in studies:
            preflight(study, study.seeds, "train")
        print(f"Launcher: {shlex.join([sys.executable, *sys.argv])}", flush=True)
        return run_scan(parent, studies, gpu_ids, log_root, recipes=recipes)


if __name__ == "__main__":
    raise SystemExit(main())
