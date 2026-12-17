"""Experiment configuration, Transformer defaults, and deterministic seeding."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch

from src.models.extra_refiners import EXTRA_RECIPES, GRAPH_CONTROLS
from src.models.lr_scheduler import resolve_lr_scheduler
from src.pipeline.data import SPLIT_NAMES, write_json_atomic


REPO_ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT_CONFIG_DIR = REPO_ROOT / "configs/experiments"
DEFAULT_EXPERIMENT_CONFIG = EXPERIMENT_CONFIG_DIR / "3m_75_25_disjoint_allocation.json"
COMPONENT_KEYS = {
    "data": {"data"},
    "upstream": {"upstream"},
    "downstream": {"feature_cache", "refiners"},
}
GRAPH_RECIPE = "DNN-graph"
FEATURE_RECIPES = {
    "DNN-embed": ("embedding",),
    "DNN-origin": ("embedding", "origin"),
    "DNN-pair": ("embedding", "pair_weighted_embedding", "pair_statistics"),
    "DNN-ori-pair": ("embedding", "origin", "pair_weighted_embedding", "pair_statistics"),
    GRAPH_RECIPE: ("embedding", "origin", "pair_statistics"),
}
# Keep the five published recipes distinct from research controls.
ALL_RECIPES = {**FEATURE_RECIPES, **EXTRA_RECIPES}
GRAPH_RECIPES = frozenset((GRAPH_RECIPE, *GRAPH_CONTROLS))

UPSTREAM_MODEL_TYPE = "upstream_origin_vertex_jet"

_DEFAULTS = {
    "model_type": UPSTREAM_MODEL_TYPE,
    "gpu_ids": [-1],
    "top_k": 40,
    "batch_size": 512,
    "use_pair_target": True,
    "d_model": 32,
    "n_heads": 2,
    "n_layers": 4,
    "d_ffn": 64,
    "dropout": 0.1,
    "n_origin_classes": 8,
    "n_jet_classes": 3,
    "jet_fields": ["pt_btagJes", "eta_btagJes"],
    "truth_vertex": {
        "field": "ftagTruthVertexIndex",
        "premerged": True,
        "merge_distance_mm": 0.1,
    },
    "track_fields": [
        "d0", "z0SinTheta", "dphi", "deta", "qOverP",
        "lifetimeSignedD0Significance", "lifetimeSignedZ0SinThetaSignificance",
        "phiUncertainty", "thetaUncertainty", "qOverPUncertainty",
        "numberOfPixelHits", "numberOfSCTHits",
        "numberOfInnermostPixelLayerHits",
        "numberOfNextToInnermostPixelLayerHits",
        "numberOfInnermostPixelLayerSharedHits",
        "numberOfInnermostPixelLayerSplitHits",
        "numberOfPixelSharedHits", "numberOfPixelSplitHits",
        "numberOfSCTSharedHits",
    ],
    "flavour_to_label": {"5": 0, "4": 1, "0": 2},
    "jet_class_names": ["b-jet", "c-jet", "light-jet"],
    "origin_class_names": [
        "Pileup", "Fake", "Primary", "From b", "From b->c", "From c",
        "From tau", "Other secondary",
    ],
    "track_projection_dim": None,
    "task_head_hidden_dims": [16],
    "seed": 42,
    "data_seed": 42,
    "num_workers": 2,
    "lambda_jet": 1.0,
    "lambda_origin": 1.0,
    "lambda_pair": 1.0,
    "jet_class_weights": [2.0, 2.0, 1.0],
    "origin_class_weights": [
        3.08, 566.04, 1.0, 10.16, 6.56, 7.53, 83.66, 19.91,
    ],
    "tensorboard_enabled": True,
    "tensorboard_subdir": "tensorboard",
    "torch_compile": True,
    "torch_compile_mode": "reduce-overhead",
    "dense_pair_loss": True,
}


def _deep_merge(base: dict[str, Any], overlay: dict[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(base)
    for key, value in overlay.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def _component_path(experiment_path: Path, reference: str) -> Path:
    path = Path(reference)
    if not path.is_absolute():
        path = experiment_path.parent / path
    return path.resolve()


def _load_component(experiment_path: Path, kind: str, reference: Any):
    if not isinstance(reference, str) or not reference:
        raise ValueError(f"components.{kind} must be a non-empty path")
    path = _component_path(experiment_path, reference)
    if not path.is_file():
        raise FileNotFoundError(f"missing {kind} component config: {path}")
    values = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(values, dict) or set(values) != COMPONENT_KEYS[kind]:
        raise ValueError(
            f"{kind} component must contain exactly "
            f"{sorted(COMPONENT_KEYS[kind])}, got "
            f"{sorted(values) if isinstance(values, dict) else type(values).__name__}")
    return values, {
        "path": reference,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def _resolve_experiment(source: Path, raw: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(raw.get("experiment"), dict):
        raise ValueError("experiment must be an object")
    components = raw.get("components")
    if not isinstance(components, dict) or set(components) != set(COMPONENT_KEYS):
        raise ValueError(
            "experiment components must contain exactly data, upstream, and downstream")
    values = {
        "config_kind": "experiment",
        "experiment": copy.deepcopy(raw.get("experiment")),
        "composition": {
            "experiment_file_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "sources": {},
        },
    }
    for kind, reference in components.items():
        component, provenance = _load_component(source, kind, reference)
        values.update(component)
        values["composition"]["sources"][kind] = provenance

    overrides = raw.get("overrides", {})
    allowed_overrides = {"data", "upstream", "feature_cache", "refiners"}
    if not isinstance(overrides, dict) or set(overrides) - allowed_overrides:
        raise ValueError(
            f"experiment overrides may only contain {sorted(allowed_overrides)}")
    for key, overlay in overrides.items():
        if not isinstance(overlay, dict):
            raise ValueError(f"overrides.{key} must be an object")
        values[key] = _deep_merge(values[key], overlay)
    return values


@dataclass(frozen=True)
class SeedRun:
    seed: int
    output_name: str


@dataclass(frozen=True)
class StudyConfig:
    path: Path
    values: dict[str, Any]
    seeds: tuple[SeedRun, ...]

    @property
    def study_name(self) -> str:
        return str(self.values["experiment"]["name"])

    @property
    def experiment_name(self) -> str:
        return self.study_name

    @property
    def output_directory(self) -> Path:
        experiment = self.values["experiment"]
        return Path(experiment["output_root"]) / experiment["name"]

    @property
    def data_directory(self) -> Path:
        """Directory for data-stage provenance and resolved inputs."""
        return self.output_directory / "data"

    @property
    def upstream_output_directory(self) -> Path:
        return self.output_directory / "upstream"

    @property
    def downstream_results_directory(self) -> Path:
        return self.output_directory / "downstream"

    @property
    def evaluation_results_directory(self) -> Path:
        return self.output_directory / "evaluation"

    @property
    def downstream_seeds(self) -> tuple[int, ...]:
        return tuple(int(seed) for seed in self.refiners["downstream_seeds"])

    @property
    def source_sha256(self) -> str:
        canonical = json.dumps(
            self.values, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(canonical).hexdigest()

    @property
    def experiment_file_sha256(self) -> str:
        return str(self.values["composition"]["experiment_file_sha256"])

    @property
    def component_sources(self) -> dict[str, Any]:
        return copy.deepcopy(self.values["composition"]["sources"])

    @property
    def data(self) -> dict[str, Any]:
        return self.values["data"]

    @property
    def upstream(self) -> dict[str, Any]:
        return self.values["upstream"]

    @property
    def cache(self) -> dict[str, Any]:
        return self.values["feature_cache"]

    @property
    def refiners(self) -> dict[str, Any]:
        return self.values["refiners"]

    def selected_seeds(self, requested: Iterable[int] | None = None) -> tuple[SeedRun, ...]:
        if requested is None:
            return self.seeds
        wanted = {int(value) for value in requested}
        selected = tuple(run for run in self.seeds if run.seed in wanted)
        missing = wanted - {run.seed for run in selected}
        if missing:
            raise ValueError(f"unknown configured seed(s): {sorted(missing)}")
        return selected

    def selected_downstream_seeds(
            self, requested: Iterable[int] | None = None) -> tuple[int, ...]:
        if requested is None:
            return self.downstream_seeds
        wanted = {int(value) for value in requested}
        selected = tuple(seed for seed in self.downstream_seeds if seed in wanted)
        missing = wanted - set(selected)
        if missing:
            raise ValueError(
                f"unknown configured downstream seed(s): {sorted(missing)}")
        return selected

    def upstream_directory(self, run: SeedRun) -> Path:
        return self.upstream_output_directory / run.output_name

    @property
    def upstream_from(self):
        return self.values["experiment"].get("upstream_from")

    def checkpoint(self, run: SeedRun) -> Path:
        parent = self.upstream_from
        root = self.output_directory.parent / parent / "upstream" if parent else self.upstream_output_directory
        return root / run.output_name / self.upstream.get(
            "checkpoint", "best_jet.pt")

    def downstream_directory(
            self, run: SeedRun, recipe: str, downstream_seed: int) -> Path:
        """Directory of one refiner replicate under its upstream Transformer seed."""
        return (self.downstream_results_directory / run.output_name / recipe
                / f"downstream_seed{int(downstream_seed)}")

    def evaluation_directory(
            self, run: SeedRun, recipe: str, downstream_seed: int) -> Path:
        """Locked-Y evaluation directory matching one refiner replicate."""
        return (self.evaluation_results_directory / run.output_name / recipe
                / f"downstream_seed{int(downstream_seed)}")

    def upstream_evaluation_directory(self, run: SeedRun) -> Path:
        return self.evaluation_results_directory / run.output_name / "upstream"


def _require_positive_int(mapping: dict[str, Any], key: str) -> None:
    if not isinstance(mapping.get(key), int) or mapping[key] <= 0:
        raise ValueError(f"{key} must be a positive integer")


def _require_nonnegative_int(mapping: dict[str, Any], key: str) -> None:
    if not isinstance(mapping.get(key), int) or mapping[key] < 0:
        raise ValueError(f"{key} must be a non-negative integer")


def _require_increasing_numeric_list(mapping: dict[str, Any], key: str) -> None:
    values = mapping.get(key)
    if (
            not isinstance(values, list)
            or len(values) < 2
            or any(not isinstance(value, (int, float)) for value in values)
            or any(right <= left for left, right in zip(values, values[1:]))):
        raise ValueError(f"{key} must be a strictly increasing numeric list")


def _absolute_path(value: str | Path, base: Path, key: str) -> str:
    if not isinstance(value, (str, Path)) or not str(value).strip():
        raise ValueError(f"{key} must be a non-empty path")
    return (base / Path(value).expanduser()).resolve().as_posix()


def _resolve_storage(values: dict[str, Any]) -> None:
    run_root = Path(os.environ.get("POST_REFINE_RUN_ROOT") or REPO_ROOT / "local/runs")
    run_root = run_root.expanduser().resolve()
    experiment = values["experiment"]
    experiment["output_root"] = _absolute_path(
        experiment.get("output_root", "results/post_refine"),
        run_root, "experiment.output_root")
    cache_dir = Path(experiment["output_root"]) / experiment["name"] / "cache"

    data = values["data"]
    jetset = os.environ.get("POST_REFINE_JETSET") or (
        REPO_ROOT / "local/data/mc-flavtag-ttbar-medium.h5")
    data["train_file"] = _absolute_path(data.get("train_file", jetset), Path.cwd(), "data.train_file")
    for section, defaults in (
        ("data", {"split_dir": cache_dir / "splits", "processed_cache_dir": cache_dir / "processed"}),
        ("feature_cache", {"root": cache_dir / "frozen_features", "graph_root": cache_dir / "pair_graph"}),
    ):
        storage = values[section]
        for key, default in defaults.items():
            storage[key] = _absolute_path(storage.get(key, default), run_root, f"{section}.{key}")


def load_study_config(path: str | Path) -> StudyConfig:
    source = Path(path).resolve()
    raw = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("runtime experiment config must be a JSON object")
    if "base_config" in raw:
        raise ValueError(
            "runtime experiment configs use components, not base_config")
    if raw.get("config_kind") != "experiment":
        raise ValueError(
            "runtime --config must be a config_kind='experiment' file")
    values = _resolve_experiment(source, raw)
    for key in ("experiment", "data", "upstream", "feature_cache", "refiners"):
        if key not in values:
            raise ValueError(f"missing required study config key: {key}")
    experiment = values["experiment"]
    name = experiment.get("name")
    if (
            not isinstance(name, str)
            or not name
            or Path(name).name != name
            or name in {".", ".."}):
        raise ValueError("experiment.name must be a safe directory name")
    parent = experiment.get("upstream_from")
    if parent is not None and (not isinstance(parent, str) or not parent
                               or Path(parent).name != parent or parent in (name, ".", "..")):
        raise ValueError("upstream_from must name a different sibling experiment")
    _resolve_storage(values)

    _validate_data(values["data"])
    runs = _validate_upstream(values["upstream"])
    _validate_refiners(
        values["refiners"], values["feature_cache"], values["data"]["sizes"]["b_train"],
        values["upstream"]["class_weights"])
    study = StudyConfig(source, values, runs)
    # Recognize an existing experiment only if restoring the previous snapshot
    # default reproduces its exact component and resolved configuration hashes.
    manifest = study.data_directory / "experiment_manifest.json"
    if manifest.is_file():
        previous = json.loads(manifest.read_text(encoding="utf-8"))
        if previous.get("experiment_config_sha256") != study.source_sha256:
            upstream = study.component_sources["upstream"]
            content = _component_path(source, upstream["path"]).read_bytes()
            old = content.replace(b'"checkpoint_interval": null', b'"checkpoint_interval": 20')
            if old != content:
                legacy = copy.deepcopy(values)
                legacy["composition"]["sources"]["upstream"]["sha256"] = hashlib.sha256(old).hexdigest()
                if "checkpoint_interval" not in raw.get("overrides", {}).get("upstream", {}).get("training", {}):
                    legacy["upstream"]["training"]["checkpoint_interval"] = 20
                candidate = StudyConfig(source, legacy, runs)
                if candidate.source_sha256 == previous.get("experiment_config_sha256"):
                    return candidate
    return study


def _validate_tensorboard(config, key):
    options = config.get("tensorboard", {})
    if not isinstance(options, dict):
        raise ValueError(f"{key}.tensorboard must be an object")
    if set(options) - {"enabled", "subdir"}:
        raise ValueError(f"{key}.tensorboard may only define enabled and subdir")
    if not isinstance(options.get("enabled", True), bool):
        raise ValueError(f"{key}.tensorboard.enabled must be a boolean")
    subdir = options.get("subdir", "tensorboard")
    if (not isinstance(subdir, str) or not subdir or Path(subdir).is_absolute()
            or ".." in Path(subdir).parts):
        raise ValueError(f"{key}.tensorboard.subdir must be a safe relative path")


def _validate_data(data):
    sizes = data.get("sizes", {})
    for split in SPLIT_NAMES:
        if split == "b_train":
            continue
        _require_positive_int(sizes, split)
    _require_nonnegative_int(sizes, "b_train")
    if "reuse_seed" in data:
        seed = data["reuse_seed"]
        if type(seed) is not int or seed < 0:
            raise ValueError("data.reuse_seed must be a non-negative integer")
        if not 0 < sizes["b_train"] <= sizes["a_train"]:
            raise ValueError("Data reuse requires 0 < b_train <= a_train")
    if "reuse_parent_b" in data:
        _require_positive_int(data, "reuse_parent_b")
        if "reuse_seed" not in data or data["reuse_parent_b"] != sizes["b_train"]:
            raise ValueError("Matched reuse needs the original disjoint B size")
    if "reuse_step" in data:
        _require_positive_int(data, "reuse_step")
        if "reuse_seed" not in data or sizes["b_train"] % data["reuse_step"]:
            raise ValueError("Nested reuse requires a seed and a step dividing b_train")
    shared_validation = data.get("shared_validation", False)
    if not isinstance(shared_validation, bool):
        raise ValueError("data.shared_validation must be a boolean")
    if shared_validation and sizes["a_val"] != sizes["b_val"]:
        raise ValueError(
            "shared validation requires data.sizes.a_val == data.sizes.b_val")
    _require_positive_int(data, "data_seed")
    _require_positive_int(data, "top_k")
    jet_fields = data.get("jet_fields")
    if (
            not isinstance(jet_fields, list)
            or not jet_fields
            or any(not isinstance(field, str) or not field for field in jet_fields)
            or len(set(jet_fields)) != len(jet_fields)):
        raise ValueError("data.jet_fields must be a non-empty unique string list")
    truth_vertex = data.get("truth_vertex", {})
    if truth_vertex.get("field") != "ftagTruthVertexIndex":
        raise ValueError(
            "data.truth_vertex.field must be 'ftagTruthVertexIndex'")
    if truth_vertex.get("premerged") is not True:
        raise ValueError("data.truth_vertex.premerged must be true")
    if truth_vertex.get("merge_distance_mm") != 0.1:
        raise ValueError(
            "data.truth_vertex.merge_distance_mm must be 0.1 for GN2 labels")
    normalization = data.get("normalization", {})
    if normalization.get("enabled") is not True:
        raise ValueError("data.normalization.enabled must be true")
    if normalization.get("source_split") != "a_train":
        raise ValueError("data.normalization.source_split must be 'a_train'")
    if (
            not isinstance(normalization.get("epsilon"), (int, float))
            or normalization["epsilon"] <= 0):
        raise ValueError("data.normalization.epsilon must be positive")
    flavour_sampling = data.get("flavour_sampling", {"mode": "balanced"})
    mode = flavour_sampling.get("mode") if isinstance(flavour_sampling, dict) else None
    if mode not in {"balanced", "fixed_ratio"}:
        raise ValueError(
            "data.flavour_sampling.mode must be 'balanced' or 'fixed_ratio'")
    if mode == "balanced":
        if set(flavour_sampling) != {"mode"}:
            raise ValueError(
                "data.flavour_sampling with mode 'balanced' may only define mode")
    else:
        if set(flavour_sampling) != {"mode", "class_ratios"}:
            raise ValueError(
                "data.flavour_sampling with mode 'fixed_ratio' must define "
                "only mode and class_ratios")
        class_ratios = flavour_sampling["class_ratios"]
        jet_class_names = _DEFAULTS["jet_class_names"]
        if set(class_ratios) != set(jet_class_names):
            raise ValueError(
                "data.flavour_sampling.class_ratios must define every jet class")
        if any(
                not isinstance(value, (int, float)) or value <= 0
                for value in class_ratios.values()):
            raise ValueError(
                "data.flavour_sampling.class_ratios values must be positive")
    resampling = data.get("kinematic_resampling", {})
    if resampling.get("enabled") is not True:
        raise ValueError("data.kinematic_resampling.enabled must be true")
    if resampling.get("reference_class") != "c-jet":
        raise ValueError(
            "data.kinematic_resampling.reference_class must be 'c-jet'")
    if (
            not isinstance(resampling.get("candidate_pool_factor"), (int, float))
            or resampling["candidate_pool_factor"] < 1):
        raise ValueError(
            "data.kinematic_resampling.candidate_pool_factor must be >= 1")
    _require_increasing_numeric_list(resampling, "pt_bins")
    _require_increasing_numeric_list(resampling, "eta_bins")


def _validate_upstream(upstream):
    raw_seeds = upstream.get("seeds")
    if not isinstance(raw_seeds, list) or not raw_seeds:
        raise ValueError("upstream.seeds must be a non-empty list")
    if upstream.get("training", {}).get("gpu_ids", [-1]) != [-1]:
        raise ValueError(
            "upstream.training.gpu_ids must remain [-1]; select physical GPUs "
            "in the run script")
    runs = []
    for item in raw_seeds:
        if not isinstance(item, dict):
            raise ValueError("each upstream seed must define seed and output_name")
        seed = item.get("seed")
        output_name = item.get("output_name")
        if not isinstance(seed, int) or seed < 0:
            raise ValueError("upstream seed must be a non-negative integer")
        if not isinstance(output_name, str) or not output_name.strip():
            raise ValueError("upstream output_name must be a non-empty string")
        normalized_name = output_name.strip("/")
        if (
                not normalized_name
                or normalized_name == "."
                or Path(output_name).is_absolute()
                or ".." in Path(output_name).parts):
            raise ValueError("upstream output_name must be a safe relative directory")
        if "gpu_ids" in item:
            raise ValueError(
                "upstream seed entries cannot define gpu_ids; select physical "
                "GPUs in the run script")
        runs.append(SeedRun(seed, normalized_name))
    if len({run.seed for run in runs}) != len(runs):
        raise ValueError("upstream seeds must be unique")
    if len({run.output_name for run in runs}) != len(runs):
        raise ValueError("upstream output_name values must be unique")
    checkpoint = upstream.get("checkpoint", "best_jet.pt")
    if not isinstance(checkpoint, str) or not checkpoint:
        raise ValueError("upstream.checkpoint must be a safe relative path")
    checkpoint_path = Path(checkpoint)
    if (
            checkpoint_path.is_absolute()
            or ".." in checkpoint_path.parts):
        raise ValueError("upstream.checkpoint must be a safe relative path")
    model = upstream.get("model", {})
    for key in ("d_model", "n_heads", "n_layers", "d_ffn"):
        if key in model:
            _require_positive_int(model, key)
    if (
            "d_model" in model
            and "n_heads" in model
            and model["d_model"] % model["n_heads"]):
        raise ValueError("upstream.model.d_model must be divisible by n_heads")
    if "dropout" in model and (
            not isinstance(model["dropout"], (int, float))
            or not 0 <= model["dropout"] < 1):
        raise ValueError("upstream.model.dropout must be in [0, 1)")
    projection_dim = model.get("track_projection_dim")
    if projection_dim is not None and (
            not isinstance(projection_dim, int) or projection_dim <= 0):
        raise ValueError(
            "upstream.model.track_projection_dim must be null or a positive integer")
    width_fields = ["task_head_hidden_dims"]
    if "jet_head_hidden_dims" in model:
        width_fields.append("jet_head_hidden_dims")
    for key in width_fields:
        hidden_dims = model.get(key)
        if (
                not isinstance(hidden_dims, list)
                or not hidden_dims
                or any(type(width) is not int or width <= 0 for width in hidden_dims)):
            raise ValueError(
                f"upstream.model.{key} must be a non-empty list of positive integers")
    training = upstream.get("training", {})
    if training.get("checkpoint_interval") is not None:
        _require_positive_int(training, "checkpoint_interval")
    for key in ("batch_size", "epochs"):
        _require_positive_int(training, key)
    if (
            not isinstance(training.get("lr"), (int, float))
            or training["lr"] <= 0):
        raise ValueError("upstream.training.lr must be positive")
    resolve_lr_scheduler(
        training.get("lr_scheduler"), initial_lr=training["lr"],
        default_patience=8)
    if (
            not isinstance(training.get("weight_decay"), (int, float))
            or training["weight_decay"] < 0):
        raise ValueError("upstream.training.weight_decay must be non-negative")
    _validate_tensorboard(training, "upstream.training")
    for key in ("torch_compile", "dense_pair_loss"):
        if not isinstance(training.get(key, False), bool):
            raise ValueError(f"upstream.training.{key} must be a boolean")
    compile_mode = training.get("torch_compile_mode", "reduce-overhead")
    if (
            not isinstance(compile_mode, str)
            or compile_mode not in {
                "default", "reduce-overhead", "max-autotune",
                "max-autotune-no-cudagraphs"}):
        raise ValueError(
            "upstream.training.torch_compile_mode must be one of default, "
            "reduce-overhead, max-autotune, max-autotune-no-cudagraphs")
    for key, value in upstream.get("loss_weights", {}).items():
        if key not in {"jet", "origin", "pair"}:
            raise ValueError(f"unknown upstream loss weight: {key}")
        if not isinstance(value, (int, float)) or value < 0:
            raise ValueError(f"upstream.loss_weights.{key} must be non-negative")
    class_weights = upstream.get("class_weights", {})
    if set(class_weights) != {"jet_class_weights", "origin_class_weights"}:
        raise ValueError(
            "upstream.class_weights must define jet_class_weights and "
            "origin_class_weights")
    expected_weight_lengths = {
        "jet_class_weights": 3,
        "origin_class_weights": 8,
    }
    for key, expected_length in expected_weight_lengths.items():
        weights = class_weights[key]
        if (
                not isinstance(weights, list)
                or len(weights) != expected_length
                or any(
                    not isinstance(weight, (int, float)) or weight <= 0
                    for weight in weights)):
            raise ValueError(
                f"upstream.class_weights.{key} must contain "
                f"{expected_length} positive numbers")
    return tuple(runs)


def _validate_refiners(refiners, cache, n_downstream, class_weights):
    dtype = cache.get("dtype", "float32")
    if dtype not in {"float16", "float32"}:
        raise ValueError("feature_cache.dtype must be float16 or float32")
    cache_splits = tuple(cache.get(
        "splits", ("b_train", "b_val", "y_test")))
    if not cache_splits or set(cache_splits) - set(SPLIT_NAMES):
        raise ValueError("feature_cache.splits contains an unknown split")
    required_downstream = (
        {"b_train", "b_val", "y_test"}
        if n_downstream > 0
        else {"y_test"})
    if not required_downstream.issubset(cache_splits):
        raise ValueError(
            "feature_cache.splits does not include the splits required by this route")
    _require_positive_int(cache, "batch_size")

    recipes = refiners.get("recipes", [])
    if not recipes or len(set(recipes)) != len(recipes) or set(recipes) - set(ALL_RECIPES):
        raise ValueError(
            f"refiners.recipes must be distinct names from {sorted(ALL_RECIPES)}")
    if refiners.get("seed_pairing") != "cartesian":
        raise ValueError(
            "refiners.seed_pairing must be 'cartesian' for independent "
            "upstream and downstream seed replicates")
    downstream_seeds = refiners.get("downstream_seeds")
    if (
            not isinstance(downstream_seeds, list)
            or not downstream_seeds
            or any(not isinstance(seed, int) or seed < 0 for seed in downstream_seeds)
            or len(set(downstream_seeds)) != len(downstream_seeds)):
        raise ValueError(
            "refiners.downstream_seeds must be a non-empty list of unique "
            "non-negative integers")
    dnn = refiners.get("dnn", {})
    if dnn.get("gpu_ids", [-1]) != [-1]:
        raise ValueError(
            "refiners.dnn.gpu_ids must remain [-1]; select physical GPUs in "
            "the run script")
    if not isinstance(dnn.get("hidden_dims"), list) or not dnn["hidden_dims"]:
        raise ValueError("refiners.dnn.hidden_dims must be a non-empty list")
    if any(not isinstance(width, int) or width <= 0 for width in dnn["hidden_dims"]):
        raise ValueError("all refiners.dnn.hidden_dims must be positive integers")
    for key in ("batch_size", "epochs", "early_stopping_patience"):
        _require_positive_int(dnn, key)
    for key in ("learning_rate", "dropout"):
        if not isinstance(dnn.get(key), (int, float)) or dnn[key] < 0:
            raise ValueError(f"refiners.dnn.{key} must be non-negative")
    resolve_lr_scheduler(
        dnn.get("lr_scheduler"), initial_lr=dnn["learning_rate"],
        default_patience=4)
    _validate_tensorboard(dnn, "refiners.dnn")

    if GRAPH_RECIPES.intersection(recipes):
        graph_dtype = cache.get("graph_dtype", "float32")
        if graph_dtype not in {"float16", "float32"}:
            raise ValueError(
                "feature_cache.graph_dtype must be float16 or float32")
        graph = refiners.get("graph")
        if not isinstance(graph, dict):
            raise ValueError("refiners.graph is required for graph refiners")
        if graph.get("gpu_ids", [-1]) != [-1]:
            raise ValueError(
                "refiners.graph.gpu_ids must remain [-1]; select physical GPUs "
                "in the run script")
        for key in ("hidden_dim", "num_layers", "batch_size", "epochs",
                    "early_stopping_patience"):
            _require_positive_int(graph, key)
        output_dim = graph.get("output_dim")
        if output_dim != "track_embedding_dim" and (
                not isinstance(output_dim, int) or output_dim <= 0):
            raise ValueError(
                "refiners.graph.output_dim must be a positive integer or "
                "'track_embedding_dim'")
        if not isinstance(graph.get("hidden_dims"), list) or not graph["hidden_dims"]:
            raise ValueError("refiners.graph.hidden_dims must be a non-empty list")
        if any(not isinstance(width, int) or width <= 0
               for width in graph["hidden_dims"]):
            raise ValueError(
                "all refiners.graph.hidden_dims must be positive integers")
        for key in ("learning_rate", "dropout", "weight_decay"):
            if not isinstance(graph.get(key), (int, float)) or graph[key] < 0:
                raise ValueError(f"refiners.graph.{key} must be non-negative")
        resolve_lr_scheduler(
            graph.get("lr_scheduler"), initial_lr=graph["learning_rate"],
            default_patience=4)
        _validate_tensorboard(graph, "refiners.graph")
    # Derive the readout objective from the upstream jet objective. Including
    # it in the resolved config distinguishes historical unweighted readouts
    # even when the source JSON is unchanged.
    for kind in ("dnn", "graph"):
        if kind in refiners:
            loss = {
                "name": "weighted_cross_entropy",
                "class_weights_source": "upstream.class_weights.jet_class_weights",
                "class_weights": list(class_weights["jet_class_weights"]),
            }
            configured_loss = refiners[kind].get("loss")
            if configured_loss is not None and configured_loss != loss:
                raise ValueError(f"refiners.{kind}.loss must match the upstream jet objective")
            refiners[kind]["loss"] = loss


def upstream_values(study: StudyConfig, run: SeedRun, *, stage: str) -> dict[str, Any]:
    """Resolve the Transformer defaults and the active experiment for one seed."""

    data = study.data
    upstream = study.upstream
    values = copy.deepcopy(_DEFAULTS)
    values.update({
        "experiment_config": str(study.path),
        "experiment_config_sha256": study.source_sha256,
        "experiment_name": run.output_name,
        "stage": stage,
        "use_pair_target": True,
        "seed": run.seed,
        "data_seed": data["data_seed"],
        "train_file": data["train_file"],
        "split_dir": data["split_dir"],
        "cache_dir": data["processed_cache_dir"],
        "output_dir": str(study.upstream_output_directory),
        "top_k": data.get("top_k", _DEFAULTS["top_k"]),
        "num_workers": data.get("num_workers", _DEFAULTS["num_workers"]),
        "jet_fields": data.get("jet_fields", _DEFAULTS["jet_fields"]),
        "truth_vertex": copy.deepcopy(data["truth_vertex"]),
        "normalization": copy.deepcopy(data["normalization"]),
        "flavour_sampling": copy.deepcopy(
            data.get("flavour_sampling", {"mode": "balanced"})),
        "kinematic_resampling": copy.deepcopy(data["kinematic_resampling"]),
        "shared_validation": data.get("shared_validation", False),
        **data["sizes"],
    })
    if "reuse_seed" in data:
        values["reuse_seed"] = data["reuse_seed"]
        for key in ("reuse_step", "reuse_parent_b"):
            if key in data:
                values[key] = data[key]
    values.update(upstream.get("model", {}))
    values.update(upstream.get("training", {}))
    tensorboard = upstream.get("training", {}).get("tensorboard", {})
    values.update({
        "tensorboard_enabled": tensorboard.get("enabled", True),
        "tensorboard_subdir": tensorboard.get("subdir", "tensorboard"),
    })
    loss_weights = upstream.get("loss_weights", {})
    class_weights = upstream["class_weights"]
    values.update({
        "lambda_jet": loss_weights.get("jet", 1.0),
        "lambda_origin": loss_weights.get("origin", 1.0),
        "lambda_pair": loss_weights.get("pair", 1.0),
        "jet_class_weights": list(class_weights["jet_class_weights"]),
        "origin_class_weights": list(class_weights["origin_class_weights"]),
    })
    return values


class UpstreamRuntimeConfig:
    """Resolved inputs for the Transformer, its data splits, and training."""

    def __init__(self, values: dict[str, Any]):
        self._raw = copy.deepcopy(values)
        for key, value in self._raw.items():
            setattr(self, key, value)
        self.flavour_to_label = {
            int(key): int(value)
            for key, value in self._raw["flavour_to_label"].items()
        }
        self.track_fields = list(self._raw["track_fields"])
        self.jet_fields = list(self._raw["jet_fields"])
        self.jet_class_names = list(self._raw["jet_class_names"])
        self.origin_class_names = list(self._raw["origin_class_names"])
        self.n_feats = len(self.track_fields)
        self.n_jet_feats = len(self.jet_fields)


def active_upstream_config(
        study: StudyConfig, run: SeedRun, *, stage: str = "upstream"
) -> UpstreamRuntimeConfig:
    return UpstreamRuntimeConfig(upstream_values(study, run, stage=stage))


def write_experiment_manifest(study: StudyConfig) -> Path:
    """Write one immutable-identity manifest shared by all study stages."""
    path = study.data_directory / "experiment_manifest.json"
    payload = {
        "study_name": study.study_name,
        "experiment_config": str(study.path),
        "experiment_config_sha256": study.source_sha256,
        "experiment_file_sha256": study.experiment_file_sha256,
        "component_sources": study.component_sources,
    }
    if path.is_file():
        existing = json.loads(path.read_text(encoding="utf-8"))
        if existing.get("experiment_config_sha256") != study.source_sha256:
            raise ValueError(
                f"experiment output already belongs to a different configuration: {path}")
        return path
    write_json_atomic(path, payload)
    return path


def materialize_upstream_config(
        study: StudyConfig, run: SeedRun, *, stage: str) -> Path:
    if stage == "data":
        directory = study.data_directory / "resolved_configs"
    elif stage == "upstream":
        directory = study.upstream_output_directory / "resolved_configs"
    else:
        raise ValueError(f"unknown result stage for resolved config: {stage}")
    path = directory / f"{run.output_name}.json"
    write_json_atomic(path, upstream_values(study, run, stage=stage))
    return path


def seed_everything(seed: int, cuda_devices: Iterable[int] = ()) -> None:
    """Seed Python, NumPy, CPU PyTorch, and selected CUDA devices."""
    random.seed(seed)
    np.random.seed(seed)
    torch.random.default_generator.manual_seed(seed)
    if torch.cuda.is_available():
        for device_index in dict.fromkeys(cuda_devices):
            with torch.cuda.device(device_index):
                torch.cuda.manual_seed(seed)


def seed_dataloader_worker(worker_id: int) -> None:
    """Seed Python and NumPy from PyTorch's worker seed."""
    del worker_id
    worker_seed = torch.initial_seed() % (2 ** 32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def dataloader_generator(seed: int) -> torch.Generator:
    """Return an isolated generator for reproducible sampler order."""
    return torch.Generator().manual_seed(seed)
