"""Configuration and deterministic seed-to-output mapping for Parallel Refine."""

from __future__ import annotations

import copy
import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from src.lr_scheduler import resolve_lr_scheduler
from src.refiner_names import canonical_refiner_name, refiner_output_id


REQUIRED_SPLITS = ("a_train", "a_val", "b_train", "b_val", "y_test")
COMPONENT_CONFIG_VERSION = "parallel_refine_component_refs_v3"
EXPERIMENT_CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs/parallel_refine/experiments"
COMPONENT_KEYS = {
    "data": {"data"},
    "parallel": {"parallel"},
    "refiner": {"feature_cache", "refiners"},
}
FEATURE_RECIPES = {
    "DNN-aux": ("aux",),
    "DNN-embed": ("embedding",),
    # Repeated column selection gives [z_global, z_global] without new cache fields.
    "DNN-embed-double": ("embedding", "embedding"),
    # Select subsets of the cached auxiliary features by name. The embedding
    # width is inherited from the frozen Parallel checkpoint.
    "DNN-origin": ("embedding", "origin"),
    "DNN-pair-no-statistics": ("embedding", "pair_weighted_embedding"),
    "DNN-pair": ("embedding", "pair_weighted_embedding", "pair_statistics"),
    "DNN-jet-aux": ("jet_probability", "aux"),
    "DNN-ori-pair": ("embedding", "aux"),
    "DNN-ori-pair-104": ("embedding", "origin", "pair_weighted_embedding"),
    "DNN-jet-embed-aux": ("jet_probability", "embedding", "aux"),
}
GRAPH_107_RECIPE = "DNN-graph"
GRAPH_RECIPES = ("DNN-graph-mask", "DNN-graph-origin", "DNN-graph-2layer", "DNN-graph-1layer", "DNN-graph-104", "DNN-graph-2layer-32d", "DNN-graph-2layer-jet", GRAPH_107_RECIPE)
RECIPE_MODEL_KIND = {
    **{name: "dnn" for name in FEATURE_RECIPES},
    **{name: "graph_dnn" for name in GRAPH_RECIPES},
}
EXPERIMENT_MANIFEST_VERSION = "parallel_refine_experiment_manifest_v2"


def allocation_config_path(total_m: int, a_percent: int) -> Path:
    """Find the 3M Results or 1M/5M Appendix disjoint-allocation config."""
    section = "training_data_allocation" if total_m == 3 else "data_size_scaling"
    filename = f"experiment1_ex_v2_p122k_n{total_m}m_a{a_percent:03d}_b{100-a_percent:03d}.json"
    return EXPERIMENT_CONFIG_DIR / section / filename


def recipe_model_kind(recipe: str) -> str:
    """Return the downstream implementation selected by a recipe name."""
    try:
        return RECIPE_MODEL_KIND[canonical_refiner_name(recipe)]
    except KeyError as error:
        raise ValueError(f"unknown refiner recipe: {recipe}") from error


def graph_node_source(recipe: str) -> str:
    """Return the per-track node input for one graph recipe."""
    sources = {
        "DNN-graph-mask": "valid",
        "DNN-graph-origin": "origin_probs",
        "DNN-graph-2layer": "track_embedding",
        "DNN-graph-1layer": "track_embedding",
        "DNN-graph-104": "track_embedding",
        GRAPH_107_RECIPE: "track_embedding",
        "DNN-graph-2layer-32d": "track_embedding",
        "DNN-graph-2layer-jet": "track_embedding",
    }
    try:
        return sources[canonical_refiner_name(recipe)]
    except KeyError as error:
        raise ValueError(f"{recipe} is not a graph recipe") from error


def graph_context_recipe(recipe: str) -> str:
    """Return the frozen pooled-feature selector for one graph recipe."""
    contexts = {
        "DNN-graph-mask": "DNN-origin",
        "DNN-graph-origin": "DNN-origin",
        "DNN-graph-2layer": "DNN-origin",
        "DNN-graph-1layer": "DNN-origin",
        "DNN-graph-104": "DNN-origin",
        GRAPH_107_RECIPE: "embed-origin-pair-statistics-context",
        "DNN-graph-2layer-32d": "DNN-origin",
        # This variant adds the frozen jet posterior to the two-layer graph classifier.
        "DNN-graph-2layer-jet": "embed-origin-jet-context",
    }
    try:
        return contexts[canonical_refiner_name(recipe)]
    except KeyError as error:
        raise ValueError(f"{recipe} is not a graph recipe") from error


def canonical_graph_overrides(overrides: dict[str, Any]) -> dict[str, Any]:
    canonical = {}
    for name, override in overrides.items():
        recipe = canonical_refiner_name(name)
        if recipe in canonical and isinstance(canonical[recipe], dict) and isinstance(override, dict):
            override = _deep_merge(canonical[recipe], override)
        canonical[recipe] = override
    return canonical


def _canonical_refiners(refiners: dict[str, Any]) -> dict[str, Any]:
    recipes = refiners.get("recipes", [])
    graph = refiners.get("graph")
    canonical = {**refiners, "recipes": [canonical_refiner_name(name) for name in recipes]}
    if isinstance(graph, dict) and isinstance(graph.get("recipe_overrides"), dict):
        overrides = canonical_graph_overrides(graph["recipe_overrides"])
        canonical["graph"] = {**graph, "recipe_overrides": overrides}
    return canonical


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
            "experiment components must contain exactly data, parallel, and refiner")
    values = {
        "config_kind": "experiment",
        "experiment": copy.deepcopy(raw.get("experiment")),
        "composition": {
            "version": COMPONENT_CONFIG_VERSION,
            "experiment_file_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "sources": {},
        },
    }
    for kind, reference in components.items():
        component, provenance = _load_component(source, kind, reference)
        values.update(component)
        values["composition"]["sources"][kind] = provenance

    overrides = raw.get("overrides", {})
    allowed_overrides = {"data", "parallel", "feature_cache", "refiners"}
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
    def upstream_experiment_name(self) -> str:
        """Name owning frozen Parallel checkpoints and feature-cache identity."""
        return str(self.values["experiment"].get(
            "upstream_experiment_name", self.study_name))

    @property
    def experiment_markers(self) -> dict[str, Any]:
        markers = self.values["experiment"].get("markers", {})
        return {
            "experiment_id": self.study_name,
            "label": markers.get("label", self.study_name),
            "tags": list(markers.get("tags", [])),
            "comparison_group": markers.get("comparison_group"),
            "variables": copy.deepcopy(markers.get("variables", {})),
        }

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
        experiment = self.values["experiment"]
        return Path(experiment["output_root"]) / self.upstream_experiment_name

    @property
    def parallel_output_directory(self) -> Path:
        """Directory owning the frozen Parallel checkpoints."""
        return self.upstream_output_directory / "parallel"

    @property
    def cache_identity_name(self) -> str:
        return self.upstream_experiment_name

    @property
    def refiner_output_experiment_name(self) -> str:
        """Experiment directory receiving downstream-refiner artifacts.

        An extension may keep its immutable manifest under a new study name
        while deliberately placing an added recipe beside the parent study's
        existing refiners.
        """
        return str(self.values["experiment"].get(
            "refiner_output_experiment_name", self.study_name))

    @property
    def refiner_output_directory(self) -> Path:
        experiment = self.values["experiment"]
        return (Path(experiment["output_root"])
                / self.refiner_output_experiment_name)

    @property
    def refiner_results_directory(self) -> Path:
        return self.refiner_output_directory / "refiner"

    @property
    def evaluation_results_directory(self) -> Path:
        return self.refiner_output_directory / "evaluation"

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
    def parallel(self) -> dict[str, Any]:
        return self.values["parallel"]

    @property
    def cache(self) -> dict[str, Any]:
        return self.values["feature_cache"]

    @property
    def refiners(self) -> dict[str, Any]:
        # Preserve the source names in values for the immutable manifest.
        return _canonical_refiners(self.values["refiners"])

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

    def parallel_directory(self, run: SeedRun) -> Path:
        return self.parallel_output_directory / run.output_name

    def checkpoint(self, run: SeedRun) -> Path:
        return self.parallel_directory(run) / self.parallel.get(
            "checkpoint", "best_jet.pt")

    def refiner_directory(
            self, run: SeedRun, recipe: str, downstream_seed: int) -> Path:
        """Directory of one refiner replicate under its frozen Parallel seed."""
        return (self.refiner_results_directory / run.output_name / refiner_output_id(recipe)
                / f"dnn_seed{int(downstream_seed)}")

    def evaluation_directory(
            self, run: SeedRun, recipe: str, downstream_seed: int) -> Path:
        """Locked-Y evaluation directory matching one refiner replicate."""
        return (self.evaluation_results_directory / run.output_name / refiner_output_id(recipe)
                / f"dnn_seed{int(downstream_seed)}")

    def parallel_evaluation_directory(self, run: SeedRun) -> Path:
        return self.evaluation_results_directory / run.output_name / "parallel"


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


def runtime_path(path: str) -> str:
    """Resolve the published configurations' storage paths at run time."""
    jetset = os.environ.get("SERIALFLAVOUR_JETSET")
    if jetset and path == "/data/yuyang/opendata/gn2_tt/mc-flavtag-ttbar-medium.h5":
        return Path(jetset).expanduser().resolve().as_posix()
    run_root = os.environ.get("SERIALFLAVOUR_RUN_ROOT")
    prefix = "/data/yuyang/SerialFlavour/"
    if run_root and path.startswith(prefix):
        relative = path.removeprefix(prefix)
        return (Path(run_root).expanduser().resolve() / relative).as_posix()
    return path


def load_study_config(path: str | Path, *, relocate_paths: bool = True) -> StudyConfig:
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
    for key in ("experiment", "data", "parallel", "feature_cache", "refiners"):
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
        if not isinstance(experiment.get("output_root"), str) or not experiment[
                "output_root"]:
            raise ValueError("experiment.output_root must be a non-empty path")
        upstream_name = experiment.get("upstream_experiment_name")
        if upstream_name is not None and (
                not isinstance(upstream_name, str)
                or not upstream_name
                or Path(upstream_name).name != upstream_name
                or upstream_name in {".", ".."}):
            raise ValueError(
                "experiment.upstream_experiment_name must be a safe directory name")
    markers = experiment.get("markers", {})
    if not isinstance(markers, dict):
        raise ValueError("experiment.markers must be an object")
        if set(markers) - {"label", "tags", "comparison_group", "variables"}:
            raise ValueError(
                "experiment.markers may only define label, tags, comparison_group, "
                "and variables")
    for key in ("label", "comparison_group"):
        value = markers.get(key)
        if value is not None and (not isinstance(value, str) or not value.strip()):
            raise ValueError(f"experiment.markers.{key} must be a non-empty string")
    tags = markers.get("tags", [])
    if (
            not isinstance(tags, list)
            or any(not isinstance(tag, str) or not tag.strip() for tag in tags)
            or len({tag.strip() for tag in tags}) != len(tags)):
        raise ValueError(
            "experiment.markers.tags must be a list of unique non-empty strings")
    variables = markers.get("variables", {})
    allowed_variable_types = (str, int, float, bool, type(None))
    if (
            not isinstance(variables, dict)
            or any(not isinstance(key, str) or not key.strip() for key in variables)
            or any(not isinstance(value, allowed_variable_types)
                   for value in variables.values())):
        raise ValueError(
            "experiment.markers.variables must map non-empty strings to JSON scalars")

    sizes = values["data"].get("sizes", {})
    for split in REQUIRED_SPLITS:
        if split == "b_train":
            continue
        _require_positive_int(sizes, split)
    _require_nonnegative_int(sizes, "b_train")
    shared_validation = values["data"].get("shared_validation", False)
    if not isinstance(shared_validation, bool):
        raise ValueError("data.shared_validation must be a boolean")
    if shared_validation and sizes["a_val"] != sizes["b_val"]:
        raise ValueError(
            "shared validation requires data.sizes.a_val == data.sizes.b_val")
    _require_positive_int(values["data"], "data_seed")
    for key in ("train_file", "split_dir", "processed_cache_dir"):
        if not isinstance(values["data"].get(key), str) or not values["data"][key]:
            raise ValueError(f"data.{key} must be a non-empty path")
    if "y_test_reference_split_dir" in values["data"]:
        reference = values["data"]["y_test_reference_split_dir"]
        if not isinstance(reference, str) or not reference:
            raise ValueError("data.y_test_reference_split_dir must be a non-empty path")
    _require_positive_int(values["data"], "top_k")
    jet_fields = values["data"].get("jet_fields")
    if (
            not isinstance(jet_fields, list)
            or not jet_fields
            or any(not isinstance(field, str) or not field for field in jet_fields)
            or len(set(jet_fields)) != len(jet_fields)):
        raise ValueError("data.jet_fields must be a non-empty unique string list")
    truth_vertex = values["data"].get("truth_vertex", {})
    if truth_vertex.get("field") != "ftagTruthVertexIndex":
        raise ValueError(
            "data.truth_vertex.field must be 'ftagTruthVertexIndex'")
    if truth_vertex.get("premerged") is not True:
        raise ValueError("data.truth_vertex.premerged must be true")
    if truth_vertex.get("merge_distance_mm") != 0.1:
        raise ValueError(
            "data.truth_vertex.merge_distance_mm must be 0.1 for GN2 labels")
    normalization = values["data"].get("normalization", {})
    if normalization.get("enabled") is not True:
        raise ValueError("data.normalization.enabled must be true")
    if normalization.get("source_split") != "a_train":
        raise ValueError("data.normalization.source_split must be 'a_train'")
    if (
            not isinstance(normalization.get("epsilon"), (int, float))
            or normalization["epsilon"] <= 0):
        raise ValueError("data.normalization.epsilon must be positive")
    flavour_sampling = values["data"].get("flavour_sampling", {"mode": "balanced"})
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
        # These names are production defaults, not fields repeated in every
        # lightweight experiment component.
        from src.config import _DEFAULTS
        jet_class_names = values.get(
            "jet_class_names", _DEFAULTS["jet_class_names"])
        if set(class_ratios) != set(jet_class_names):
            raise ValueError(
                "data.flavour_sampling.class_ratios must define every jet class")
        if any(
                not isinstance(value, (int, float)) or value <= 0
                for value in class_ratios.values()):
            raise ValueError(
                "data.flavour_sampling.class_ratios values must be positive")
    resampling = values["data"].get("kinematic_resampling", {})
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

    raw_seeds = values["parallel"].get("seeds")
    if not isinstance(raw_seeds, list) or not raw_seeds:
        raise ValueError("parallel.seeds must be a non-empty list")
    if values["parallel"].get("training", {}).get("gpu_ids", [-1]) != [-1]:
        raise ValueError(
            "parallel.training.gpu_ids must remain [-1]; select physical GPUs "
            "in the run script")
    runs = []
    for item in raw_seeds:
        if not isinstance(item, dict):
            raise ValueError("each parallel seed must define seed and output_name")
        seed = item.get("seed")
        output_name = item.get("output_name")
        if not isinstance(seed, int) or seed < 0:
            raise ValueError("parallel seed must be a non-negative integer")
        if not isinstance(output_name, str) or not output_name.strip():
            raise ValueError("parallel output_name must be a non-empty string")
        normalized_name = output_name.strip("/")
        if (
                not normalized_name
                or normalized_name == "."
                or Path(output_name).is_absolute()
                or ".." in Path(output_name).parts):
            raise ValueError("parallel output_name must be a safe relative directory")
        if "gpu_ids" in item:
            raise ValueError(
                "parallel seed entries cannot define gpu_ids; select physical "
                "GPUs in the run script")
        runs.append(SeedRun(seed, normalized_name))
    if len({run.seed for run in runs}) != len(runs):
        raise ValueError("parallel seeds must be unique")
    if len({run.output_name for run in runs}) != len(runs):
        raise ValueError("parallel output_name values must be unique")
    checkpoint = values["parallel"].get("checkpoint", "best_jet.pt")
    if not isinstance(checkpoint, str) or not checkpoint:
        raise ValueError("parallel.checkpoint must be a safe relative path")
    checkpoint_path = Path(checkpoint)
    if (
            checkpoint_path.is_absolute()
            or ".." in checkpoint_path.parts):
        raise ValueError("parallel.checkpoint must be a safe relative path")
    model = values["parallel"].get("model", {})
    for key in ("d_model", "n_heads", "n_layers", "d_ffn"):
        if key in model:
            _require_positive_int(model, key)
    if (
            "d_model" in model
            and "n_heads" in model
            and model["d_model"] % model["n_heads"]):
        raise ValueError("parallel.model.d_model must be divisible by n_heads")
    if "dropout" in model and (
            not isinstance(model["dropout"], (int, float))
            or not 0 <= model["dropout"] < 1):
        raise ValueError("parallel.model.dropout must be in [0, 1)")
    projection_dim = model.get("track_projection_dim")
    if projection_dim is not None and (
            not isinstance(projection_dim, int) or projection_dim <= 0):
        raise ValueError(
            "parallel.model.track_projection_dim must be null or a positive integer")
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
                f"parallel.model.{key} must be a non-empty list of positive integers")
    training = values["parallel"].get("training", {})
    for key in ("batch_size", "epochs", "checkpoint_interval"):
        _require_positive_int(training, key)
    if (
            not isinstance(training.get("lr"), (int, float))
            or training["lr"] <= 0):
        raise ValueError("parallel.training.lr must be positive")
    resolve_lr_scheduler(
        training.get("lr_scheduler"), initial_lr=training["lr"],
        default_patience=8)
    if (
            not isinstance(training.get("weight_decay"), (int, float))
            or training["weight_decay"] < 0):
        raise ValueError("parallel.training.weight_decay must be non-negative")
    tensorboard = training.get("tensorboard", {})
    if not isinstance(tensorboard, dict):
        raise ValueError("parallel.training.tensorboard must be an object")
    if set(tensorboard) - {"enabled", "subdir"}:
        raise ValueError(
            "parallel.training.tensorboard may only define enabled and subdir")
    if not isinstance(tensorboard.get("enabled", True), bool):
        raise ValueError("parallel.training.tensorboard.enabled must be a boolean")
    subdir = tensorboard.get("subdir", "tensorboard")
    if (
            not isinstance(subdir, str)
            or not subdir
            or Path(subdir).is_absolute()
            or ".." in Path(subdir).parts):
        raise ValueError(
            "parallel.training.tensorboard.subdir must be a safe relative path")
    for key in ("torch_compile", "dense_pair_loss"):
        if not isinstance(training.get(key, False), bool):
            raise ValueError(f"parallel.training.{key} must be a boolean")
    compile_mode = training.get("torch_compile_mode", "reduce-overhead")
    if (
            not isinstance(compile_mode, str)
            or compile_mode not in {
                "default", "reduce-overhead", "max-autotune",
                "max-autotune-no-cudagraphs"}):
        raise ValueError(
            "parallel.training.torch_compile_mode must be one of default, "
            "reduce-overhead, max-autotune, max-autotune-no-cudagraphs")
    for key, value in values["parallel"].get("loss_weights", {}).items():
        if key not in {"jet", "origin", "pair"}:
            raise ValueError(f"unknown parallel loss weight: {key}")
        if not isinstance(value, (int, float)) or value < 0:
            raise ValueError(f"parallel.loss_weights.{key} must be non-negative")
    class_weights = values["parallel"].get("class_weights", {})
    if set(class_weights) != {"jet_class_weights", "origin_class_weights"}:
        raise ValueError(
            "parallel.class_weights must define jet_class_weights and "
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
                f"parallel.class_weights.{key} must contain "
                f"{expected_length} positive numbers")
    dtype = values["feature_cache"].get("dtype", "float32")
    if dtype not in {"float16", "float32"}:
        raise ValueError("feature_cache.dtype must be float16 or float32")
    cache_splits = tuple(values["feature_cache"].get(
        "splits", ("b_train", "b_val", "y_test")))
    if not cache_splits or set(cache_splits) - set(REQUIRED_SPLITS):
        raise ValueError("feature_cache.splits contains an unknown split")
    required_downstream = (
        {"b_train", "b_val", "y_test"}
        if values["data"]["sizes"]["b_train"] > 0
        else {"y_test"})
    if not required_downstream.issubset(cache_splits):
        raise ValueError(
            "feature_cache.splits does not include the splits required by this route")
    if not isinstance(values["feature_cache"].get("root"), str) or not values[
            "feature_cache"]["root"]:
        raise ValueError("feature_cache.root must be a non-empty path")
    _require_positive_int(values["feature_cache"], "batch_size")

    refiners = _canonical_refiners(values["refiners"])
    recipes = refiners.get("recipes", [])
    if not recipes or len(set(recipes)) != len(recipes) or set(recipes) - set(RECIPE_MODEL_KIND):
        raise ValueError(
            f"refiners.recipes must be distinct names from {sorted(RECIPE_MODEL_KIND)}")
    if values["refiners"].get("seed_pairing") != "cartesian":
        raise ValueError(
            "refiners.seed_pairing must be 'cartesian' for independent "
            "Parallel/refiner seed replicates")
    downstream_seeds = values["refiners"].get("downstream_seeds")
    if (
            not isinstance(downstream_seeds, list)
            or not downstream_seeds
            or any(not isinstance(seed, int) or seed < 0 for seed in downstream_seeds)
            or len(set(downstream_seeds)) != len(downstream_seeds)):
        raise ValueError(
            "refiners.downstream_seeds must be a non-empty list of unique "
            "non-negative integers")
    dnn = values["refiners"].get("dnn", {})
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
    dnn_tensorboard = dnn.get("tensorboard", {})
    if not isinstance(dnn_tensorboard, dict):
        raise ValueError("refiners.dnn.tensorboard must be an object")
    if set(dnn_tensorboard) - {"enabled", "subdir"}:
        raise ValueError(
            "refiners.dnn.tensorboard may only define enabled and subdir")
    if not isinstance(dnn_tensorboard.get("enabled", True), bool):
        raise ValueError("refiners.dnn.tensorboard.enabled must be a boolean")
    dnn_tensorboard_subdir = dnn_tensorboard.get("subdir", "tensorboard")
    if (
            not isinstance(dnn_tensorboard_subdir, str)
            or not dnn_tensorboard_subdir
            or Path(dnn_tensorboard_subdir).is_absolute()
            or ".." in Path(dnn_tensorboard_subdir).parts):
        raise ValueError(
            "refiners.dnn.tensorboard.subdir must be a safe relative path")

    if any(recipe in GRAPH_RECIPES for recipe in recipes):
        graph_root = values["feature_cache"].get("graph_root")
        if not isinstance(graph_root, str) or not graph_root:
            raise ValueError(
                "feature_cache.graph_root is required for graph refiners")
        graph_dtype = values["feature_cache"].get("graph_dtype", "float32")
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
        recipe_overrides = graph.get("recipe_overrides", {})
        if not isinstance(recipe_overrides, dict):
            raise ValueError("refiners.graph.recipe_overrides must be an object")
        unknown_override_recipes = set(recipe_overrides) - set(GRAPH_RECIPES)
        if unknown_override_recipes:
            raise ValueError(
                "refiners.graph.recipe_overrides contains unknown graph recipe(s): "
                f"{sorted(unknown_override_recipes)}")
        for recipe, override in recipe_overrides.items():
            if (not isinstance(override, dict) or not override
                    or not set(override).issubset({"num_layers", "hidden_dim"})):
                raise ValueError(
                    "refiners.graph.recipe_overrides entries may define only "
                    "num_layers and hidden_dim, with at least one field")
            for key in override:
                _require_positive_int(override, key)
        graph_tensorboard = graph.get("tensorboard", {})
        if not isinstance(graph_tensorboard, dict):
            raise ValueError("refiners.graph.tensorboard must be an object")
        if set(graph_tensorboard) - {"enabled", "subdir"}:
            raise ValueError(
                "refiners.graph.tensorboard may only define enabled and subdir")
    # Derive the readout objective from the upstream jet objective. Including
    # it in the resolved config distinguishes historical unweighted readouts
    # even when the source JSON is unchanged.
    for kind in ("dnn", "graph"):
        if kind in values["refiners"]:
            loss = {
                "name": "weighted_cross_entropy",
                "class_weights_source": "parallel.class_weights.jet_class_weights",
                "class_weights": list(class_weights["jet_class_weights"]),
            }
            configured_loss = values["refiners"][kind].get("loss")
            if configured_loss is not None and configured_loss != loss:
                raise ValueError(f"refiners.{kind}.loss must match the upstream jet objective")
            values["refiners"][kind]["loss"] = loss
    if relocate_paths:
        for section, keys in (
            (experiment, ("output_root",)),
            (values["data"], ("train_file", "split_dir", "processed_cache_dir",
                              "y_test_reference_split_dir")),
            (values["data"].get("refiner_train_selection", {}), ("parent_split_dir", "file")),
            (values["feature_cache"], ("root", "graph_root")),
        ):
            for key in keys:
                if isinstance(section, dict) and isinstance(section.get(key), str):
                    section[key] = runtime_path(section[key])
    return StudyConfig(source, values, tuple(runs))


def parallel_values(study: StudyConfig, run: SeedRun, *, stage: str) -> dict[str, Any]:
    """Return the fully resolved runtime config for one Parallel seed.

    Project-wide defaults come from the production ``src`` package.  The
    A/B/Y split and output fields below belong only to this experiment and are
    consumed by :class:`ParallelRuntimeConfig`.
    """
    from src.config import _DEFAULTS

    data = study.data
    parallel = study.parallel
    values = copy.deepcopy(_DEFAULTS)
    values.update({
        "runtime_config_version": "parallel_refine_runtime_v3",
        "experiment_config": str(study.path),
        "experiment_config_sha256": study.source_sha256,
        "experiment_name": run.output_name,
        "stage": stage,
        "model_type": "parallel_origin_vertex_jet",
        "use_pair_target": True,
        "seed": run.seed,
        "data_seed": data["data_seed"],
        "train_file": data["train_file"],
        "split_dir": data["split_dir"],
        "cache_dir": data["processed_cache_dir"],
        "feature_cache_dir": study.cache["root"],
        "feature_cache_dtype": study.cache.get("dtype", "float32"),
        "output_dir": str(study.parallel_output_directory),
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
    if "y_test_reference_split_dir" in data:
        values["y_test_reference_split_dir"] = data["y_test_reference_split_dir"]
    values.update(parallel.get("model", {}))
    values.update(parallel.get("training", {}))
    tensorboard = parallel.get("training", {}).get("tensorboard", {})
    values.update({
        "tensorboard_enabled": tensorboard.get("enabled", True),
        "tensorboard_subdir": tensorboard.get("subdir", "tensorboard"),
    })
    loss_weights = parallel.get("loss_weights", {})
    class_weights = parallel["class_weights"]
    values.update({
        "lambda_jet": loss_weights.get("jet", 1.0),
        "lambda_origin": loss_weights.get("origin", 1.0),
        "lambda_pair": loss_weights.get("pair", 1.0),
        "jet_class_weights": list(class_weights["jet_class_weights"]),
        "origin_class_weights": list(class_weights["origin_class_weights"]),
    })
    return values


class ParallelRuntimeConfig:
    """Small typed-by-convention container for the resolved experiment config.

    The production Parallel model only requires the standard ``src.config``
    attributes.  The additional attributes expose A/B/Y split locations and
    sizes without teaching the production Config class about this experiment.
    """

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


def active_parallel_config(
        study: StudyConfig, run: SeedRun, *, stage: str = "parallel"
) -> ParallelRuntimeConfig:
    return ParallelRuntimeConfig(parallel_values(study, run, stage=stage))


def write_json_atomic(path: str | Path, payload: Any) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(destination)


def write_experiment_manifest(study: StudyConfig) -> Path:
    """Write one immutable-identity manifest shared by all study stages."""
    path = study.data_directory / "experiment_manifest.json"
    payload = {
        "version": EXPERIMENT_MANIFEST_VERSION,
        "study_name": study.study_name,
        "upstream_experiment_name": study.upstream_experiment_name,
        "refiner_output_experiment_name": study.refiner_output_experiment_name,
        "experiment_markers": study.experiment_markers,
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


def materialize_parallel_config(
        study: StudyConfig, run: SeedRun, *, stage: str) -> Path:
    if stage == "data":
        directory = study.data_directory / "resolved_configs"
    elif stage == "parallel":
        directory = study.parallel_output_directory / "resolved_configs"
    else:
        raise ValueError(f"unknown result stage for resolved config: {stage}")
    path = directory / f"{run.output_name}.json"
    write_json_atomic(path, parallel_values(study, run, stage=stage))
    return path
