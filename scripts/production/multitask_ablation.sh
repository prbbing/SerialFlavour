#!/usr/bin/env bash
# Upstream multi-task ablation at 3M and A/B 100/0.
set -euo pipefail

# Run configuration: the three new ablations (five seeds each).
# The full-training 100/0 baseline is also used elsewhere in the paper.
all_configs=(
    configs/parallel_refine/experiments/multitask_training/upstream_aux_ablation_p122k_n3m_a100_b000_jet_only.json
    configs/parallel_refine/experiments/multitask_training/upstream_aux_ablation_p122k_n3m_a100_b000_jet_origin.json
    configs/parallel_refine/experiments/multitask_training/upstream_aux_ablation_p122k_n3m_a100_b000_jet_vertex.json
)
baseline_config=configs/parallel_refine/experiments/training_data_allocation/experiment1_ex_v2_p122k_n3m_a100_b000.json

# Runtime settings. Environment variables override these defaults.
python_bin=${PYTHON:-python}
node_count=${NODE_COUNT:-1}
node_rank=${NODE_RANK:-0}
workers=${PREPARE_WORKERS:-8}
retries=${RETRIES:-1}
patience=100
min_free_gb=${MIN_FREE_GB:-200}
space_path=${SPACE_PATH:-${SERIALFLAVOUR_RUN_ROOT:-/data}}
log_base=${LOG_BASE:-logs/parallel_refine/upstream_aux_ablation/full}
node_log="$log_base/node${node_rank}"
visible_gpus=${CUDA_VISIBLE_DEVICES:-}
gpu_spec=${GPU_POOL:-${visible_gpus//,/ }}
gpu_spec=${gpu_spec:-0 1 2 3}
read -r -a gpu_pool <<< "$gpu_spec"
refine_gpus=${REFINE_GPUS:-$(( ${#gpu_pool[@]} > 1 ? ${#gpu_pool[@]} - 1 : 1 ))}


usage() {
    cat <<'HELP'
Usage: bash scripts/production/multitask_ablation.sh [--include-baseline] [--dry-run | --prepare-only]

GPU_POOL="0 1 2 3"   GPUs reserved for this run; one queue unit per GPU.
                     Defaults to numeric CUDA_VISIBLE_DEVICES, else 0 1 2 3.
NODE_COUNT=1          Number of independent nodes sharing data/result storage.
NODE_RANK=0           This node's zero-based configuration shard (rank < count).
PYTHON=python         Python executable from the activated training environment.
PREPARE_WORKERS=8     CPU processes used for shared processed-cache preparation.
RETRIES=1             Additional retries per stage; partial outputs are rebuilt.
REFINE_GPUS=GPUs-1    Queue compatibility option; no downstream jobs in this run.
LOG_BASE=logs/parallel_refine/upstream_aux_ablation/full
MIN_FREE_GB=200       Minimum free GiB before preparation and queue launch.
SPACE_PATH            Filesystem to check (defaults to SERIALFLAVOUR_RUN_ROOT or /data).

--include-baseline   Include the full multi-task 100/0 baseline in the queue.
--dry-run            Validate all configs and print this shard's commands.
                     Does not create logs, caches, manifests or train models.
--prepare-only       Prepare this shard's manifests and shared processed caches.
--help               Print this help.

Nodes run independent jobs, not DDP. Each GPU runs one upstream/cache/evaluation
stage at a time. All three configs have B-train=0: no refiners are trained.
Without --include-baseline the three ablations use the shared baseline split.
Re-running skips completed seeds; incomplete training restarts its stage.
After successful evaluation the worker prunes only that seed's frozen/graph
caches. Checkpoints, processed caches and evaluation results are retained.
HELP
}

dry_run=0
prepare_only=0
include_baseline=0
for arg in "$@"; do
    case "$arg" in
        --dry-run) dry_run=1 ;;
        --prepare-only) prepare_only=1 ;;
        --include-baseline) include_baseline=1 ;;
        --help|-h) usage; exit 0 ;;
        *) printf 'ERROR: unknown argument: %s\n' "$arg" >&2; exit 2 ;;
    esac
done
if ((dry_run && prepare_only)); then
    echo 'ERROR: --dry-run and --prepare-only are mutually exclusive' >&2
    exit 2
fi

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$root"

# Validate numeric shell options before arithmetic or any filesystem changes.
for value in "$node_count" "$node_rank" "$workers" "$retries" \
             "$refine_gpus" "$min_free_gb"; do
    if [[ ! "$value" =~ ^(0|[1-9][0-9]*)$ ]]; then
        printf 'ERROR: expected a non-negative decimal integer, got %s\n' "$value" >&2
        exit 2
    fi
done
if ((node_count < 1 || node_count > ${#all_configs[@]} + include_baseline || node_rank >= node_count ||
     workers < 1 || refine_gpus < 1 ||
     refine_gpus > ${#gpu_pool[@]})); then
    echo 'ERROR: invalid node rank/count, workers or REFINE_GPUS' >&2
    exit 2
fi
declare -A seen_gpus=()
for gpu in "${gpu_pool[@]}"; do
    if [[ ! "$gpu" =~ ^(0|[1-9][0-9]*)$ || -n "${seen_gpus[$gpu]:-}" ]]; then
        echo 'ERROR: GPU_POOL must contain distinct non-negative numeric GPU IDs' >&2
        exit 2
    fi
    seen_gpus[$gpu]=1
done



# Resolve the entire matrix before preparing data or launching any workers.
# Command substitution preserves the validator's failure status.
metadata=$("$python_bin" - "$baseline_config" "${all_configs[@]}" <<'PY'
import copy
from pathlib import Path
import sys
from src.parallel_refine.config import load_study_config

baseline = load_study_config(sys.argv[1])
studies = [load_study_config(path) for path in sys.argv[2:]]
if len(studies) != 3:
    raise ValueError('expected three ablation configs')
seen = set()
outputs = set()
for study in studies:
    if study.study_name != study.path.stem or study.data != baseline.data:
        raise ValueError('ablation must reuse the baseline data and a unique experiment name')
    if study.seeds != baseline.seeds or [r.seed for r in study.seeds] != [1, 2, 3, 4, 5]:
        raise ValueError('expected baseline seeds 1-5')
    expected = copy.deepcopy(baseline.parallel)
    expected['loss_weights'] = study.parallel['loss_weights']
    if study.parallel != expected:
        raise ValueError('non-loss upstream settings differ from baseline')
    weights = study.parallel['loss_weights']
    seen.add((weights['jet'], weights['origin'], weights['pair']))
    if study.output_directory == baseline.output_directory or study.output_directory in outputs:
        raise ValueError('output directories must be independent')
    outputs.add(study.output_directory)
if seen != {(1, 0, 0), (1, 0.5, 0), (1, 0, 1.5)}:
    raise ValueError('unexpected auxiliary loss matrix')
for helper in ('_recipe_queue.py', '_seed_worker.py'):
    if not (Path('scripts/production') / helper).is_file():
        raise FileNotFoundError(helper)
print(baseline.data['split_dir'])
print(len(baseline.seeds))
print(0)
PY
)
source scripts/production/_shared_split.sh
if ((include_baseline)); then
    all_configs+=("$baseline_config")
fi
run_shared_split_grid "Upstream multi-task ablation" upstream_aux_ablation a_train a_val y_test
