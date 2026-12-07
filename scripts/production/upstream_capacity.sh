#!/usr/bin/env bash
# Transformer parameter comparisons at 3M and A/B 100/0.
set -euo pipefail

usage() {
    cat <<'HELP'
Usage: bash scripts/production/upstream_capacity.sh [--jet-heads] [--dry-run | --prepare-only]

GPU_POOL="0 1 2 3"   GPUs reserved for this run; one queue unit per GPU.
                     Defaults to numeric CUDA_VISIBLE_DEVICES, else 0 1 2 3.
NODE_COUNT=1          Number of independent nodes sharing data/result storage.
NODE_RANK=0           This node's zero-based configuration shard (rank < count).
PYTHON=python         Python executable from the activated training environment.
PREPARE_WORKERS=8     CPU processes used for shared processed-cache preparation.
RETRIES=1             Additional retries per stage; partial outputs are rebuilt.
PATIENCE=100          Upstream early-stopping patience, matching the current run.
REFINE_GPUS=GPUs-1    Refinement concurrency while upstream work remains queued.
LOG_BASE              Defaults to logs/parallel_refine/<campaign>/full.
MIN_FREE_GB=200       Minimum free GiB before preparation and queue launch.
SPACE_PATH            Filesystem to check (defaults to SERIALFLAVOUR_RUN_ROOT or /data).

--jet-heads          Run the three matched-budget jet heads from Discussion.
                     The default runs the three Transformer widths from Results.
--dry-run            Validate all configs and print this shard's commands.
                     Does not create logs, caches, manifests or train models.
--prepare-only       Prepare this shard's manifests and shared processed caches.
--help               Print this help.

Nodes run independent jobs, not DDP. All 15 upstream seed jobs share one
dynamic queue per node, one unit per GPU. A freed GPU takes the next ready
stage immediately, including jobs from another configuration. No B caches or
downstream models are trained at A/B 100/0.
Re-running skips completed seeds; incomplete training restarts its stage.
After successful evaluation the worker prunes only that seed's frozen/graph
caches. Checkpoints, processed caches and evaluation results are retained.
HELP
}

dry_run=0
prepare_only=0
jet_heads=0
for arg in "$@"; do
    case "$arg" in
        --dry-run) dry_run=1 ;;
        --prepare-only) prepare_only=1 ;;
        --jet-heads) jet_heads=1 ;;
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
python_bin=${PYTHON:-python}
node_count=${NODE_COUNT:-1}
node_rank=${NODE_RANK:-0}
workers=${PREPARE_WORKERS:-8}
retries=${RETRIES:-1}
patience=${PATIENCE:-100}
min_free_gb=${MIN_FREE_GB:-200}
space_path=${SPACE_PATH:-${SERIALFLAVOUR_RUN_ROOT:-/data}}
if ((jet_heads)); then
    campaign=experiment2_jet_head_v2
    label="Matched-budget jet heads"
else
    campaign=experiment2_v2
    label="Transformer width scan"
fi
log_base=${LOG_BASE:-logs/parallel_refine/$campaign/full}
node_log="$log_base/node${node_rank}"
visible_gpus=${CUDA_VISIBLE_DEVICES:-}
gpu_spec=${GPU_POOL:-${visible_gpus//,/ }}
gpu_spec=${gpu_spec:-0 1 2 3}
read -r -a gpu_pool <<< "$gpu_spec"
refine_gpus=${REFINE_GPUS:-$(( ${#gpu_pool[@]} > 1 ? ${#gpu_pool[@]} - 1 : 1 ))}

# Validate numeric shell options before arithmetic or any filesystem changes.
for value in "$node_count" "$node_rank" "$workers" "$retries" "$patience" \
             "$refine_gpus" "$min_free_gb"; do
    if [[ ! "$value" =~ ^(0|[1-9][0-9]*)$ ]]; then
        printf 'ERROR: expected a non-negative decimal integer, got %s\n' "$value" >&2
        exit 2
    fi
done
if ((node_count < 1 || node_count > 3 || node_rank >= node_count ||
     workers < 1 || patience < 1 || refine_gpus < 1 ||
     refine_gpus > ${#gpu_pool[@]})); then
    echo 'ERROR: invalid node rank/count, workers, patience or REFINE_GPUS' >&2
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

if ((jet_heads)); then
    all_configs=(
        configs/parallel_refine/experiments/downstream_model_complexity/experiment2_jet_head_v2_p139k_n3m_a100_b000.json
        configs/parallel_refine/experiments/downstream_model_complexity/experiment2_jet_head_v2_p146k_n3m_a100_b000.json
        configs/parallel_refine/experiments/downstream_model_complexity/experiment2_jet_head_v2_p163k_n3m_a100_b000.json
    )
else
    all_configs=(
        configs/parallel_refine/experiments/upstream_model_complexity/experiment2_v2_p142k_n3m_a100_b000.json
        configs/parallel_refine/experiments/upstream_model_complexity/experiment2_v2_p164k_n3m_a100_b000.json
        configs/parallel_refine/experiments/upstream_model_complexity/experiment2_v2_p188k_n3m_a100_b000.json
    )
fi

# Resolve the entire matrix before preparing data or launching any workers.
# Command substitution preserves the validator's failure status.
metadata=$("$python_bin" - "$jet_heads" "${all_configs[@]}" <<'PY'
from pathlib import Path
import sys
from src.parallel_refine.config import allocation_config_path, load_study_config

jet_heads = sys.argv[1] == "1"
studies = [load_study_config(path) for path in sys.argv[2:]]
assert len(studies) == 3
reference = studies[0]
assert reference.data['sizes'] == dict(a_train=2100000, a_val=300000,
                                     b_train=0, b_val=300000, y_test=600000)
assert reference.data['shared_validation'] is True
for study in studies:
    assert study.study_name == study.path.stem
    assert study.data == reference.data, 'all configurations must use identical data'
    assert study.seeds == reference.seeds
    assert [run.seed for run in study.seeds] == [1, 2, 3, 4, 5]
    assert 'y_test' in study.cache['splits']
    if not jet_heads:
        assert study.cache['splits'] == ['y_test']
    assert study.parallel['training'] == reference.parallel['training']
    assert study.parallel['loss_weights'] == reference.parallel['loss_weights']
if jet_heads:
    baseline = load_study_config(allocation_config_path(3, 100))
    for study, (dims, parameters, refiner) in zip(studies, (
            ([132, 66, 33], 138801, 'DNN-embed'),
            ([164, 82, 41], 146337, 'DNN-ori-pair'),
            ([222, 110, 55], 162923, 'DNN-graph')), strict=True):
        assert study.data == baseline.data and study.seeds == baseline.seeds
        assert study.parallel == {
            **baseline.parallel,
            'model': {**baseline.parallel['model'], 'jet_head_hidden_dims': dims},
        }
        variables = study.experiment_markers['variables']
        assert (variables['parallel_parameters'], variables['matched_refiner']) == (parameters, refiner)
else:
    for study, (variant, width, parameters) in zip(studies, (
            ('B', 52, 142421), ('F', 56, 164333), ('G', 60, 187813)), strict=True):
        model = study.parallel['model']
        assert (model['d_model'], model['d_ffn']) == (width, 2 * width)
        assert (model['n_layers'], model['n_heads']) == (6, 4)
        assert model['task_head_hidden_dims'] == [16]
        assert model['track_projection_dim'] is None
        variables = study.experiment_markers['variables']
        assert (variables['variant'], variables['parallel_parameters']) == (variant, parameters)
for helper in ('_recipe_queue.py', '_seed_worker.py'):
    assert (Path('scripts/production') / helper).is_file()
print(reference.data['split_dir'])
print(len(reference.seeds))
print(0)
PY
)
source scripts/production/_shared_split.sh
run_shared_split_grid "$label" "$campaign" a_train a_val y_test
