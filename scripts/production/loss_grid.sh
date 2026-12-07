#!/usr/bin/env bash
# Experiment 3: 16 loss-weight configurations, dependency-aware GPU queue.
# Reuses the existing production queue and seed worker without changing them.
set -euo pipefail

usage() {
    cat <<'HELP'
Usage: bash scripts/production/loss_grid.sh [--all-recipes] [--dry-run | --prepare-only]

GPU_POOL="0 1 2 3"   GPUs reserved for this run; one queue unit per GPU.
                     Defaults to numeric CUDA_VISIBLE_DEVICES, else 0 1 2 3.
NODE_COUNT=1          Number of independent nodes sharing data/result storage.
NODE_RANK=0           This node's zero-based configuration shard (rank < count).
PYTHON=python         Python executable from the activated training environment.
PREPARE_WORKERS=8     CPU processes used for shared processed-cache preparation.
RETRIES=1             Additional retries per stage; partial outputs are rebuilt.
PATIENCE=100          Upstream early-stopping patience, matching the current run.
REFINE_GPUS=GPUs-1    Refinement concurrency while upstream work remains queued.
LOG_BASE=logs/parallel_refine/experiment3/full
MIN_FREE_GB=200       Minimum free GiB before preparation and queue launch.
SPACE_PATH            Filesystem to check (defaults to SERIALFLAVOUR_RUN_ROOT or /data).

--all-recipes        Include every configured supplementary refiner. Default: DNN-ori-pair.
--dry-run            Validate all configs and print this shard's commands.
                     Does not create logs, caches, manifests or train models.
--prepare-only       Prepare this shard's manifests and shared processed caches.
--help               Print this help.

Nodes run independent jobs, not DDP. Each recipe unit launches the configured
five downstream seeds on its assigned GPU, as in the existing production queue.
Re-running skips completed seeds; incomplete training restarts its stage.
After successful evaluation the worker prunes only that seed's frozen/graph
caches. Checkpoints, processed caches and evaluation results are retained.
HELP
}

dry_run=0
prepare_only=0
all_recipes=0
for arg in "$@"; do
    case "$arg" in
        --dry-run) dry_run=1 ;;
        --prepare-only) prepare_only=1 ;;
        --all-recipes) all_recipes=1 ;;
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
log_base=${LOG_BASE:-logs/parallel_refine/experiment3/full}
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
if ((node_count < 1 || node_count > 16 || node_rank >= node_count ||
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

all_configs=(
    configs/parallel_refine/experiments/loss_grid_scan/experiment3_p122k_n3m_a075_b025_origin0p2_pair0p2.json
    configs/parallel_refine/experiments/loss_grid_scan/experiment3_p122k_n3m_a075_b025_origin0p2_pair0p5.json
    configs/parallel_refine/experiments/loss_grid_scan/experiment3_p122k_n3m_a075_b025_origin0p2_pair1p0.json
    configs/parallel_refine/experiments/loss_grid_scan/experiment3_p122k_n3m_a075_b025_origin0p2_pair1p5.json
    configs/parallel_refine/experiments/loss_grid_scan/experiment3_p122k_n3m_a075_b025_origin0p5_pair0p2.json
    configs/parallel_refine/experiments/loss_grid_scan/experiment3_p122k_n3m_a075_b025_origin0p5_pair0p5.json
    configs/parallel_refine/experiments/loss_grid_scan/experiment3_p122k_n3m_a075_b025_origin0p5_pair1p0.json
    configs/parallel_refine/experiments/loss_grid_scan/experiment3_p122k_n3m_a075_b025_origin0p5_pair1p5.json
    configs/parallel_refine/experiments/loss_grid_scan/experiment3_p122k_n3m_a075_b025_origin1p0_pair0p2.json
    configs/parallel_refine/experiments/loss_grid_scan/experiment3_p122k_n3m_a075_b025_origin1p0_pair0p5.json
    configs/parallel_refine/experiments/loss_grid_scan/experiment3_p122k_n3m_a075_b025_origin1p0_pair1p0.json
    configs/parallel_refine/experiments/loss_grid_scan/experiment3_p122k_n3m_a075_b025_origin1p0_pair1p5.json
    configs/parallel_refine/experiments/loss_grid_scan/experiment3_p122k_n3m_a075_b025_origin1p5_pair0p2.json
    configs/parallel_refine/experiments/loss_grid_scan/experiment3_p122k_n3m_a075_b025_origin1p5_pair0p5.json
    configs/parallel_refine/experiments/loss_grid_scan/experiment3_p122k_n3m_a075_b025_origin1p5_pair1p0.json
    configs/parallel_refine/experiments/loss_grid_scan/experiment3_p122k_n3m_a075_b025_origin1p5_pair1p5.json
)

# Resolve the entire matrix before preparing data or launching any workers.
# Command substitution preserves the validator's failure status.
metadata=$("$python_bin" - "$all_recipes" "${all_configs[@]}" <<'PY'
from itertools import product
from pathlib import Path
import sys
from src.parallel_refine.config import load_study_config

all_recipes = sys.argv[1] == "1"
studies = [load_study_config(path) for path in sys.argv[2:]]
assert len(studies) == 16
reference = studies[0]
assert reference.data['sizes'] == dict(a_train=1575000, a_val=300000,
                                     b_train=525000, b_val=300000, y_test=600000)
assert reference.data['shared_validation'] is True
seen = set()
for study in studies:
    assert study.study_name == study.path.stem
    assert study.data == reference.data, 'all weights must use identical data'
    assert study.refiners == reference.refiners
    assert study.values['feature_cache'] == reference.values['feature_cache']
    assert study.seeds == reference.seeds
    assert [run.seed for run in study.seeds] == [1, 2, 3, 4, 5]
    assert list(study.downstream_seeds) == [1, 2, 3, 4, 5]
    weights = study.parallel['loss_weights']
    assert weights['jet'] == 1
    seen.add((weights['origin'], weights['pair']))
    assert {k: v for k, v in study.parallel.items() if k != 'loss_weights'} == {
        k: v for k, v in reference.parallel.items() if k != 'loss_weights'}
assert seen == set(product((0.2, 0.5, 1.0, 1.5), repeat=2))
for helper in ('_recipe_queue.py', '_seed_worker.py'):
    assert (Path('scripts/production') / helper).is_file()
print(reference.data['split_dir'])
print(len(reference.seeds))
assert 'DNN-ori-pair' in reference.refiners['recipes']
recipes = len(reference.refiners['recipes']) if all_recipes else 1
print(len(reference.seeds) * len(reference.downstream_seeds) * recipes)
PY
)
if ((!all_recipes)); then
    extra_queue_args=(--select-recipe DNN-ori-pair)
fi
source scripts/production/_shared_split.sh
run_shared_split_grid "Auxiliary loss grid" experiment3 a_train a_val b_train b_val y_test
