#!/usr/bin/env bash
# Single plain end-to-end runner for every Parallel Refine experiment.
#
# Usage:
#   1. Activate the SerialFlavour/GN2 environment.
#   2. Set SERIALFLAVOUR_JETSET, SERIALFLAVOUR_RUN_ROOT and GPU_SLOTS.
#   3. Optionally set PARALLEL_REFINE_CONFIG to choose an experiment.
#   4. Run: bash scripts/run_parallel_refine_experiment.sh [--dry-run]

set -euo pipefail

case "${1:-}" in
    ""|--dry-run)
        if (($# > 1)); then
            printf '%s\n' "Usage: $0 [--dry-run]" >&2
            exit 2
        fi
        ;;
    -h|--help)
        printf '%s\n' "Usage: $0 [--dry-run]"
        exit 0
        ;;
    *)
        printf '%s\n' "Usage: $0 [--dry-run]" >&2
        exit 2
        ;;
esac
dry_run=${1:-}
python_bin=${PYTHON:-python}
CONFIG="${PARALLEL_REFINE_CONFIG:-configs/parallel_refine/experiments/training_data_allocation/experiment1_ex_v2_p122k_n3m_a075_b025.json}"

# Physical GPU allocation slots. Seeds are assigned to these entries in order;
# if a config contains more seeds than slots, the list is reused cyclically.
read -r -a gpu_slots <<< "${GPU_SLOTS:-0 1 1 2 2}"
if ((${#gpu_slots[@]} == 0)); then
    printf '%s\n' 'GPU_SLOTS must contain numeric GPU IDs.' >&2
    exit 2
fi
for gpu in "${gpu_slots[@]}"; do
    if [[ ! $gpu =~ ^[0-9]+$ ]]; then
        printf '%s\n' "Invalid GPU ID in GPU_SLOTS: $gpu" >&2
        exit 2
    fi
done
# A fixed Parallel seed may train at most this many downstream seeds at once.
# The refiner scheduler below interleaves those jobs across Parallel seeds.
MAX_REFINER_JOBS_PER_PARALLEL_SEED=5

cd "$(dirname "$0")/.."

if [[ ! -f "$CONFIG" ]]; then
    echo "ERROR: experiment config not found: $CONFIG" >&2
    exit 1
fi

config_metadata=$(
    "$python_bin" - "$CONFIG" <<'PY'
import sys

from src.parallel_refine.config import load_study_config, recipe_model_kind

study = load_study_config(sys.argv[1])
print(study.study_name)
print(study.data["sizes"]["b_train"])
print(" ".join(str(run.seed) for run in study.seeds))
print(" ".join(
    f"{recipe}:{recipe_model_kind(recipe)}"
    for recipe in study.refiners["recipes"]
))
print(" ".join(str(seed) for seed in study.downstream_seeds))
print(study.data["train_file"])
print(study.output_directory)
PY
)
mapfile -t CONFIG_METADATA <<< "$config_metadata"

EXPERIMENT_NAME="${CONFIG_METADATA[0]}"
B_TRAIN="${CONFIG_METADATA[1]}"
read -r -a SEEDS <<< "${CONFIG_METADATA[2]}"
read -r -a RECIPE_SPECS <<< "${CONFIG_METADATA[3]}"
read -r -a DOWNSTREAM_SEEDS <<< "${CONFIG_METADATA[4]}"

LOG_DIR="logs/parallel_refine/${EXPERIMENT_NAME}"

PIDS=()
JOB_NAMES=()

gpu_for_index() {
    local index="$1"
    echo "${gpu_slots[$((index % ${#gpu_slots[@]}))]}"
}

validate_refiner_parallel_seed_capacity() {
    if ((${#DOWNSTREAM_SEEDS[@]} > MAX_REFINER_JOBS_PER_PARALLEL_SEED)); then
        echo "ERROR: each Parallel seed may train at most ${MAX_REFINER_JOBS_PER_PARALLEL_SEED} refiner seeds concurrently; configured ${#DOWNSTREAM_SEEDS[@]}" >&2
        return 1
    fi
}

launch_job() {
    local gpu="$1"
    local job_name="$2"
    local log_file="$3"
    shift 3
    echo "  launch ${job_name} on GPU ${gpu}; log=${log_file}"
    CUDA_VISIBLE_DEVICES="$gpu" "$@" >"$log_file" 2>&1 &
    PIDS+=("$!")
    JOB_NAMES+=("$job_name")
}

wait_for_jobs() {
    local failed=0
    local index
    for index in "${!PIDS[@]}"; do
        if wait "${PIDS[$index]}"; then
            echo "  complete ${JOB_NAMES[$index]}"
        else
            echo "  FAILED ${JOB_NAMES[$index]}" >&2
            failed=1
        fi
    done
    PIDS=()
    JOB_NAMES=()
    if ((failed)); then
        return 1
    fi
}

echo "CONFIG: $CONFIG"
echo "EXPERIMENT: $EXPERIMENT_NAME"
echo "SEEDS: ${SEEDS[*]}"
echo "DOWNSTREAM_SEEDS: ${DOWNSTREAM_SEEDS[*]}"
echo "REFINER REPLICAS PER RECIPE: $((${#SEEDS[@]} * ${#DOWNSTREAM_SEEDS[@]}))"
echo "MAX_CONCURRENT_REFINER_JOBS_PER_PARALLEL_SEED: $MAX_REFINER_JOBS_PER_PARALLEL_SEED"
echo "B_TRAIN: $B_TRAIN"
echo "RECIPES: ${RECIPE_SPECS[*]}"
echo "LOG_DIR: $LOG_DIR"
echo "JETSET: ${CONFIG_METADATA[5]}"
echo "OUTPUT: ${CONFIG_METADATA[6]}"
echo "GPU_SLOTS: ${gpu_slots[*]}"
if [[ $dry_run == --dry-run ]]; then
    validate_refiner_parallel_seed_capacity
    exit 0
fi
mkdir -p "$LOG_DIR"

echo "STAGE 1: prepare event-disjoint splits and processed caches"
PREPARE_ARGS=(
    "$python_bin" scripts/prepare_data.py
    --config "$CONFIG"
    --build-processed-caches
    --processed-split a_train
    --processed-split a_val
    --processed-split y_test
)
if ((B_TRAIN > 0)); then
    PREPARE_ARGS+=(--processed-split b_train --processed-split b_val)
fi
"${PREPARE_ARGS[@]}" 2>&1 | tee "$LOG_DIR/prepare_data.log"

echo "STAGE 2: train Parallel models"
for index in "${!SEEDS[@]}"; do
    seed="${SEEDS[$index]}"
    gpu="$(gpu_for_index "$index")"
    launch_job "$gpu" "parallel_seed${seed}" \
        "$LOG_DIR/parallel_seed${seed}_gpu${gpu}.log" \
        "$python_bin" scripts/train_parallel.py --config "$CONFIG" \
        --seed "$seed" --skip-complete
done
wait_for_jobs

if ((B_TRAIN > 0)); then
    echo "STAGE 3: generate B-train/B-val frozen feature caches"
    for index in "${!SEEDS[@]}"; do
        seed="${SEEDS[$index]}"
        gpu="$(gpu_for_index "$index")"
        launch_job "$gpu" "b_cache_seed${seed}" \
            "$LOG_DIR/b_cache_seed${seed}_gpu${gpu}.log" \
            "$python_bin" scripts/generate_cache.py --config "$CONFIG" \
            --seed "$seed" --split b_train --split b_val
    done
    wait_for_jobs

    echo "STAGE 4: train configured downstream recipes"
    validate_refiner_parallel_seed_capacity
    for recipe_spec in "${RECIPE_SPECS[@]}"; do
        recipe="${recipe_spec%%:*}"
        recipe_kind="${recipe_spec#*:}"
        echo "  recipe: ${recipe} (${recipe_kind}); dispatching seed-interleaved jobs"
        for downstream_seed in "${DOWNSTREAM_SEEDS[@]}"; do
            for index in "${!SEEDS[@]}"; do
                seed="${SEEDS[$index]}"
                gpu="$(gpu_for_index "$index")"
                case "$recipe_kind" in
                    graph_dnn)
                        launch_job "$gpu" "graph_parallel${seed}_dnn${downstream_seed}_${recipe}" \
                            "$LOG_DIR/graph_parallel${seed}_dnn${downstream_seed}_${recipe}_gpu${gpu}.log" \
                            "$python_bin" scripts/train_graph_refiner.py --config "$CONFIG" \
                            --seed "$seed" --downstream-seed "$downstream_seed" \
                            --recipe "$recipe" --skip-complete
                        ;;
                    dnn)
                        launch_job "$gpu" "dnn_parallel${seed}_dnn${downstream_seed}_${recipe}" \
                            "$LOG_DIR/dnn_parallel${seed}_dnn${downstream_seed}_${recipe}_gpu${gpu}.log" \
                            "$python_bin" scripts/train_dnn.py --config "$CONFIG" \
                            --seed "$seed" --downstream-seed "$downstream_seed" \
                            --recipe "$recipe" --skip-complete
                        ;;
                    *)
                        echo "ERROR: unknown model kind ${recipe_kind} for recipe ${recipe}" >&2
                        exit 1
                        ;;
                esac
            done
        done
        wait_for_jobs
    done
else
    echo "STAGES 3-4: skipped because b_train=0 (Transformer-only route)"
fi

echo "STAGE 5: generate locked Y-test frozen feature caches"
for index in "${!SEEDS[@]}"; do
    seed="${SEEDS[$index]}"
    gpu="$(gpu_for_index "$index")"
    launch_job "$gpu" "y_cache_seed${seed}" \
        "$LOG_DIR/y_cache_seed${seed}_gpu${gpu}.log" \
        "$python_bin" scripts/generate_cache.py --config "$CONFIG" \
        --seed "$seed" --split y_test
done
wait_for_jobs

if ((B_TRAIN > 0)); then
    EVALUATION_MODEL="parallel_dnn"
else
    EVALUATION_MODEL="parallel"
fi

echo "STAGE 6: locked Y-test evaluation (${EVALUATION_MODEL})"
for index in "${!SEEDS[@]}"; do
    seed="${SEEDS[$index]}"
    gpu="$(gpu_for_index "$index")"
    launch_job "$gpu" "y_evaluate_seed${seed}" \
        "$LOG_DIR/y_evaluate_seed${seed}_gpu${gpu}.log" \
        "$python_bin" scripts/evaluate.py --config "$CONFIG" \
        --seed "$seed" --model "$EVALUATION_MODEL"
done
wait_for_jobs

if ((B_TRAIN > 0)); then
    echo "STAGE 7: aggregate rejection curves across completed Parallel seeds"
    "$python_bin" scripts/evaluate.py --config "$CONFIG" --model parallel_dnn \
        --aggregate-parallel-seeds
fi

echo "ALL STAGES COMPLETE. Logs: $LOG_DIR"
