#!/usr/bin/env bash
# Run data preparation, Transformer and refiner training, and held-out evaluation.
set -euo pipefail

usage() {
    echo "Usage: $0 [--dry-run]"
    echo "Set PARALLEL_REFINE_CONFIG to select an experiment and GPU_SLOTS to assign GPUs."
}

if (($# > 1)); then
    usage >&2
    exit 2
fi
case "${1:-}" in
    -h|--help) usage; exit 0 ;;
    ""|--dry-run) ;;
    *) usage >&2; exit 2 ;;
esac

cd "$(dirname "$0")/.."
python_bin=${PYTHON:-python}
config=${PARALLEL_REFINE_CONFIG:-configs/parallel_refine/experiments/3m_75_25_disjoint_allocation.json}
read -r -a gpu_slots <<< "${GPU_SLOTS:-0}"
if (("${#gpu_slots[@]}" == 0)); then
    echo "GPU_SLOTS must contain at least one numeric GPU ID." >&2
    exit 2
fi
for gpu in "${gpu_slots[@]}"; do
    if [[ ! $gpu =~ ^[0-9]+$ ]]; then
        echo "Invalid GPU ID in GPU_SLOTS: $gpu" >&2
        exit 2
    fi
done

metadata=$(
    "$python_bin" - "$config" <<'PY'
import sys
from src.parallel_refine.config import load_study_config, recipe_model_kind

sys.stdout.reconfigure(newline="\n")
study = load_study_config(sys.argv[1])
sizes = study.data["sizes"]
if sizes["b_train"] <= 0:
    raise SystemExit("This runner needs a downstream training split (b_train > 0).")
print(study.study_name)
print(" ".join(str(run.seed) for run in study.seeds))
print(" ".join(str(seed) for seed in study.downstream_seeds))
print(" ".join(f"{name}:{recipe_model_kind(name)}" for name in study.refiners["recipes"]))
print("Reuse A-train" if "reuse_seed" in study.data else "Disjoint A/B")
print(f"A-train={sizes['a_train']:,} B-train={sizes['b_train']:,} Y-test={sizes['y_test']:,}")
print(study.data["train_file"])
print(study.output_directory)
PY
)
mapfile -t fields <<< "$metadata"
experiment="${fields[0]}"
read -r -a seeds <<< "${fields[1]}"
read -r -a downstream_seeds <<< "${fields[2]}"
read -r -a recipes <<< "${fields[3]}"
log_dir="logs/parallel_refine/$experiment"

echo "CONFIG: $config"
echo "EXPERIMENT: $experiment"
echo "SPLIT: ${fields[4]} | ${fields[5]}"
echo "SEEDS: ${seeds[*]}"
echo "DOWNSTREAM_SEEDS: ${downstream_seeds[*]}"
echo "RECIPES: ${recipes[*]}"
echo "JETSET: ${fields[6]}"
echo "OUTPUT: ${fields[7]}"
echo "GPU_SLOTS: ${gpu_slots[*]}"
echo "LOG_DIR: $log_dir"
if [[ ${1:-} == --dry-run ]]; then
    exit 0
fi
mkdir -p "$log_dir"

pids=()
logs=()
failed=0

wait_batch() {
    local index
    for index in "${!pids[@]}"; do
        if ! wait "${pids[$index]}"; then
            echo "FAILED: ${logs[$index]}" >&2
            failed=$((failed + 1))
        fi
    done
    pids=()
    logs=()
}

launch_job() {
    local log_file="$log_dir/$1.log"
    local gpu="${gpu_slots[${#pids[@]}]}"
    shift
    echo "  GPU $gpu | $log_file"
    CUDA_VISIBLE_DEVICES="$gpu" "$python_bin" "$@" --config "$config" >"$log_file" 2>&1 &
    pids+=("$!")
    logs+=("$log_file")
    if (("${#pids[@]}" == "${#gpu_slots[@]}")); then
        wait_batch
    fi
}

finish_stage() {
    wait_batch
    if ((failed)); then
        echo "$failed job(s) failed in this stage. See the logs above." >&2
        exit 1
    fi
}

run_per_seed() {
    local stage="$1" seed
    shift
    for seed in "${seeds[@]}"; do
        launch_job "${stage}_seed${seed}" "$@" --seed "$seed"
    done
    finish_stage
}

echo "STAGE 1: prepare splits and processed inputs"
"$python_bin" scripts/prepare_data.py --config "$config" --build-processed-caches \
    2>&1 | tee "$log_dir/prepare_data.log"

echo "STAGE 2: train the Transformer"
run_per_seed transformer scripts/train_parallel.py --skip-complete

echo "STAGE 3: cache frozen Transformer features for B-train and B-val"
run_per_seed b_cache scripts/generate_cache.py --split b_train --split b_val

echo "STAGE 4: train the refiners"
for entry in "${recipes[@]}"; do
    recipe="${entry%:*}"
    trainer=scripts/train_dnn.py
    if [[ ${entry#*:} == graph_dnn ]]; then
        trainer=scripts/train_graph_refiner.py
    fi
    for downstream_seed in "${downstream_seeds[@]}"; do
        for seed in "${seeds[@]}"; do
            launch_job "${recipe}_seed${seed}_dnn${downstream_seed}" "$trainer" \
                --seed "$seed" --downstream-seed "$downstream_seed" --recipe "$recipe" --skip-complete
        done
    done
done
finish_stage

echo "STAGE 5: cache frozen Transformer features for Y-test"
run_per_seed y_cache scripts/generate_cache.py --split y_test

echo "STAGE 6: evaluate both stages and aggregate the seed results"
run_per_seed evaluate scripts/evaluate.py --model parallel_dnn
"$python_bin" scripts/evaluate.py --config "$config" --model parallel_dnn --aggregate-parallel-seeds \
    2>&1 | tee "$log_dir/aggregate.log"
