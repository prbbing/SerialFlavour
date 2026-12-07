# Bourne-again shell functions for production grids that share one data split.

print_grid_command() {
    printf '  '
    printf '%q ' "$@"
    printf '\n'
}

check_grid_space() {
    "$python_bin" - "$space_path" "$min_free_gb" <<'PY'
import shutil
import sys

free = shutil.disk_usage(sys.argv[1]).free / 1024 ** 3
minimum = int(sys.argv[2])
if free < minimum:
    raise SystemExit(f"ERROR: {free:.1f} GiB free on {sys.argv[1]}, requires {minimum}")
print(f"Disk space: {free:.1f} GiB free on {sys.argv[1]}")
PY
}

run_shared_split_grid() {
    local label=$1 campaign=$2
    shift 2
    local -a split_data=() configs=() prepare_args=() ready=() failures=() queue=()
    local split_dir split config index name log gpu_csv failed=0
    # Native Windows Python can emit CRLF during a Git Bash dry run.
    mapfile -t split_data <<< "${metadata//$'\r'/}"
    split_dir=${split_data[0]}

    for index in "${!all_configs[@]}"; do
        if ((index % node_count == node_rank)); then
            configs+=("${all_configs[$index]}")
        fi
    done
    prepare_args=(--build-processed-caches --workers "$workers")
    for split in "$@"; do
        prepare_args+=(--processed-split "$split")
    done
    queue=("$python_bin" scripts/production/_recipe_queue.py
        --gpus "${gpu_pool[@]}" --log-base "$node_log" --state-dir "$node_log/state"
        --retries "$retries" --patience "$patience" --max-refine "$refine_gpus" --python "$python_bin")

    if declare -p extra_queue_args >/dev/null 2>&1; then
        queue+=("${extra_queue_args[@]}")
    fi

    printf '%s: node %s/%s, %s of %s configurations, GPUs: %s\n' \
        "$label" "$node_rank" "$node_count" "${#configs[@]}" "${#all_configs[@]}" "${gpu_pool[*]}"
    printf 'This shard: %s upstream and %s downstream trainings; logs: %s\n' \
        "$(( ${#configs[@]} * split_data[1] ))" "$(( ${#configs[@]} * split_data[2] ))" "$node_log"
    printf 'Shared split: %s\n' "$split_dir"

    if ((dry_run)); then
        for config in "${configs[@]}"; do
            print_grid_command "$python_bin" scripts/prepare_data.py --config "$config" "${prepare_args[@]}"
            queue+=(--config "$config")
        done
        print_grid_command "${queue[@]}"
        echo 'DRY RUN COMPLETE: no preparation, training or evaluation executed'
        return 0
    fi

    command -v flock >/dev/null || { echo 'ERROR: Linux flock is required' >&2; return 1; }
    if ((!prepare_only)); then
        gpu_csv=$(IFS=,; printf '%s' "${gpu_pool[*]}")
        CUDA_VISIBLE_DEVICES="$gpu_csv" "$python_bin" - "${#gpu_pool[@]}" <<'PY'
import sys
import torch

expected = int(sys.argv[1])
if not torch.cuda.is_available() or torch.cuda.device_count() != expected:
    raise SystemExit("ERROR: CUDA is unavailable or GPU_POOL includes an unavailable device")
print(f"CUDA preflight: {expected} visible GPUs")
PY
    fi

    mkdir -p "$node_log/stage1" "$node_log/state" "$split_dir"
    exec 9>"$split_dir/.$campaign.node${node_rank}.run.lock"
    flock -n 9 || { echo 'ERROR: this node shard already has a running launcher' >&2; return 1; }
    exec 8>"$split_dir/.$campaign.prepare.lock"
    echo 'Waiting for shared data-preparation lock'
    flock 8
    check_grid_space
    for config in "${configs[@]}"; do
        name=${config##*/}
        name=${name%.json}
        log="$node_log/stage1/$name.log"
        printf 'Prepare %s; log=%s\n' "$name" "$log"
        if "$python_bin" scripts/prepare_data.py --config "$config" "${prepare_args[@]}" >"$log" 2>&1; then
            ready+=(--config "$config")
        else
            failures+=("$name")
            printf 'FAILED preparation: %s; inspect %s\n' "$name" "$log" >&2
        fi
    done
    flock -u 8
    exec 8>&-

    if ((!prepare_only && ${#ready[@]})); then
        check_grid_space
        export PYTHONUNBUFFERED=1
        if ! "${queue[@]}" "${ready[@]}"; then
            failed=1
        fi
    fi
    if ((${#failures[@]})); then
        printf 'Failed preparation: %s\n' "${failures[@]}" >&2
        return 1
    fi
    if ((failed)); then
        return 1
    fi
    printf '%s complete\n' "$label"
}
