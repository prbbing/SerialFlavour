#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
: "${POST_REFINE_JETSET:?Set POST_REFINE_JETSET to mc-flavtag-ttbar-large.h5}"
: "${POST_REFINE_RUN_ROOT:?Set POST_REFINE_RUN_ROOT to the persistent run directory}"
read -ra slots <<< "${GPU_SLOTS:-0 1 2 3}"
exec bash scripts/run_post_refine_experiment.sh --config configs/experiments/scaling_20m \
    --shared-queue --serial-prepare --workers 1 --downstream-workers 1 --graph-workers 1 \
    --gpus "${slots[@]}" "$@"
