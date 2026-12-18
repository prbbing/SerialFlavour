#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

# The standard runner owns checkpoint recovery, cache cleanup and aggregation.
export GPU_SLOTS="${GPU_SLOTS:-0 1 2 3}"
exec bash scripts/run_post_refine_experiment.sh --shared-queue --downstream-workers 5 --config configs/experiments/scaling_10m "$@"
