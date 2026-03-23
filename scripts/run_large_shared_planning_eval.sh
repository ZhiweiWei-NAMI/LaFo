#!/bin/bash
# Deprecated wrapper: use scripts/run_experiment.py directly.
set -e

cd "$(dirname "$0")/.."
PYTHON=${PYTHON:-python3}
DEVICE=${1:-cuda:0}
RUN_ID=${2:-canonical}

echo "[deprecated] run_large_shared_planning_eval.sh -> run_experiment.py (eval/planning_shared)"
$PYTHON scripts/run_experiment.py \
  --stage eval \
  --exp-id planning_shared \
  --device "$DEVICE" \
  --run-id "$RUN_ID"
