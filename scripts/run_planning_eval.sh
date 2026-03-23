#!/bin/bash
# Deprecated wrapper: use scripts/run_experiment.py directly.
set -e

cd "$(dirname "$0")/.."
PYTHON=${PYTHON:-python3}
DEVICE=${1:-cuda:0}
RUN_ID=${2:-canonical}

echo "[deprecated] run_planning_eval.sh -> run_experiment.py (eval/planning_canonical)"
$PYTHON scripts/run_experiment.py \
  --stage eval \
  --exp-id planning_canonical \
  --device "$DEVICE" \
  --run-id "$RUN_ID"
