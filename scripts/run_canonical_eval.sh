#!/bin/bash
# Deprecated wrapper: use scripts/run_experiment.py directly.
set -e

cd "$(dirname "$0")/.."
PYTHON=${PYTHON:-python3}
DEVICE=${1:-cuda:0}
RUN_ID=${2:-canonical}
EXP_ID=${3:-nsp_eval_suite}

echo "[deprecated] run_canonical_eval.sh -> run_experiment.py (eval/$EXP_ID)"
$PYTHON scripts/run_experiment.py \
  --stage eval \
  --exp-id "$EXP_ID" \
  --device "$DEVICE" \
  --run-id "$RUN_ID"
