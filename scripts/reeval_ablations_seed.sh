#!/bin/bash
# Re-run ablation + scale_base evals with a new seed to check reproducibility
# Usage: bash scripts/reeval_ablations_seed.sh <seed> <device>
set -e

SEED=${1:-42}
DEVICE=${2:-cuda:0}
PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DATA="$PROJECT_ROOT/data/trace_pretrain"
SAMPLES=2000
BATCH=8
OUTDIR="$PROJECT_ROOT/results/eval"

SCHEMA_LORA="$PROJECT_ROOT/pretrain/cache/schema_embeddings_BAAI_bge-m3+output_lora.pt"
SCHEMA_BASE="$PROJECT_ROOT/pretrain/cache/schema_embeddings_BAAI_bge-m3_base.pt"
RAW_LORA="$PROJECT_ROOT/pretrain/cache/raw_embeddings_BAAI_bge-m3+output_lora.pt"
GOAL_LORA="$PROJECT_ROOT/pretrain/cache/goal_embeddings_BAAI_bge-m3+output_lora.pt"
GOAL_BASE="$PROJECT_ROOT/pretrain/cache/goal_embeddings_BAAI_bge-m3_base.pt"

common_args="--data $DATA --batch-size $BATCH --samples $SAMPLES --seed $SEED --split val --min-window-size 2 --max-window-size 12 --device $DEVICE --no-text-encoder"

echo "=== Re-evaluating with seed=$SEED on $DEVICE ==="

# scale_base
echo "[1/4] scale_base"
python3 "$PROJECT_ROOT/scripts/unified_eval.py" \
  --checkpoint "$PROJECT_ROOT/results/scaling/ckpts/scale_base/final-step-0030000.pt" \
  --output "$OUTDIR/scale_base_seed${SEED}.json" \
  --schema-cache "$SCHEMA_LORA" --goal-cache "$GOAL_LORA" \
  $common_args

# ablation_no_richtext
echo "[2/4] ablation_no_richtext"
python3 "$PROJECT_ROOT/scripts/unified_eval.py" \
  --checkpoint "$PROJECT_ROOT/results/ablations/ckpts/ablation_no_richtext/final-step-0030000.pt" \
  --output "$OUTDIR/ablation_no_richtext_seed${SEED}.json" \
  --schema-cache "$RAW_LORA" --goal-cache "$GOAL_LORA" \
  $common_args

# ablation_no_temporal
echo "[3/4] ablation_no_temporal"
python3 "$PROJECT_ROOT/scripts/unified_eval.py" \
  --checkpoint "$PROJECT_ROOT/results/ablations/ckpts/ablation_no_temporal/final-step-0030000.pt" \
  --output "$OUTDIR/ablation_no_temporal_seed${SEED}.json" \
  --schema-cache "$SCHEMA_LORA" --goal-cache "$GOAL_LORA" \
  $common_args

# ablation_base_bge
echo "[4/4] ablation_base_bge"
python3 "$PROJECT_ROOT/scripts/unified_eval.py" \
  --checkpoint "$PROJECT_ROOT/results/ablations/ckpts/ablation_base_bge/final-step-0030000.pt" \
  --output "$OUTDIR/ablation_base_bge_seed${SEED}.json" \
  --schema-cache "$SCHEMA_BASE" --goal-cache "$GOAL_BASE" \
  $common_args

echo "=== Done. Results in $OUTDIR/*_seed${SEED}.json ==="
