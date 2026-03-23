# 04. NSP Evaluation

## Unified Eval (Single Checkpoint)

```bash
python scripts/unified_eval.py \
  --checkpoint results/scaling/ckpts/scale_base/final-step-0030000.pt \
  --schema-cache pretrain/cache/schema_embeddings_BAAI_bge-m3+output_lora.pt \
  --goal-cache pretrain/cache/goal_embeddings_BAAI_bge-m3+output_lora.pt \
  --no-text-encoder \
  --data data/trace_pretrain \
  --split val \
  --batch-size 8 \
  --samples 2000 \
  --device cuda:0 \
  --output results/eval/scale_base.json \
  --no-markdown
```

## Eval Suite (Scaling + Ablations)

```bash
python scripts/run_eval_suite.py \
  --data data/trace_pretrain \
  --batch-size 8 \
  --samples 2000 \
  --seed 123 \
  --devices cuda:0,cuda:1 \
  --parallel
```

## Baseline NSP Eval

```bash
python scripts/unified_eval.py \
  --eval-baselines \
  --data data/trace_pretrain \
  --gnn-checkpoint results/gnn_baseline/final.pt \
  --strips-checkpoint results/strips_hgn/final.pt \
  --gpt2-checkpoint results/gpt2_planner/final.pt \
  --unigraph-style-checkpoint results/unigraph_style_nsp/final.pt \
  --device cuda:0 \
  --output results/eval/baselines.json \
  --no-markdown
```

## Threshold / PR Scan

```bash
python scripts/eval_threshold_scan_pr.py \
  --data data/trace_pretrain \
  --device cuda:0 \
  --models scale_base \
  --baselines gnn,strips_hgn,gpt2,unigraph_style,frequency \
  --output-json results/eval/threshold_scan_pr.json \
  --output-figure manuscript/pdf/figures/pr_curve_base_vs_large.pdf
```

## Outputs

- `results/eval/*.json`
- `manuscript/pdf/figures/pr_curve_base_vs_large.pdf`
