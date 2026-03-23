# 03. Pretraining

## Purpose

Train LaFo NSP model on IPC trace corpus.

## Cache Build

```bash
python pretrain/cache/build_all_caches.py \
  --data data/trace_pretrain \
  --cache-dir pretrain/cache \
  --model-name BAAI/bge-m3 \
  --lora-path models/output_lora
```

## Single Train Entry

```bash
python -m pretrain.train_curriculum \
  --data data/trace_pretrain \
  --total-steps 30000 \
  --save-dir results/scaling/ckpts/scale_base \
  --logdir results/scaling/runs/scale_base \
  --schema-cache pretrain/cache/schema_embeddings_BAAI_bge-m3+output_lora.pt \
  --goal-cache pretrain/cache/goal_embeddings_BAAI_bge-m3+output_lora.pt \
  --lora-path models/output_lora \
  --device cuda:0
```

## Scaling / Ablation Orchestration

```bash
python scripts/run_scaling_experiments.py --scales base --data data/trace_pretrain --output results/scaling --resume
python scripts/run_ablations_and_baselines.py --exp all --data data/trace_pretrain --output results/ablations --resume
```

## Baseline Training

```bash
python scripts/train_gpt2_planner.py --data data/trace_pretrain --output results/gpt2_planner --device cuda:0
python scripts/train_strips_hgn.py --data data/trace_pretrain --output results/strips_hgn --device cuda:0
python -m pretrain.baselines.fair_baselines --data data/trace_pretrain --train-gnn --gnn-output results/gnn_baseline --device cuda:0
```

## Output Naming Policy

- LaFo: `final-step-xxxxxxx.pt`
- Baselines: `final.pt`

## Legacy -> Final Alias (if needed)

```bash
# LaFo scale_base alias required by paper commands
cp -n results/scaling/ckpts/scale_base/step-0028000.pt \
  results/scaling/ckpts/scale_base/final-step-0030000.pt

# Baseline aliases
cp -n results/gpt2_planner/gpt2_planner.pt results/gpt2_planner/final.pt
cp -n results/strips_hgn/strips_hgn_nsp.pt results/strips_hgn/final.pt
cp -n results/gnn_baseline/gnn_baseline.pt results/gnn_baseline/final.pt
cp -n results/unigraph_style_nsp/unigraph_style_nsp.pt results/unigraph_style_nsp/final.pt
```

## Code Mapping

- IPC data collection code: `data_gen/generate_trace_dataset.py`, `data_gen/problem_gen/trace_generator.py`
- Pretrain data processing code: `pretrain/datasets/`, `pretrain/cache/build_all_caches.py`
- Pretrain training code: `pretrain/train_curriculum.py`, `scripts/run_scaling_experiments.py`
