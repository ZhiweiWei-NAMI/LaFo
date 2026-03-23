# 05. Planning Evaluation

## Canonical Non-shared UAV Sweep

```bash
python scripts/eval_planning.py \
  --checkpoint results/scaling/ckpts/scale_base/final-step-0030000.pt \
  --schema-cache pretrain/cache/schema_embeddings_BAAI_bge-m3+output_lora_planning_shared.pt \
  --gpt2-nsp-checkpoint results/gpt2_planner/final.pt \
  --gnn-baseline-checkpoint results/gnn_baseline/final.pt \
  --strips-hgn-checkpoint results/strips_hgn/final.pt \
  --unigraph-style-nsp-checkpoint results/unigraph_style_nsp/final.pt \
  --heuristics blind,goalcount,frequency,gnn_pg,strips_hgn_pg,gpt2_nsp_pg,unigraph_style_nsp_pg,plangfm \
  --domains uav_easy,uav_medium,uav_hard,uav_extreme,uav_large \
  --n-problems 20 \
  --timeout 60 \
  --seed 123 \
  --device cuda:0 \
  --output results/planning/eval_results_canonical.json
```

## Shared-resource Sweep

```bash
python scripts/eval_planning.py \
  --checkpoint results/scaling/ckpts/scale_base/final-step-0030000.pt \
  --schema-cache pretrain/cache/schema_embeddings_BAAI_bge-m3+output_lora_planning_shared.pt \
  --gpt2-nsp-checkpoint results/gpt2_planner/final.pt \
  --strips-hgn-checkpoint results/strips_hgn/final.pt \
  --unigraph-style-nsp-checkpoint results/unigraph_style_nsp/final.pt \
  --heuristics goalcount,gpt2_nsp_pg,strips_hgn_pg,unigraph_style_nsp_pg,plangfm \
  --domains uav_easy_shared,uav_medium_shared,uav_hard_shared,uav_extreme_shared,uav_large_shared \
  --n-problems 20 \
  --timeout 60 \
  --seed 123 \
  --device cuda:0 \
  --output results/planning/shared_eval.json
```

## Online-shift Replanning

```bash
python scripts/eval_online_shift_planning.py \
  --domain uav_hard \
  --checkpoint results/scaling/ckpts/scale_base/final-step-0030000.pt \
  --gpt2-nsp-checkpoint results/gpt2_planner/final.pt \
  --strips-hgn-checkpoint results/strips_hgn/final.pt \
  --unigraph-style-nsp-checkpoint results/unigraph_style_nsp/final.pt \
  --heuristics goalcount,gpt2_nsp_pg,strips_hgn_pg,unigraph_style_nsp_pg,plangfm \
  --device cuda:0 \
  --output results/planning/online_shift_uav_hard.json

python scripts/eval_online_shift_planning.py \
  --domain uav_extreme \
  --checkpoint results/scaling/ckpts/scale_base/final-step-0030000.pt \
  --gpt2-nsp-checkpoint results/gpt2_planner/final.pt \
  --strips-hgn-checkpoint results/strips_hgn/final.pt \
  --unigraph-style-nsp-checkpoint results/unigraph_style_nsp/final.pt \
  --heuristics goalcount,gpt2_nsp_pg,strips_hgn_pg,unigraph_style_nsp_pg,plangfm \
  --device cuda:0 \
  --output results/planning/online_shift_uav_extreme.json
```

## Schema-version Transfer

```bash
python scripts/eval_schema_versioning.py \
  --domains uav_hard,uav_extreme \
  --checkpoint results/scaling/ckpts/scale_base/final-step-0030000.pt \
  --gpt2-nsp-checkpoint results/gpt2_planner/final.pt \
  --strips-hgn-checkpoint results/strips_hgn/final.pt \
  --unigraph-style-nsp-checkpoint results/unigraph_style_nsp/final.pt \
  --heuristics goalcount,gpt2_nsp_pg,strips_hgn_pg,unigraph_style_nsp_pg,plangfm \
  --device cuda:0 \
  --output results/planning/schema_versioning_eval.json
```

## Output Locations

- Canonical: `results/planning/eval_results_canonical.json`
- Shared: `results/planning/shared_eval.json`
- Online shift: `results/planning/online_shift_*.json`
- Schema versioning: `results/planning/schema_versioning_eval.json`
