#!/usr/bin/env python3
"""Experiment registry for single-run CLI execution."""

from __future__ import annotations

from typing import Dict, List


Experiment = Dict[str, object]


REGISTRY: Dict[str, Dict[str, Experiment]] = {
    "train": {
        "lora_bge": {
            "description": "Build ontology train pairs and fine-tune BGE with LoRA.",
            "commands": [
                "{python} -m semantic_encoder_finetune.build_train_data",
                "{python} -m semantic_encoder_finetune.train --data-path data/train_data.jsonl --output-dir models/output_lora --device {device}",
            ],
            "outputs": [
                "data/train_data.jsonl",
                "models/output_lora/adapter_model.safetensors",
                "models/output_lora/hyper_head.pt",
            ],
        },
        "ipc_trace_pretrain": {
            "description": "Generate IPC trace corpus for pretraining.",
            "commands": [
                "{python} -m data_gen.generate_trace_dataset --all --count 5000 --out data/trace_pretrain --min-steps 5 --max-steps 50 --workers 8 --seed 2024",
            ],
            "outputs": [
                "data/trace_pretrain/all_samples.jsonl",
                "data/trace_pretrain/metadata.json",
            ],
        },
        "scale_base": {
            "description": "Train LaFo scale-base checkpoint.",
            "commands": [
                "{python} scripts/run_scaling_experiments.py --scales base --data data/trace_pretrain --output results/scaling {resume_flag}",
            ],
            "outputs": [
                "results/scaling/ckpts/scale_base/final-step-0030000.pt",
            ],
        },
        "baseline_gnn": {
            "description": "Train GNN NSP baseline.",
            "commands": [
                "{python} -m pretrain.baselines.fair_baselines --data data/trace_pretrain --output results/fair_baselines --train-gnn --gnn-output results/gnn_baseline --device {device}",
            ],
            "outputs": [
                "results/gnn_baseline/final.pt",
            ],
        },
        "baseline_strips_hgn": {
            "description": "Train STRIPS-HGN NSP baseline.",
            "commands": [
                "{python} scripts/train_strips_hgn.py --data data/trace_pretrain --output results/strips_hgn --device {device}",
            ],
            "outputs": [
                "results/strips_hgn/final.pt",
            ],
        },
        "baseline_gpt2": {
            "description": "Train GPT2 NSP baseline.",
            "commands": [
                "{python} scripts/train_gpt2_planner.py --data data/trace_pretrain --output results/gpt2_planner --device {device}",
            ],
            "outputs": [
                "results/gpt2_planner/final.pt",
            ],
        },
        "unigraph_style_pretrain": {
            "description": "Train UniGraph-style Stage-A self-supervised adapter.",
            "commands": [
                "{python} scripts/build_unigraph_style_text_cache.py --data data/trace_pretrain",
                "{python} scripts/train_unigraph_style_pretrain.py --data data/trace_pretrain --output results/unigraph_style_pretrain --device {device}",
            ],
            "outputs": [
                "results/unigraph_style_pretrain/final.pt",
            ],
        },
        "unigraph_style_nsp": {
            "description": "Train UniGraph-style Stage-B NSP baseline.",
            "commands": [
                "{python} scripts/train_unigraph_style_planner.py --data data/trace_pretrain --output results/unigraph_style_nsp --pretrain-checkpoint results/unigraph_style_pretrain/final.pt --device {device}",
            ],
            "outputs": [
                "results/unigraph_style_nsp/final.pt",
            ],
        },
    },
    "eval": {
        "nsp_eval_suite": {
            "description": "Run scaling + ablation unified NSP eval suite.",
            "commands": [
                "{python} scripts/run_eval_suite.py --data data/trace_pretrain --batch-size 8 --samples 2000 --seed 123 --devices {device} --log-dir logs/canonical",
            ],
            "outputs": [
                "results/eval/scale_base.json",
                "results/eval/scale_large.json",
                "results/eval/ablation_no_richtext.json",
            ],
        },
        "nsp_baselines": {
            "description": "Run baseline NSP eval in unified evaluator.",
            "commands": [
                "{python} scripts/unified_eval.py --eval-baselines --data data/trace_pretrain --device {device} --batch-size 8 --samples 2000 --seed 123 --split val --min-window-size 2 --max-window-size 12 --max-edges-per-state 2000 --output results/eval/baselines{run_suffix}.json --no-markdown",
            ],
            "outputs": [
                "results/eval/baselines{run_suffix}.json",
            ],
        },
        "threshold_pr": {
            "description": "Threshold scan + PR operating points (with baselines).",
            "commands": [
                "{python} scripts/eval_threshold_scan_pr.py --data data/trace_pretrain --device {device} --samples 1000 --batch-size 8 --seed 123 --split val --val-ratio 0.2 --min-window-size 2 --max-window-size 12 --max-edges-per-state 2000 --models scale_base --baselines gnn,strips_hgn,gpt2,unigraph_style,frequency --output-json results/eval/threshold_scan_pr{run_suffix}.json --output-figure manuscript/pdf/figures/pr_curve_base_vs_large{run_suffix}.pdf",
            ],
            "outputs": [
                "results/eval/threshold_scan_pr{run_suffix}.json",
                "manuscript/pdf/figures/pr_curve_base_vs_large{run_suffix}.pdf",
            ],
        },
        "planning_canonical": {
            "description": "Canonical non-shared planning evaluation.",
            "commands": [
                "{python} scripts/eval_planning.py --checkpoint results/scaling/ckpts/scale_base/final-step-0030000.pt --schema-cache pretrain/cache/schema_embeddings_BAAI_bge-m3+output_lora_planning_shared.pt --gpt2-nsp-checkpoint results/gpt2_planner/final.pt --gnn-baseline-checkpoint results/gnn_baseline/final.pt --strips-hgn-checkpoint results/strips_hgn/final.pt --unigraph-style-nsp-checkpoint results/unigraph_style_nsp/final.pt --heuristics blind,goalcount,frequency,gnn_pg,strips_hgn_pg,gpt2_nsp_pg,unigraph_style_nsp_pg,plangfm --neural-scoring-mode mixed --domains uav_easy,uav_medium,uav_hard,uav_extreme,uav_large --n-problems 20 --timeout 60 --seed 123 --device {device} --output results/planning/eval_results_canonical{run_suffix}.json",
            ],
            "outputs": [
                "results/planning/eval_results_canonical{run_suffix}.json",
            ],
        },
        "planning_shared": {
            "description": "Shared-resource planning evaluation.",
            "commands": [
                "{python} scripts/eval_planning.py --checkpoint results/scaling/ckpts/scale_base/final-step-0030000.pt --schema-cache pretrain/cache/schema_embeddings_BAAI_bge-m3+output_lora_planning_shared.pt --gpt2-nsp-checkpoint results/gpt2_planner/final.pt --strips-hgn-checkpoint results/strips_hgn/final.pt --unigraph-style-nsp-checkpoint results/unigraph_style_nsp/final.pt --domains uav_easy_shared,uav_medium_shared,uav_hard_shared,uav_extreme_shared,uav_large_shared --heuristics goalcount,gpt2_nsp_pg,strips_hgn_pg,unigraph_style_nsp_pg,plangfm --plangfm-scoring-mode mixed --n-problems 20 --timeout 60 --seed 123 --device {device} --output results/planning/shared_eval{run_suffix}.json",
            ],
            "outputs": [
                "results/planning/shared_eval{run_suffix}.json",
            ],
        },
        "online_shift_hard": {
            "description": "Online-shift replanning on UAV Hard.",
            "commands": [
                "{python} scripts/eval_online_shift_planning.py --domain uav_hard --n-problems 20 --timeout 60 --shift-ratio 0.2 --shift-seed 123 --checkpoint results/scaling/ckpts/scale_base/final-step-0030000.pt --gpt2-nsp-checkpoint results/gpt2_planner/final.pt --strips-hgn-checkpoint results/strips_hgn/final.pt --unigraph-style-nsp-checkpoint results/unigraph_style_nsp/final.pt --heuristics goalcount,gpt2_nsp_pg,strips_hgn_pg,unigraph_style_nsp_pg,plangfm --device {device} --output results/planning/online_shift_uav_hard{run_suffix}.json",
            ],
            "outputs": [
                "results/planning/online_shift_uav_hard{run_suffix}.json",
            ],
        },
        "online_shift_extreme": {
            "description": "Online-shift replanning on UAV Extreme.",
            "commands": [
                "{python} scripts/eval_online_shift_planning.py --domain uav_extreme --n-problems 20 --timeout 60 --shift-ratio 0.2 --shift-seed 123 --checkpoint results/scaling/ckpts/scale_base/final-step-0030000.pt --gpt2-nsp-checkpoint results/gpt2_planner/final.pt --strips-hgn-checkpoint results/strips_hgn/final.pt --unigraph-style-nsp-checkpoint results/unigraph_style_nsp/final.pt --heuristics goalcount,gpt2_nsp_pg,strips_hgn_pg,unigraph_style_nsp_pg,plangfm --device {device} --output results/planning/online_shift_uav_extreme{run_suffix}.json",
            ],
            "outputs": [
                "results/planning/online_shift_uav_extreme{run_suffix}.json",
            ],
        },
        "schema_versioning": {
            "description": "Schema-version transfer evaluation.",
            "commands": [
                "{python} scripts/eval_schema_versioning.py --domains uav_hard,uav_extreme --n-problems 20 --timeout 60 --checkpoint results/scaling/ckpts/scale_base/final-step-0030000.pt --gpt2-nsp-checkpoint results/gpt2_planner/final.pt --strips-hgn-checkpoint results/strips_hgn/final.pt --unigraph-style-nsp-checkpoint results/unigraph_style_nsp/final.pt --heuristics goalcount,gpt2_nsp_pg,strips_hgn_pg,unigraph_style_nsp_pg,plangfm --device {device} --output results/planning/schema_versioning_eval{run_suffix}.json",
            ],
            "outputs": [
                "results/planning/schema_versioning_eval{run_suffix}.json",
            ],
        },
    },
    "plot": {
        "figures_main": {
            "description": "Generate main-paper figures used in manuscript.",
            "commands": [
                "{python} scripts/regen_figures.py",
                "{python} scripts/plot_pr_scatter.py",
                "{python} scripts/visualize_poincare_disk.py",
                "{python} scripts/plot_planning_analysis.py --eval-results results/planning/eval_results_canonical.json --output manuscript/pdf/figures/planning --format pdf --dpi 300",
            ],
            "outputs": [
                "manuscript/pdf/figures/domain/difficulty_vs_loss_scale_base.pdf",
                "manuscript/pdf/figures/comparison/ablation_domain_grid.pdf",
                "manuscript/pdf/figures/pr_curve_base_vs_large.pdf",
                "manuscript/pdf/figures/planning/avg_nodes_expanded_heatmap.pdf",
            ],
        },
        "figures_revision": {
            "description": "Generate revision figures and summary JSON.",
            "commands": [
                "{python} scripts/plot_revision_figures.py --output-dir manuscript/pdf/figures/revision --summary-output results/eval/revision_summary.json",
            ],
            "outputs": [
                "manuscript/pdf/figures/revision/ablation_components_tradeoffs.pdf",
                "manuscript/pdf/figures/revision/schema_versioning_transfer.pdf",
                "results/eval/revision_summary.json",
            ],
        },
    },
}


def list_stage(stage: str) -> List[str]:
    return sorted(REGISTRY.get(stage, {}).keys())
