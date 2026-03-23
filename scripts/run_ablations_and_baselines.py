#!/usr/bin/env python3
"""
Run ablation studies and baselines in parallel.

Experiments:
1. Ablation: w/o Rich Text (No schema cache)
2. Ablation: w/o Temporal (No temporal transformer)
3. Baseline: LoRA (Standard baseline)
4. Baseline: Base (No LoRA)

Usage:
    nohup python scripts/run_ablations_and_baselines.py --gpus 3,4,5 --resume --steps 30000 > logs/ablations_and_baselines.log 2>&1 &
"""

import argparse
import glob
import os
import re
import sys
import subprocess
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Dict, Tuple

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from configs.domain_complexity import DOMAIN_COMPLEXITY, normalize_domain_name

# ============================================================================
# UNIFIED CONFIG FOR FAIR COMPARISON (科研公平对比)
# ============================================================================
# All ablations use IDENTICAL hyperparameters as scaling "base":
#   - hidden=512, layers=5, heads=8
#   - batch_size=1, grad_accumulation=8
#   - max_window_size=10
# ============================================================================
UNIFIED_BATCH_SIZE = 2
UNIFIED_GRAD_ACC = 16  # Effective batch = 1*8 = 8
UNIFIED_MAX_WINDOW = 12
UNIFIED_LOG_INTERVAL = 10  # Faster feedback
UNIFIED_MAX_EDGES = 2000

# Ablation base: aligned with scaling "base" config
BASE_ARGS = '--hidden 512 --layers 5 --heads 8 --transformer-layers 2 --temporal-layers 6 --temporal-heads 8'
SEMANTIC_NSP_ARGS = '--use-semantic-nsp --num-nsp-prototypes 32 --num-edge-prototypes 32'
LORA_PATH = 'models/output_lora'
# Schema caches (rich text embeddings)
SCHEMA_CACHE_LORA = 'pretrain/cache/schema_embeddings_BAAI_bge-m3+output_lora.pt'
SCHEMA_CACHE_BASE = 'pretrain/cache/schema_embeddings_BAAI_bge-m3_base.pt'
# Goal caches (NO runtime BGE)
GOAL_CACHE_LORA = 'pretrain/cache/goal_embeddings_BAAI_bge-m3+output_lora.pt'
GOAL_CACHE_BASE = 'pretrain/cache/goal_embeddings_BAAI_bge-m3_base.pt'
# Raw caches (for no_richtext: raw node/edge/goal embeddings)
RAW_CACHE_LORA = 'pretrain/cache/raw_embeddings_BAAI_bge-m3+output_lora.pt'
SCHEMA_CACHE_LORA_EUCLIDEAN = 'pretrain/cache/schema_embeddings_BAAI_bge-m3+output_lora_euclidean.pt'
GOAL_CACHE_LORA_EUCLIDEAN = 'pretrain/cache/goal_embeddings_BAAI_bge-m3+output_lora_euclidean.pt'

# Ablation experiments (3 groups, comparing against scaling "small")
# ALL use pre-computed caches - NO runtime BGE!
EXPERIMENTS = {
    'ablation_no_richtext': {
        # w/o Rich Text: use raw_cache as schema_cache (raw names instead of rich descriptions)
        'args': f'--schema-cache {RAW_CACHE_LORA} --goal-cache {GOAL_CACHE_LORA} --lora-path {LORA_PATH} {BASE_ARGS} {SEMANTIC_NSP_ARGS}',
        'desc': 'w/o Rich Text (Raw embeddings, no rich descriptions)'
    },
    'ablation_no_temporal': {
        # w/o Temporal: temporal_layers=0, use base config for other params
        'args': f'--temporal-layers 0 --lora-path {LORA_PATH} --schema-cache {SCHEMA_CACHE_LORA} --goal-cache {GOAL_CACHE_LORA} {BASE_ARGS.replace("--temporal-layers 6", "")} {SEMANTIC_NSP_ARGS}',
        'desc': 'w/o Temporal Transformer'
    },
    'ablation_base_bge': {
        # w/o LoRA: use base BGE caches
        'args': f'--lora-path "" --schema-cache {SCHEMA_CACHE_BASE} --goal-cache {GOAL_CACHE_BASE} --text-euclidean {BASE_ARGS} {SEMANTIC_NSP_ARGS}',
        'desc': 'w/o LoRA (Base BGE model)',
        'batch_size': 1,
        'grad_accumulation': 8,
    },
    'ablation_no_hyperbolic': {
        'args': (
            f'--lora-path {LORA_PATH} --schema-cache {SCHEMA_CACHE_LORA_EUCLIDEAN} '
            f'--goal-cache {GOAL_CACHE_LORA_EUCLIDEAN} --disable-hyperbolic-head '
            f'{BASE_ARGS} {SEMANTIC_NSP_ARGS}'
        ),
        'desc': 'w/o Hyperbolic hierarchy prior (Euclidean-only cache + backbone)',
    },
    'ablation_no_routing': {
        'args': (
            f'--lora-path {LORA_PATH} --schema-cache {SCHEMA_CACHE_LORA} '
            f'--goal-cache {GOAL_CACHE_LORA} --disable-semantic-routing '
            f'{BASE_ARGS} {SEMANTIC_NSP_ARGS}'
        ),
        'desc': 'w/o Semantic Routing (uniform top-2 routing)',
    },
    'ablation_no_moe': {
        'args': (
            f'--lora-path {LORA_PATH} --schema-cache {SCHEMA_CACHE_LORA} '
            f'--goal-cache {GOAL_CACHE_LORA} --disable-moe '
            f'{BASE_ARGS} {SEMANTIC_NSP_ARGS}'
        ),
        'desc': 'w/o MoE (shared experts only)',
    },
}


def find_latest_checkpoint(save_dir: str) -> str:
    if not os.path.isdir(save_dir):
        return ""
    candidates = glob.glob(os.path.join(save_dir, "step-*.pt"))
    candidates += glob.glob(os.path.join(save_dir, "final-step-*.pt"))
    if not candidates:
        return ""
    def step_from_name(path: str) -> int:
        m = re.search(r"(?:step|final-step)-(\d+)\.pt$", os.path.basename(path))
        return int(m.group(1)) if m else -1
    latest = max(candidates, key=step_from_name)
    return latest

def run_experiment(
    name: str,
    config: Dict,
    gpu: str,
    steps: int,
    data_path: str,
    output_base: str,
    resume: bool,
) -> Tuple[str, bool, str]:
    """Run a single experiment."""
    log_file = f"{output_base}/logs/{name}.log"
    save_dir = f"{output_base}/ckpts/{name}"
    resume_from = find_latest_checkpoint(save_dir) if resume else ""
    
    # Allow per-experiment batch size override
    batch_size = config.get('batch_size', UNIFIED_BATCH_SIZE)
    grad_acc = config.get('grad_accumulation', UNIFIED_GRAD_ACC)
    
    cmd = f"""PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python -m pretrain.train_curriculum \
  --data {data_path} \
  --total-steps {steps} \
  --batch-size {batch_size} \
  --grad-accumulation {grad_acc} \
  --min-window-size 2 \
  --max-window-size {UNIFIED_MAX_WINDOW} \
  --log-interval {UNIFIED_LOG_INTERVAL} \
  --val-interval 5000 \
  --save-interval 2000 \
  --curriculum-warmup 0.0 \
  --max-edges-per-state {UNIFIED_MAX_EDGES} \
  --logdir {output_base}/runs/{name} \
  --save-dir {save_dir} \
  --device {gpu} \
  {config['args']}"""
    if resume_from:
        cmd += f" \
  --resume-from {resume_from}"
    
    print(f"[{name}] Starting on {gpu}...")
    print(f"[{name}] Log: {log_file}")
    if resume_from:
        print(f"[{name}] Resuming from: {resume_from}")
    
    try:
        with open(log_file, 'w') as f:
            process = subprocess.run(
                cmd,
                shell=True,
                stdout=f,
                stderr=subprocess.STDOUT,
                cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            )
        return name, process.returncode == 0, save_dir
    except Exception as e:
        return name, False, str(e)

def main():
    parser = argparse.ArgumentParser(description="Run Ablations and Baselines")
    parser.add_argument("--gpus", type=str, default="3,4,5", help="Comma-separated GPU IDs. Avoid GPU:0")
    parser.add_argument("--steps", type=int, default=20000, help="Training steps")
    parser.add_argument("--data", type=str, default="data/trace_pretrain", help="Data path")
    parser.add_argument("--output", type=str, default="results/ablations", help="Output directory")
    parser.add_argument("--exp", type=str, default="all", 
                       help="Experiment to run: all, or comma-separated names")
    parser.add_argument("--resume", action="store_true",
                       help="Resume from latest checkpoint if available")
    args = parser.parse_args()
    
    gpus = [f"cuda:{g.strip()}" for g in args.gpus.split(',')]
    os.makedirs(f"{args.output}/logs", exist_ok=True)
    os.makedirs(f"{args.output}/ckpts", exist_ok=True)
    
    print("="*60)
    print("Running Ablations and Baselines")
    print("="*60)
    
    # Filter experiments
    if args.exp == "all":
        tasks = list(EXPERIMENTS.keys())
    else:
        tasks = [t.strip() for t in args.exp.split(',') if t.strip() in EXPERIMENTS]
    
    if not tasks:
        print("No valid experiments selected!")
        return
    # Each ablation gets its own GPU for parallel execution
    GPU_ASSIGNMENT = {
        'ablation_base_bge': 0,
        'ablation_no_richtext': 1,
        'ablation_no_temporal': 2,
        'ablation_no_hyperbolic': 0,
        'ablation_no_routing': 1,
        'ablation_no_moe': 2,
    }
    assignments = []
    for task in tasks:
        gpu_idx = GPU_ASSIGNMENT.get(task, 0)
        if gpu_idx < len(gpus):
            assignments.append((task, gpus[gpu_idx]))
        else:
            assignments.append((task, gpus[0]))
    
    print("Assignments:")
    for task, gpu in assignments:
        print(f"  {task}: {gpu}")
    print()
    
    # Parallel execution - each ablation on its own GPU
    with ProcessPoolExecutor(max_workers=len(assignments)) as executor:
        futures = {
            executor.submit(
                run_experiment, 
                task, 
                EXPERIMENTS[task], 
                gpu, 
                args.steps, 
                args.data, 
                args.output,
                args.resume,
            ): task for task, gpu in assignments
        }
        
        for future in as_completed(futures):
            name = futures[future]
            try:
                name, success, info = future.result()
                status = "SUCCESS" if success else "FAILED"
                print(f"[{name}] {status} - {info}")
            except Exception as e:
                print(f"[{name}] ERROR: {e}")

if __name__ == "__main__":
    main()
