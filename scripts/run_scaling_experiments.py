#!/usr/bin/env python3
"""
PlanGFM Scaling Experiments Runner.

Runs Tiny, Little, Small, Base scaling experiments in parallel.
Each GPU runs 2 experiments. After training, runs full complexity-based evaluation.

Usage:
    nohup python scripts/run_scaling_experiments.py --gpus 0,1,2 --resume --steps 30000 > logs/scale.log 2>&1 &
"""

import argparse
import glob
import json
import os
import re
import sys
import subprocess
import time
import site
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Dict, List, Tuple

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from configs.domain_complexity import (
    DOMAIN_COMPLEXITY, DIFFICULTY_STAGES, 
    get_stage, normalize_domain_name, get_complexity
)

# WiFo-aligned scaling configurations with Semantic-Routed NSP Head
# Using fixed K prototypes instead of dynamic per-type heads
# This enables: 1) Fixed param count, 2) Zero-shot generalization, 3) WiFo comparison
#
# WiFo Reference:
#   WiFo-Tiny:   0.3M  (6 layers, 64 width)
#   WiFo-Little: 1.4M  (6 layers, 128 width)
#   WiFo-Small:  5.5M  (6 layers, 256 width)
#   WiFo-Base:   21.6M (6 layers, 512 width)
#   WiFo-Large:  86.1M (8 layers, 768 width)

# Strict ladder scaling: all params monotonically increase
# WiFo/GPT2 Transformer width: 64 → 128 → 256 → 512 → 768
# GINE layers and K prototypes also scale up
# ============================================================================
# UNIFIED CONFIG FOR FAIR COMPARISON (科研公平对比)
# ============================================================================
# All experiments use IDENTICAL training hyperparameters:
#   - batch_size=1, grad_accumulation=8
#   - max_window_size=10
#   - Same optimizer, lr, scheduler settings
# Only model architecture varies (hidden, layers, prototypes)
# ============================================================================
UNIFIED_BATCH_SIZE = 2
UNIFIED_GRAD_ACC = 16  # Effective batch = 1*8 = 8
UNIFIED_MAX_WINDOW = 12
UNIFIED_LOG_INTERVAL = 10  # Faster feedback
UNIFIED_MAX_EDGES = 2000

SCALING_CONFIGS = {
    'tiny': {
        'desc': 'Tiny (64 width)',
        'hidden': 64,
        'layers': 2,
        'heads': 4,
        'transformer_layers': 1,
        'temporal_layers': 2,
        'temporal_heads': 4,
        'num_nsp_prototypes': 8,
        'num_edge_prototypes': 8,
        'batch_size': UNIFIED_BATCH_SIZE,
        'grad_accumulation': UNIFIED_GRAD_ACC,
        'max_window_size': UNIFIED_MAX_WINDOW,
    },
    'little': {
        'desc': 'Little (128 width)',
        'hidden': 128,
        'layers': 3,
        'heads': 4,
        'transformer_layers': 1,
        'temporal_layers': 3,
        'temporal_heads': 4,
        'num_nsp_prototypes': 16,
        'num_edge_prototypes': 16,
        'batch_size': UNIFIED_BATCH_SIZE,
        'grad_accumulation': UNIFIED_GRAD_ACC,
        'max_window_size': UNIFIED_MAX_WINDOW,
    },
    'small': {
        'desc': 'Small (256 width)',
        'hidden': 256,
        'layers': 4,
        'heads': 8,
        'transformer_layers': 2,
        'temporal_layers': 4,
        'temporal_heads': 8,
        'num_nsp_prototypes': 24,
        'num_edge_prototypes': 24,
        'batch_size': UNIFIED_BATCH_SIZE,
        'grad_accumulation': UNIFIED_GRAD_ACC,
        'max_window_size': UNIFIED_MAX_WINDOW,
    },
    'base': {
        'desc': 'Base (512 width, aligned with WiFo-base)',
        'hidden': 512,
        'layers': 5,
        'heads': 8,
        'transformer_layers': 2,
        'temporal_layers': 6,
        'temporal_heads': 8,
        'num_nsp_prototypes': 32,
        'num_edge_prototypes': 32,
        'batch_size': UNIFIED_BATCH_SIZE,
        'grad_accumulation': UNIFIED_GRAD_ACC,
        'max_window_size': UNIFIED_MAX_WINDOW,
    },
    'large': {
        'desc': 'Large (768 width, aligned with WiFo-large, GINE > base)',
        'hidden': 768,
        'layers': 6,  # GINE layers > base
        'heads': 12,
        'transformer_layers': 3,
        'temporal_layers': 8,
        'temporal_heads': 12,
        'num_nsp_prototypes': 32,  
        'num_edge_prototypes': 32,  
        'batch_size': 1,
        'grad_accumulation': UNIFIED_GRAD_ACC*2,
        'max_window_size': UNIFIED_MAX_WINDOW,
    },
}


def step_from_checkpoint(path: str) -> int:
    if not path:
        return -1
    m = re.search(r"(?:step|final-step)-(\d+)\.pt$", os.path.basename(path))
    return int(m.group(1)) if m else -1


def find_latest_checkpoint(save_dir: str) -> str:
    if not os.path.isdir(save_dir):
        return ""
    candidates = glob.glob(os.path.join(save_dir, "step-*.pt"))
    candidates += glob.glob(os.path.join(save_dir, "final-step-*.pt"))
    if not candidates:
        return ""
    latest = max(candidates, key=step_from_checkpoint)
    return latest


def build_train_command(
    scale_name: str,
    config: Dict,
    device: str,
    data_path: str,
    total_steps: int,
    output_base: str,
    use_semantic_nsp: bool = True,
    resume: bool = False,
) -> str:
    """Build the training command for a scaling experiment."""
    logdir = f"{output_base}/runs/scale_{scale_name}"
    save_dir = f"{output_base}/ckpts/scale_{scale_name}"
    log_file = f"{output_base}/logs/scale_{scale_name}.log"
    
    # Use pre-computed caches (NO runtime BGE) - Standard LoRA version
    lora_path = "models/output_lora"
    schema_cache = "pretrain/cache/schema_embeddings_BAAI_bge-m3+output_lora.pt"
    goal_cache = "pretrain/cache/goal_embeddings_BAAI_bge-m3+output_lora.pt"
    
    # Adjust batch size and window size based on model scale to prevent OOM
    batch_size = config.get('batch_size', 8)
    max_window = config.get('max_window_size', 12)
    grad_accum = config.get('grad_accumulation', 1)
    
    resume_from = find_latest_checkpoint(save_dir) if resume else ""
    resume_step = step_from_checkpoint(resume_from)
    if resume_from and resume_step >= 0 and total_steps <= resume_step:
        total_steps = resume_step + max(1, total_steps)
    # Use current python executable to ensure environment consistency
    python_exec = sys.executable
    cmd = f"""PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True {python_exec} -m pretrain.train_curriculum \
  --data {data_path} \
  --total-steps {total_steps} \
  --batch-size {batch_size} \
  --grad-accumulation {grad_accum} \
  --hidden {config['hidden']} \
  --layers {config['layers']} \
  --heads {config['heads']} \
  --transformer-layers {config['transformer_layers']} \
  --temporal-layers {config['temporal_layers']} \
  --temporal-heads {config['temporal_heads']} \
  --lora-path {lora_path} \
  --schema-cache {schema_cache} \
  --goal-cache {goal_cache} \
  --min-window-size 2 \
  --max-window-size {max_window} \
  --log-interval {UNIFIED_LOG_INTERVAL} \
  --val-interval 5000 \
  --save-interval 2000 \
  --curriculum-warmup 0.0 \
  --max-edges-per-state {UNIFIED_MAX_EDGES} \
  --logdir {logdir} \
  --save-dir {save_dir} \
  --device {device}"""
    if resume_from:
        cmd += f" \
  --resume-from {resume_from}"
    
    # Add semantic NSP parameters if enabled
    if use_semantic_nsp:
        num_nsp_prototypes = config.get('num_nsp_prototypes', 32)
        cmd += f" \
  --use-semantic-nsp \
  --num-nsp-prototypes {num_nsp_prototypes}"
    
    # Add edge prototype parameters (always enabled now)
    num_edge_prototypes = config.get('num_edge_prototypes', 32)
    cmd += f" \
  --num-edge-prototypes {num_edge_prototypes}"
    
    return cmd, log_file, save_dir, resume_from, resume_step, total_steps


def run_training(scale_name: str, config: Dict, device: str, data_path: str, 
                 total_steps: int, output_base: str, 
                 use_semantic_nsp: bool = True, resume: bool = False) -> Tuple[str, bool, str]:
    """Run a single training experiment."""
    cmd, log_file, save_dir, resume_from, resume_step, adjusted_steps = build_train_command(
        scale_name, config, device, data_path, total_steps, output_base,
        use_semantic_nsp=use_semantic_nsp,
        resume=resume,
    )
    
    # Create directories
    os.makedirs(os.path.dirname(log_file), exist_ok=True)
    os.makedirs(save_dir, exist_ok=True)
    
    print(f"[{scale_name}] Starting on {device}...")
    print(f"[{scale_name}] Log: {log_file}")
    if resume_from:
        print(f"[{scale_name}] Resuming from: {resume_from}")
        if resume_step >= 0 and adjusted_steps != total_steps:
            print(f"[{scale_name}] Adjusted total steps -> {adjusted_steps} (resume step {resume_step})")
    
    try:
        with open(log_file, 'w') as f:
            env = os.environ.copy()
            # Force use of bundled cuDNN (8.9.2) over system (8.7.0)
            # Strategy: Explicitly find nvidia/cudnn/lib in sys.prefix and prepend to LD_LIBRARY_PATH
            try:
                # Construct path relative to current python environment
                # e.g., .../lib/python3.10/site-packages/nvidia/cudnn/lib
                py_ver = f"python{sys.version_info.major}.{sys.version_info.minor}"
                cudnn_lib_dir = os.path.join(sys.prefix, "lib", py_ver, "site-packages", "nvidia", "cudnn", "lib")
                
                if os.path.exists(cudnn_lib_dir):
                    current_ld = env.get("LD_LIBRARY_PATH", "")
                    env["LD_LIBRARY_PATH"] = f"{cudnn_lib_dir}:{current_ld}"
                else:
                    # Fallback search in site packages if sys.prefix structure differs
                    import site
                    found = False
                    for pkg in site.getsitepackages() + [site.getusersitepackages()]:
                        if isinstance(pkg, str):
                            path = os.path.join(pkg, "nvidia/cudnn/lib")
                            if os.path.exists(path):
                                current_ld = env.get("LD_LIBRARY_PATH", "")
                                env["LD_LIBRARY_PATH"] = f"{path}:{current_ld}"
                                found = True
                                break
                    if not found:
                         # Last resort: clear LD_LIBRARY_PATH
                         env.pop("LD_LIBRARY_PATH", None)
            except Exception:
                 env.pop("LD_LIBRARY_PATH", None)

            process = subprocess.run(
                cmd,
                shell=True,
                stdout=f,
                stderr=subprocess.STDOUT,
                cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                env=env,
            )
        
        success = process.returncode == 0
        return scale_name, success, save_dir
    except Exception as e:
        return scale_name, False, str(e)


def run_evaluation(checkpoint_path: str, data_path: str, output_path: str, 
                   device: str) -> Dict:
    """Run per-domain evaluation on a checkpoint."""
    cmd = f"""python -m pretrain.eval_per_domain \
  --checkpoint {checkpoint_path} \
  --data {data_path} \
  --output {output_path} \
  --device {device} \
  --batch-size 8 \
  --samples-per-domain 100"""
    
    try:
        env = os.environ.copy()
        # Force use of bundled cuDNN (8.9.2) over system (8.7.0)
        try:
            py_ver = f"python{sys.version_info.major}.{sys.version_info.minor}"
            cudnn_lib_dir = os.path.join(sys.prefix, "lib", py_ver, "site-packages", "nvidia", "cudnn", "lib")
            
            if os.path.exists(cudnn_lib_dir):
                current_ld = env.get("LD_LIBRARY_PATH", "")
                env["LD_LIBRARY_PATH"] = f"{cudnn_lib_dir}:{current_ld}"
            else:
                env.pop("LD_LIBRARY_PATH", None)
        except Exception:
            env.pop("LD_LIBRARY_PATH", None)

        subprocess.run(
            cmd,
            shell=True,
            check=True,
            cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            env=env,
        )
        
        if os.path.exists(output_path):
            with open(output_path) as f:
                return json.load(f)
    except Exception as e:
        print(f"Evaluation failed: {e}")
    
    return {}


def aggregate_by_complexity(per_domain_results: Dict) -> Dict:
    """Aggregate results by complexity stage."""
    stage_losses = {stage: [] for stage in DIFFICULTY_STAGES}
    
    for domain, stats in per_domain_results.items():
        norm_domain = normalize_domain_name(domain)
        complexity = DOMAIN_COMPLEXITY.get(norm_domain, 5.0)
        stage = get_stage(complexity)
        
        loss = stats.get('mean_loss', 0)
        if loss > 0 and loss < 10:
            stage_losses[stage].append(loss)
    
    result = {}
    all_losses = []
    
    for stage, losses in stage_losses.items():
        if losses:
            avg = sum(losses) / len(losses)
            result[stage] = {
                'avg_loss': avg,
                'count': len(losses),
            }
            all_losses.extend(losses)
    
    if all_losses:
        result['overall'] = {
            'avg_loss': sum(all_losses) / len(all_losses),
            'count': len(all_losses),
        }
    
    return result


def generate_final_report(all_results: Dict, output_path: str):
    """Generate final JSON and Markdown report."""
    
    # JSON output
    json_path = os.path.join(output_path, "scaling_results.json")
    with open(json_path, 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f"JSON results saved to: {json_path}")
    
    # Markdown table
    md_path = os.path.join(output_path, "scaling_results.md")
    with open(md_path, 'w') as f:
        f.write("# PlanGFM Scaling Experiment Results\n\n")
        f.write("## Summary by Complexity\n\n")
        f.write("| Model | Params | Easy (Avg) | Medium (Avg) | Hard (Avg) | **Overall** |\n")
        f.write("| :--- | :--- | :--- | :--- | :--- | :--- |\n")
        
        for scale_name in ['base', 'small', 'little', 'tiny']:
            if scale_name not in all_results:
                continue
            
            data = all_results[scale_name]
            params = SCALING_CONFIGS[scale_name]['params']
            agg = data.get('aggregated', {})
            
            easy = agg.get('Easy', {}).get('avg_loss', '-')
            medium = agg.get('Medium', {}).get('avg_loss', '-')
            hard = agg.get('Hard', {}).get('avg_loss', '-')
            overall = agg.get('overall', {}).get('avg_loss', '-')
            
            if isinstance(easy, float):
                easy = f"{easy:.4f}"
            if isinstance(medium, float):
                medium = f"{medium:.4f}"
            if isinstance(hard, float):
                hard = f"{hard:.4f}"
            if isinstance(overall, float):
                overall = f"**{overall:.4f}**"
            
            f.write(f"| PlanGFM-{scale_name.capitalize()} | {params} | {easy} | {medium} | {hard} | {overall} |\n")
        
        f.write("\n## Per-Domain Details\n\n")
        
        for scale_name in ['base', 'small', 'little', 'tiny']:
            if scale_name not in all_results:
                continue
            
            f.write(f"### PlanGFM-{scale_name.capitalize()}\n\n")
            f.write("| Domain | Complexity | Loss |\n")
            f.write("| :--- | :--- | :--- |\n")
            
            per_domain = all_results[scale_name].get('per_domain', {})
            sorted_domains = sorted(per_domain.keys(), 
                                    key=lambda d: DOMAIN_COMPLEXITY.get(normalize_domain_name(d), 5.0))
            
            for domain in sorted_domains:
                norm_domain = normalize_domain_name(domain)
                complexity = DOMAIN_COMPLEXITY.get(norm_domain, 5.0)
                loss = per_domain[domain].get('mean_loss', '-')
                if isinstance(loss, float):
                    loss = f"{loss:.4f}"
                f.write(f"| {domain} | {complexity:.2f} | {loss} |\n")
            
            f.write("\n")
    
    print(f"Markdown report saved to: {md_path}")


def main():
    parser = argparse.ArgumentParser(description="Run PlanGFM Scaling Experiments")
    parser.add_argument("--gpus", type=str, default="1,2,3,4",
                       help="Comma-separated GPU IDs. Avoid GPU:0 for other model loading")
    parser.add_argument("--steps", type=int, default=20000,
                       help="Total training steps per experiment")
    parser.add_argument("--data", type=str, default="data/trace_pretrain",
                       help="Path to training data")
    parser.add_argument("--output", type=str, default="results/scaling",
                       help="Output directory base")
    parser.add_argument("--skip-train", action="store_true",
                       help="Skip training, only run evaluation on existing checkpoints")
    parser.add_argument("--use-semantic-nsp", action="store_true", default=True,
                       help="Use semantic-routed NSP heads (default: True)")
    parser.add_argument("--no-semantic-nsp", dest="use_semantic_nsp", action="store_false",
                       help="Disable semantic-routed NSP heads (use per-type heads)")
    parser.add_argument("--resume", action="store_true",
                       help="Resume from latest checkpoint if available")
    parser.add_argument("--scales", type=str, default=None,
                       help="Comma-separated scale names to run (e.g., 'large' or 'tiny,small'). Default: all")
    args = parser.parse_args()
    
    gpu_list = [f"cuda:{g.strip()}" for g in args.gpus.split(',')]
    output_base = args.output
    
    # Create output directories
    os.makedirs(f"{output_base}/logs", exist_ok=True)
    os.makedirs(f"{output_base}/ckpts", exist_ok=True)
    os.makedirs(f"{output_base}/results", exist_ok=True)
    
    print("="*60)
    print("PlanGFM Scaling Experiments")
    print("="*60)
    print(f"GPUs: {gpu_list}")
    print(f"Steps: {args.steps}")
    print(f"Data: {args.data}")
    print(f"Output: {output_base}")
    print()
    
    # Assign experiments to GPUs (2 per GPU)
    if args.scales:
        # Filter to specified scales
        requested_scales = [s.strip() for s in args.scales.split(',')]
        experiments = [s for s in requested_scales if s in SCALING_CONFIGS]
        if not experiments:
            print(f"Error: No valid scales found in '{args.scales}'")
            print(f"Available scales: {list(SCALING_CONFIGS.keys())}")
            sys.exit(1)
    else:
        experiments = list(SCALING_CONFIGS.keys())  # ['tiny', 'little', 'small', 'base', 'large']
    gpu_assignments = []
    
    # GPU Assignment:
    # - tiny, little, small: GPU 0 (run serially, small models)
    # - base: GPU 1 (medium model)
    # - large: GPU 2 (dedicated, largest model)
    GPU_ASSIGNMENT = {
        'tiny': 0,
        'little': 0,
        'small': 0,
        'base': 1,
        'large': 2,
    }
    
    for exp in experiments:
        gpu_idx = GPU_ASSIGNMENT.get(exp, 0)
        if gpu_idx < len(gpu_list):
            gpu_assignments.append((exp, gpu_list[gpu_idx]))
        else:
            gpu_assignments.append((exp, gpu_list[0]))
    
    print("Experiment assignments:")
    for exp, gpu in gpu_assignments:
        print(f"  {exp}: {gpu}")
    print()
    
    # Run training in parallel (if not skipped)
    training_results = {}
    
    if not args.skip_train:
        print("Starting parallel training...")
        
        # Use ProcessPoolExecutor for parallel execution
        with ProcessPoolExecutor(max_workers=len(experiments)) as executor:
            futures = {}
            for exp, gpu in gpu_assignments:
                future = executor.submit(
                    run_training,
                    exp,
                    SCALING_CONFIGS[exp],
                    gpu,
                    args.data,
                    args.steps,
                    output_base,
                    args.use_semantic_nsp,
                    args.resume,
                )
                futures[future] = exp
            
            for future in as_completed(futures):
                exp_name = futures[future]
                try:
                    scale_name, success, save_dir = future.result()
                    status = "SUCCESS" if success else "FAILED"
                    print(f"[{scale_name}] {status} - {save_dir}")
                    training_results[scale_name] = {
                        'success': success,
                        'save_dir': save_dir,
                    }
                except Exception as e:
                    print(f"[{exp_name}] ERROR: {e}")
                    training_results[exp_name] = {
                        'success': False,
                        'error': str(e),
                    }
    else:
        print("Skipping training, using existing checkpoints...")
        for exp in experiments:
            save_dir = f"{output_base}/ckpts/scale_{exp}"
            training_results[exp] = {
                'success': os.path.exists(save_dir),
                'save_dir': save_dir,
            }
    
    # Run evaluations
    print("\n" + "="*60)
    print("Running Complexity-Based Evaluations")
    print("="*60)
    
    all_results = {}
    
    for exp in experiments:
        if exp not in training_results or not training_results[exp].get('success'):
            print(f"[{exp}] Skipping evaluation (training failed or missing)")
            continue
        
        save_dir = training_results[exp]['save_dir']
        
        # Find latest checkpoint
        ckpt_files = [f for f in os.listdir(save_dir) if f.endswith('.pt')] if os.path.exists(save_dir) else []
        if not ckpt_files:
            print(f"[{exp}] No checkpoint found in {save_dir}")
            continue
        
        # Prefer final checkpoint
        final_ckpts = [f for f in ckpt_files if 'final' in f]
        if final_ckpts:
            ckpt_file = final_ckpts[0]
        else:
            # Use latest by step number
            ckpt_files.sort()
            ckpt_file = ckpt_files[-1]
        
        ckpt_path = os.path.join(save_dir, ckpt_file)
        eval_output = f"{output_base}/results/eval_{exp}.json"
        
        # Use first available GPU for evaluation
        eval_device = gpu_list[0]
        
        print(f"[{exp}] Evaluating {ckpt_path}...")
        per_domain_results = run_evaluation(ckpt_path, args.data, eval_output, eval_device)
        
        if per_domain_results:
            aggregated = aggregate_by_complexity(per_domain_results)
            all_results[exp] = {
                'config': SCALING_CONFIGS[exp],
                'checkpoint': ckpt_path,
                'per_domain': per_domain_results,
                'aggregated': aggregated,
            }
            
            # Print summary
            print(f"  Easy: {aggregated.get('Easy', {}).get('avg_loss', 'N/A'):.4f}" if 'Easy' in aggregated else "  Easy: N/A")
            print(f"  Medium: {aggregated.get('Medium', {}).get('avg_loss', 'N/A'):.4f}" if 'Medium' in aggregated else "  Medium: N/A")
            print(f"  Hard: {aggregated.get('Hard', {}).get('avg_loss', 'N/A'):.4f}" if 'Hard' in aggregated else "  Hard: N/A")
            print(f"  Overall: {aggregated.get('overall', {}).get('avg_loss', 'N/A'):.4f}" if 'overall' in aggregated else "  Overall: N/A")
    
    # Generate final report
    print("\n" + "="*60)
    print("Generating Final Report")
    print("="*60)
    
    generate_final_report(all_results, f"{output_base}/results")
    
    print("\n" + "="*60)
    print("SCALING EXPERIMENTS COMPLETE")
    print("="*60)


if __name__ == "__main__":
    main()
