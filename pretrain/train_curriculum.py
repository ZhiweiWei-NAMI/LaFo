#!/usr/bin/env python3
"""
Curriculum-based pretraining with LoRA-finetuned BGE-m3.

Usage:
    python -m pretrain.train_curriculum \
      --data data/trace_smoke \
      --total-steps 10000 \
      --device cuda
"""
import multiprocessing
import os
import argparse
import math

import torch
from torch.utils.tensorboard import SummaryWriter
from torch.utils.data import DataLoader

from pretrain.datasets.curriculum_dataset import CurriculumTransitionDataset, StepAwareSampler
from pretrain.model.graph_transformer_openvocab import GraphPretrainer
from pretrain.semantics.text_encoder import TextEncoder
from torch_geometric.data import Batch
from configs.domain_complexity import DOMAIN_COMPLEXITY, get_complexity, normalize_domain_name


def trajectory_collate_fn(batch_list):
    """Collate trajectory windows into batched format for unified training.
    
    Handles variable-length trajectories by truncating to minimum length in batch.
    This is necessary because curriculum learning produces different window sizes.
    """
    # print(f"DEBUG: trajectory_collate_fn called with {len(batch_list) if batch_list else 0} items")
    if not batch_list:
        return None
    
    B = len(batch_list)
    
    # Find minimum trajectory length in batch (handles variable window sizes)
    L = min(len(item['graphs']) for item in batch_list)
    if L < 2:
        # Need at least 2 states for NSP (predict next from current)
        return None
    
    # Batch graphs per timestep: trajectory_data[t] = Batch of B graphs
    trajectory_data = []
    for t in range(L):
        graphs_at_t = [batch_list[b]['graphs'][t] for b in range(B)]
        batched = Batch.from_data_list(graphs_at_t)
        trajectory_data.append(batched)
    
    goal_texts = [batch_list[b]['goal_text'] for b in range(B)]
    # Truncate step_ids to L as well
    step_ids = torch.tensor([batch_list[b]['step_ids'][:L] for b in range(B)])  # [B, L]
    # Collect domain names for validation metrics
    domains = [batch_list[b].get('domain', '') for b in range(B)]
    
    return {
        'trajectory_data': trajectory_data,
        'goal_texts': goal_texts,
        'step_ids': step_ids,
        'domains': domains,
    }


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=str, required=True)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--grad-accumulation", type=int, default=8,
                   help="Gradient accumulation steps (effective batch = batch_size * grad_accumulation)")
    p.add_argument("--num-workers", type=int, default=0)
    
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--total-steps", type=int, default=1000)
    p.add_argument("--logdir", type=str, default="runs/pretrain_curriculum")
    p.add_argument("--save-dir", type=str, default="ckpts/pretrain_curriculum")
    p.add_argument("--save-interval", type=int, default=2000)
    p.add_argument("--log-interval", type=int, default=100)
    p.add_argument("--val-interval", type=int, default=10000)
    p.add_argument("--device", type=str, default="cuda:2" if torch.cuda.is_available() else "cpu")
    p.add_argument("--resume-from", type=str, default="")
    p.add_argument("--inspect-only", action="store_true",
                   help="Load checkpoint and print NSP predictions for a few batches, then exit")
    p.add_argument("--inspect-batches", type=int, default=3,
                   help="Number of batches to inspect when --inspect-only is set")
    p.add_argument("--inspect-zero-fallbacks", action="store_true",
                   help="Report zero-vector fallback counts during --inspect-only")
    
    p.add_argument("--curriculum-warmup", type=float, default=0.3)
    
    p.add_argument("--text-model", type=str, default="BAAI/bge-m3")
    p.add_argument("--lora-path", type=str, default="models/output_lora",
                   help="Path to LoRA adapter, or 'none'/'' to use base model without LoRA")
    p.add_argument("--hyperbolic-dim", type=int, default=None,
                   help="Dimension of hyperbolic subspace (default: auto-detect from lora_path or 1024)")
    p.add_argument("--schema-cache", type=str, default="",
                   help="Path to pre-computed schema embeddings (rich PDDL rule text)")
    p.add_argument("--goal-cache", type=str, default="",
                   help="Path to pre-computed goal embeddings (eliminates runtime BGE for goals)")
    p.add_argument("--text-euclidean", action="store_true",
                   help="Skip tangent projection for text embeddings (use raw Euclidean BGE)")
    p.add_argument("--disable-hyperbolic-head", action="store_true",
                   help="Disable hyperbolic hierarchy prior; forces hyperbolic_dim=0 and Euclidean text flow")
    
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--heads", type=int, default=4)
    
    p.add_argument("--weight-nsp", type=float, default=1.0, help="Next State Prediction loss weight")
    
    p.add_argument("--max-tokens", type=int, default=64, help="Max nodes selected for Transformer global attention")
    p.add_argument("--transformer-layers", type=int, default=2, help="Number of Transformer layers after GNN")
    
    # Temporal Transformer parameters
    p.add_argument("--temporal-layers", type=int, default=6, help="Number of Temporal Transformer layers")
    p.add_argument("--temporal-heads", type=int, default=8, help="Number of attention heads in Temporal Transformer")
    
    # Trajectory parameters (unified: all data is trajectories)
    p.add_argument("--min-window-size", type=int, default=2, help="Minimum trajectory window size (2 = single transition)")
    p.add_argument("--max-window-size", type=int, default=16, help="Maximum trajectory window size")
    
    # Semantic-routed NSP head parameters (for zero-shot generalization)
    p.add_argument("--use-semantic-nsp", action="store_true", 
                   help="Use semantic-routed prototype heads instead of per-type heads")
    p.add_argument("--num-nsp-prototypes", type=int, default=32,
                   help="Number of prototype heads for semantic routing (K)")
    p.add_argument("--disable-semantic-routing", action="store_true",
                   help="Keep expert count fixed but use uniform routing weights with fixed top-2 expert selection")
    p.add_argument("--diversity-loss-weight", type=float, default=0.01,
                   help="Weight for prototype diversity regularization")
    
    # Semantic-routed edge conv parameters (for zero-shot edge type generalization)
    p.add_argument("--num-edge-prototypes", type=int, default=32,
                   help="Number of prototype edge convolutions for semantic routing")
    p.add_argument("--disable-moe", action="store_true",
                   help="Disable routed experts and keep only shared experts in encoder and NSP head")
    
    # Experiment tracking
    p.add_argument("--exp-name", type=str, default="",
                   help="Experiment name for logging")
    
    # OOM protection
    p.add_argument("--max-edges-per-state", type=int, default=2000,
                   help="Max edges per state graph (skip larger samples for OOM protection)")
    
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.logdir, exist_ok=True)
    os.makedirs(args.save_dir, exist_ok=True)
    
    writer = SummaryWriter(log_dir=args.logdir)
    
    # Create shared step counter for multi-worker curriculum synchronization
    # This allows DataLoader workers to see real-time training progress
    shared_step = multiprocessing.Value('i', 0)  # 'i' = signed int
    
    # Training Dataset (unified: all data is trajectories)
    train_ds = CurriculumTransitionDataset(
        data_path=args.data,
        total_steps=args.total_steps,
        mask_ratio=0.0,  # No relation masking - using NSP
        curriculum_warmup=args.curriculum_warmup,
        shared_step=shared_step,
        split='train',
        val_ratio=0.2,
        min_window_size=args.min_window_size,
        max_window_size=args.max_window_size,
        max_edges_per_state=args.max_edges_per_state,
    )
    sampler = StepAwareSampler(train_ds)
    
    # Unified collate function for trajectory batches
    # (trajectory_collate_fn is defined globally to be picklable)
    collate_fn = trajectory_collate_fn
    
    # num_workers=2 for faster data loading (trades RAM for speed)
    train_dl = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        num_workers=2,
        collate_fn=collate_fn,
        prefetch_factor=2,
    )

    # DISABLED: Validation removed to save ~11GB RAM per process
    # val_ds = None
    # val_dl = None
    
    # Load goal cache (REQUIRED - eliminates runtime BGE for goal encoding)
    goal_cache = None
    goal_cache_path = args.goal_cache
    if goal_cache_path and os.path.exists(goal_cache_path):
        goal_cache = torch.load(goal_cache_path, map_location='cpu')
        print(f"[GoalCache] Loaded {len(goal_cache)} goals from {goal_cache_path}")
    else:
        raise RuntimeError(f"Goal cache required but not found: {goal_cache_path}\n"
                          "Run: python pretrain/cache/build_all_caches.py")
    
    # NO TextEncoder loaded - all embeddings come from cache
    # This eliminates ~2.3GB GPU + ~2GB RAM per process
    text_encoder = None
    print("TextEncoder: DISABLED (using cache only)")
    
    # Model (unified: NSP only)
    task_weights = {'NSP': args.weight_nsp}
    
    # Resolve schema cache path (for rich PDDL rule embeddings)
    schema_cache_path = None
    if args.schema_cache and os.path.exists(args.schema_cache):
        schema_cache_path = args.schema_cache
    
    # Auto-detect hyperbolic_dim if not specified
    hyperbolic_dim = args.hyperbolic_dim
    if hyperbolic_dim is None and args.lora_path and os.path.exists(args.lora_path):
        config_path = os.path.join(args.lora_path, "disentangle_config.json")
        if os.path.exists(config_path):
            try:
                import json
                with open(config_path, 'r') as f:
                    config = json.load(f)
                hyperbolic_dim = config.get("hyperbolic_dim", 1024)
                print(f"[Config] Auto-detected hyperbolic_dim={hyperbolic_dim} from {config_path}")
            except Exception as e:
                print(f"[Config] Failed to load config: {e}")
    
    if hyperbolic_dim is None:
        hyperbolic_dim = 1024  # Default to full
        print(f"[Config] Using default hyperbolic_dim={hyperbolic_dim}")

    project_text_to_tangent = not args.text_euclidean
    if args.disable_hyperbolic_head:
        hyperbolic_dim = 0
        project_text_to_tangent = False
        print("[Config] Hyperbolic hierarchy prior disabled: hyperbolic_dim=0, Euclidean text flow")

    model = GraphPretrainer(
        text_encoder=text_encoder,
        hidden=args.hidden,
        layers=args.layers,
        heads=args.heads,
        task_weights=task_weights,
        schema_cache_path=schema_cache_path,
        max_tokens=args.max_tokens,
        transformer_layers=args.transformer_layers,
        temporal_layers=args.temporal_layers,
        temporal_heads=args.temporal_heads,
        max_seq_len=args.max_window_size + 16,  # Allow buffer
        # Semantic-routed NSP head
        use_semantic_nsp=args.use_semantic_nsp,
        num_nsp_prototypes=args.num_nsp_prototypes,
        diversity_loss_weight=args.diversity_loss_weight,
        # Semantic-routed edge conv
        num_edge_prototypes=args.num_edge_prototypes,
        hyperbolic_dim=hyperbolic_dim,
        project_text_to_tangent=project_text_to_tangent,
        disable_semantic_routing=args.disable_semantic_routing,
        disable_moe=args.disable_moe,
    ).to(args.device)
    
    print(f"Task weights: NSP={args.weight_nsp}")
    if args.use_semantic_nsp:
        print(f"Semantic NSP: K={args.num_nsp_prototypes} prototypes, attention-style routing")
    print(f"Semantic Edge Conv: K={args.num_edge_prototypes} prototypes")
    if args.disable_semantic_routing:
        print("Routing: UNIFORM top-2 (semantic routing disabled)")
    if args.disable_moe:
        print("MoE: DISABLED (shared experts only)")
    print(f"Unified training: trajectories with L={args.min_window_size}-{args.max_window_size}")
    print(f"Curriculum: warmup={args.curriculum_warmup*100:.0f}%")
    
    # Optimizer (lazy init)
    opt = None
    resume_opt_state = None
    global_step = 0
    
    if args.resume_from and os.path.isfile(args.resume_from):
        ckpt = torch.load(args.resume_from, map_location=args.device)
        load_result = model.load_state_dict(ckpt.get("model", {}), strict=False)
        missing_keys = getattr(load_result, "missing_keys", [])
        unexpected_keys = getattr(load_result, "unexpected_keys", [])
        if missing_keys or unexpected_keys:
            print(
                "[WARN] Resumed with strict=False. "
                f"Missing keys: {len(missing_keys)}, Unexpected keys: {len(unexpected_keys)}"
            )
            if missing_keys:
                print(f"  Missing (first 5): {missing_keys[:5]}")
            if unexpected_keys:
                print(f"  Unexpected (first 5): {unexpected_keys[:5]}")
        resume_opt_state = ckpt.get("opt")
        global_step = int(ckpt.get("step", 0))
        sampler._step = global_step
        print(f"Resumed from step {global_step}")
    if args.inspect_only:
        setattr(model, "_collect_norm_stats", True)
    
    lr_start = args.lr
    lr_end = 1e-6
    lr_decay_start = 5000
    zero_fallback_stats = None

    def _compute_lr(step: int) -> float:
        if args.total_steps <= lr_decay_start or step < lr_decay_start:
            return lr_start
        denom = max(1, args.total_steps - lr_decay_start)
        progress = min(1.0, (step - lr_decay_start) / denom)
        return lr_start + (lr_end - lr_start) * progress

    def _set_lr(optimizer: torch.optim.Optimizer, step: int) -> float:
        lr = _compute_lr(step)
        for group in optimizer.param_groups:
            group["lr"] = lr
        return lr

    # Helper function to process a batch (unified trajectory mode)
    def process_batch(batch, device):
        """Process trajectory batch for unified Next State Prediction."""
        trajectory_data = [g.to(device) for g in batch['trajectory_data']]
        goal_texts = batch['goal_texts']
        step_ids = batch['step_ids'].to(device)
        
        # Get goal embeddings from cache (NO runtime BGE)
        goal_embs = []
        for gt in goal_texts:
            if gt in goal_cache:
                goal_embs.append(goal_cache[gt])
            else:
                print(f"  [WARN] Goal cache miss: '{gt[:50]}...' -> zero vector")
                if zero_fallback_stats is not None:
                    zero_fallback_stats["goal_cache_miss"] = zero_fallback_stats.get("goal_cache_miss", 0) + 1
                goal_embs.append(torch.zeros(1024))  # BGE-m3 dim
        goal_emb = torch.stack(goal_embs).to(device)
        
        losses, _ = model(
            trajectory_data=trajectory_data,
            goal_emb=goal_emb,
            step_ids=step_ids,
        )
        
        return losses

    def inspect_predictions(num_batches: int):
        nonlocal zero_fallback_stats
        model.eval()
        if args.inspect_zero_fallbacks:
            zero_fallback_stats = {}
            model._zero_fallback_stats = zero_fallback_stats
            model.encoder._zero_fallback_stats = zero_fallback_stats
        total = 0
        near_zero = 0
        near_one = 0
        all_probs = []
        inspect_iter = iter(train_dl)
        batches_seen = 0
        per_ntype_agg = {}

        with torch.no_grad():
            while batches_seen < num_batches:
                try:
                    batch = next(inspect_iter)
                except StopIteration:
                    inspect_iter = iter(train_dl)
                    batch = next(inspect_iter)

                if batch is None:
                    continue

                _ = process_batch(batch, args.device)
                debug_stats = getattr(model, "_last_nsp_stats", None)
                if not debug_stats or debug_stats.get("sample_logits") is None:
                    print(f"[INSPECT] batch={batches_seen} no NSP candidates")
                    batches_seen += 1
                    continue

                sample_logits = debug_stats["sample_logits"].detach().cpu()
                sample_target = debug_stats.get("sample_target")
                if sample_target is not None:
                    sample_target = sample_target.detach().cpu()

                probs = torch.sigmoid(sample_logits)
                total += probs.numel()
                near_zero += int((probs < 0.01).sum().item())
                near_one += int((probs > 0.99).sum().item())
                all_probs.append(probs)

                sample_ntype = debug_stats.get("sample_ntype", "")
                sample_t = debug_stats.get("sample_t", -1)
                norm_stats = getattr(model, "_last_norm_stats", None)
                if norm_stats:
                    graph_stats = norm_stats.get("graph_seq", {})
                    refined_stats = norm_stats.get("refined_seq", {})
                    print(
                        f"[INSPECT][norm] graph_seq min={graph_stats.get('min', 0):.4f} "
                        f"max={graph_stats.get('max', 0):.4f} mean={graph_stats.get('mean', 0):.4f} "
                        f"near_boundary_ratio={graph_stats.get('near_boundary_ratio', 0):.2f}"
                    )
                    print(
                        f"[INSPECT][norm] refined_seq min={refined_stats.get('min', 0):.4f} "
                        f"max={refined_stats.get('max', 0):.4f} mean={refined_stats.get('mean', 0):.4f} "
                        f"near_boundary_ratio={refined_stats.get('near_boundary_ratio', 0):.2f}"
                    )
                print(
                    f"[INSPECT] batch={batches_seen} ntype={sample_ntype} t={sample_t} "
                    f"logits={sample_logits.tolist()} probs={probs.tolist()} "
                    f"target={(sample_target.tolist() if sample_target is not None else None)}"
                )
                per_ntype = debug_stats.get("per_ntype")
                if per_ntype:
                    print("[INSPECT][per-ntype]")
                    for ntype, stats in sorted(per_ntype.items()):
                        count = stats.get("count", 0.0)
                        if count <= 0:
                            continue
                        pos = stats.get("pos", 0.0)
                        neg = stats.get("neg", 0.0)
                        logit_mean = stats.get("logit_sum", 0.0) / count
                        prob_mean = stats.get("prob_sum", 0.0) / count
                        pos_ratio = pos / count
                        print(
                            f"  - {ntype}: count={count:.0f} pos_ratio={pos_ratio:.2f} "
                            f"logit_mean={logit_mean:.3f} prob_mean={prob_mean:.3f}"
                        )
                        agg = per_ntype_agg.get(ntype)
                        if agg is None:
                            agg = {"pos": 0.0, "neg": 0.0, "count": 0.0, "logit_sum": 0.0, "prob_sum": 0.0}
                            per_ntype_agg[ntype] = agg
                        agg["pos"] += pos
                        agg["neg"] += neg
                        agg["count"] += count
                        agg["logit_sum"] += stats.get("logit_sum", 0.0)
                        agg["prob_sum"] += stats.get("prob_sum", 0.0)
                batches_seen += 1

        if total == 0:
            print("[INSPECT] No NSP predictions found in inspected batches")
            return

        all_probs_tensor = torch.cat(all_probs, dim=0)
        min_prob = all_probs_tensor.min().item()
        max_prob = all_probs_tensor.max().item()
        mean_prob = all_probs_tensor.mean().item()
        zero_ratio = near_zero / total
        one_ratio = near_one / total
        print(
            f"[INSPECT] prob_stats: min={min_prob:.4f} max={max_prob:.4f} mean={mean_prob:.4f} "
            f"near_zero_ratio={zero_ratio:.2f} near_one_ratio={one_ratio:.2f} total={total}"
        )
        if per_ntype_agg:
            print("[INSPECT][per-ntype-agg]")
            for ntype, stats in sorted(per_ntype_agg.items()):
                count = stats.get("count", 0.0)
                if count <= 0:
                    continue
                pos = stats.get("pos", 0.0)
                logit_mean = stats.get("logit_sum", 0.0) / count
                prob_mean = stats.get("prob_sum", 0.0) / count
                pos_ratio = pos / count
                print(
                    f"  - {ntype}: count={count:.0f} pos_ratio={pos_ratio:.2f} "
                    f"logit_mean={logit_mean:.3f} prob_mean={prob_mean:.3f}"
                )
        if zero_ratio >= 0.99:
            print("[INSPECT][WARN] Predictions collapsed near 0 for inspected samples")
        if one_ratio >= 0.99:
            print("[INSPECT][WARN] Predictions collapsed near 1 for inspected samples")

        if args.inspect_zero_fallbacks:
            if not zero_fallback_stats:
                print("[ZERO_FALLBACK] No zero-vector fallbacks recorded.")
            else:
                total_fallbacks = sum(zero_fallback_stats.values())
                print("[ZERO_FALLBACK] Summary (zero-vector counts):")
                for key in sorted(zero_fallback_stats.keys()):
                    print(f"  - {key}: {zero_fallback_stats[key]}")
                print(f"[ZERO_FALLBACK] total={total_fallbacks}")

    if args.inspect_only:
        inspect_predictions(args.inspect_batches)
        return
    
    # DISABLED: Validation removed to save RAM
    # Initial validation skipped
    
    # Training loop
    data_iter = iter(train_dl)
    accum_losses = []  # Track losses for gradient accumulation logging

    def rescale_boundary_grads():
        eps = 1e-6
        near_threshold = 0.85
        for p in model.parameters():
            if p.grad is None or not p.requires_grad:
                continue
            param_norm = p.data.norm().item()
            if near_threshold <= param_norm < 1.0:
                scale = 1.0 / (1.0 - param_norm * param_norm + eps)
                p.grad.mul_(scale)
    
    while global_step < args.total_steps:
        try:
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(train_dl)
            batch = next(data_iter)

        # Skip None batches (from collate when trajectories are too short)
        if batch is None:
            continue

        collect_norm = (global_step + 1) % args.log_interval == 0
        setattr(model, "_collect_norm_stats", collect_norm)

        # Forward (handles both modes)
        losses = process_batch(batch, args.device)

        # Debug: inspect suspiciously low-loss batches
        total_loss_val = losses['total'].item()
        if total_loss_val < 0.01:
            debug_stats = getattr(model, "_last_nsp_stats", None)
            step_for_log = global_step + 1
            if debug_stats is not None:
                pos = debug_stats.get("pos", 0)
                neg = debug_stats.get("neg", 0)
                cand = debug_stats.get("cand", 0)
                print(f"[DEBUG][step {step_for_log}] suspicious low loss: {total_loss_val:.6f}, "
                      f"pos={pos}, neg={neg}, cand={cand}")
                sample_logits = debug_stats.get("sample_logits")
                sample_target = debug_stats.get("sample_target")
                if sample_logits is not None and sample_target is not None:
                    ntype = debug_stats.get("sample_ntype", "")
                    t = debug_stats.get("sample_t", -1)
                    logits_list = [f"{v:.3f}" for v in sample_logits.tolist()]
                    target_list = [str(int(v)) for v in sample_target.tolist()]
                    print(f"  sample ntype={ntype} t={t}, "
                          f"logits=[{', '.join(logits_list)}], "
                          f"target=[{', '.join(target_list)}]")

        # Lazy optimizer init
        if opt is None:
            trainable = [p for p in model.parameters() if p.requires_grad]
            print(f"Trainable params: {sum(p.numel() for p in trainable):,}")
            opt = torch.optim.AdamW(trainable, lr=lr_start)
            if resume_opt_state:
                try:
                    opt.load_state_dict(resume_opt_state)
                except Exception as exc:
                    print(f"[WARN] Failed to load optimizer state: {exc}. Continuing without it.")
            current_lr = _set_lr(opt, global_step)
            print(
                f"LR schedule: start={lr_start:.2e} decay_start={lr_decay_start} "
                f"end={lr_end:.2e} total={args.total_steps} (current={current_lr:.2e})"
            )

        # Backward with gradient accumulation
        # Scale loss by accumulation steps to maintain correct gradient magnitude
        scaled_loss = losses['total'] / args.grad_accumulation
        scaled_loss.backward()
        accum_losses.append(losses['total'].item())

        # Only step optimizer every grad_accumulation steps
        accum_step = (global_step + 1) % args.grad_accumulation
        if accum_step == 0:
            rescale_boundary_grads()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            accum_losses = []  # Reset after optimizer step

        # Update curriculum
        global_step += 1
        sampler.step()
        if opt is not None:
            _set_lr(opt, global_step)

        # Logging
        if global_step % args.log_interval == 0:
            # Write metrics to TensorBoard
            writer.add_scalar("train/total", losses['total'].item(), global_step)

            # Aggregate NSP losses across timesteps and relation types
            nsp_losses = [v.item() for k, v in losses.items() if k.startswith('NSP/')]
            if nsp_losses:
                writer.add_scalar("train/NSP", sum(nsp_losses) / len(nsp_losses), global_step)

            # NSP baseline diagnostics: per-ntype label entropy H(p)
            nsp_stats = getattr(model, "_last_nsp_stats", None)
            if nsp_stats and nsp_stats.get("per_ntype"):
                per_ntype = nsp_stats["per_ntype"]
                eps = 1e-6
                baseline_weighted = 0.0
                baseline_count = 0.0
                for ntype, stat in per_ntype.items():
                    count = float(stat.get("count", 0.0))
                    if count <= 0:
                        continue
                    pos = float(stat.get("pos", 0.0))
                    p = pos / count
                    p_clamped = min(max(p, eps), 1.0 - eps)
                    baseline = -(p_clamped * math.log(p_clamped) + (1.0 - p_clamped) * math.log(1.0 - p_clamped))
                    writer.add_scalar(f"nsp_baseline/{ntype}", baseline, global_step)
                    writer.add_scalar(f"nsp_pos_ratio/{ntype}", p, global_step)
                    baseline_weighted += baseline * count
                    baseline_count += count
                if baseline_count > 0:
                    writer.add_scalar("train/NSP_baseline", baseline_weighted / baseline_count, global_step)

            # MoE load balancing losses
            if 'load_balance_encoder' in losses:
                writer.add_scalar("moe/lb_loss_encoder", losses['load_balance_encoder'].item(), global_step)
            if 'load_balance_nsp' in losses:
                writer.add_scalar("moe/lb_loss_nsp", losses['load_balance_nsp'].item(), global_step)

            # Hyperbolic norm diagnostics (only computed on logging steps)
            norm_stats = getattr(model, "_last_norm_stats", None)
            if norm_stats:
                graph_stats = norm_stats.get("graph_seq", {})
                refined_stats = norm_stats.get("refined_seq", {})
                writer.add_scalar("hyperbolic/graph_norm_mean", graph_stats.get("mean", 0.0), global_step)
                writer.add_scalar("hyperbolic/graph_norm_max", graph_stats.get("max", 0.0), global_step)
                writer.add_scalar(
                    "hyperbolic/graph_norm_near_boundary",
                    graph_stats.get("near_boundary_ratio", 0.0),
                    global_step,
                )
                writer.add_scalar("hyperbolic/refined_norm_mean", refined_stats.get("mean", 0.0), global_step)
                writer.add_scalar("hyperbolic/refined_norm_max", refined_stats.get("max", 0.0), global_step)
                writer.add_scalar(
                    "hyperbolic/refined_norm_near_boundary",
                    refined_stats.get("near_boundary_ratio", 0.0),
                    global_step,
                )

            # MoE expert usage diversity metrics (for monitoring routing collapse)
            try:
                # Encoder expert diversity
                encoder_metrics = model.encoder.get_expert_diversity_metrics()
                writer.add_scalar("moe/encoder_expert_cv", encoder_metrics['cv'], global_step)
                writer.add_scalar("moe/encoder_expert_std", encoder_metrics['std'], global_step)
                writer.add_scalar("moe/encoder_expert_max_min_ratio", encoder_metrics['max_min_ratio'], global_step)

                # NSP head expert diversity (if using semantic NSP)
                if hasattr(model, 'semantic_nsp_head') and model.semantic_nsp_head is not None:
                    nsp_metrics = model.semantic_nsp_head.get_expert_diversity_metrics()
                    writer.add_scalar("moe/nsp_expert_cv", nsp_metrics['cv'], global_step)
                    writer.add_scalar("moe/nsp_expert_std", nsp_metrics['std'], global_step)
                    writer.add_scalar("moe/nsp_expert_max_min_ratio", nsp_metrics['max_min_ratio'], global_step)
            except Exception:
                # Metrics collection should not break training
                pass

            # Curriculum metrics
            writer.add_scalar("curriculum/progress", train_ds.curriculum_progress, global_step)
            writer.add_scalar("curriculum/window_size", train_ds._get_window_size_for_curriculum(), global_step)

            # Console output
            nsp_avg = sum(nsp_losses) / len(nsp_losses) if nsp_losses else 0.0
            nsp_baseline = None
            if nsp_stats and nsp_stats.get("per_ntype") and baseline_count > 0:
                nsp_baseline = baseline_weighted / baseline_count
            baseline_msg = f" NSP_base={nsp_baseline:.3f}" if nsp_baseline is not None else ""
            print(f"[{global_step}/{args.total_steps}] loss={losses['total'].item():.4f} "
                  f"NSP={nsp_avg:.3f}{baseline_msg} cur={train_ds.curriculum_progress*100:.0f}% "
                  f"win={train_ds._get_window_size_for_curriculum()}")

        # Save
        if global_step % args.save_interval == 0:
            # Log final expert diversity metrics before checkpoint
            try:
                encoder_metrics = model.encoder.get_expert_diversity_metrics()
                print(f"  [MoE Stats] Encoder - CV: {encoder_metrics['cv']:.3f}, "
                      f"Max/Min: {encoder_metrics['max_min_ratio']:.2f}")
                if hasattr(model, 'semantic_nsp_head') and model.semantic_nsp_head is not None:
                    nsp_metrics = model.semantic_nsp_head.get_expert_diversity_metrics()
                    print(f"  [MoE Stats] NSP - CV: {nsp_metrics['cv']:.3f}, "
                          f"Max/Min: {nsp_metrics['max_min_ratio']:.2f}")
            except Exception:
                pass

            ckpt_path = os.path.join(args.save_dir, f"step-{global_step:07d}.pt")
            torch.save({
                "step": global_step,
                "model": model.state_dict(),
                "opt": opt.state_dict(),
                "config": {
                    "hidden": args.hidden,
                    "layers": args.layers,
                    "heads": args.heads,
                    "transformer_layers": args.transformer_layers,
                    "temporal_layers": args.temporal_layers,
                    "temporal_heads": args.temporal_heads,
                    "max_seq_len": args.max_window_size + 16,
                    "use_semantic_nsp": args.use_semantic_nsp,
                    "num_nsp_prototypes": args.num_nsp_prototypes,
                    "num_edge_prototypes": args.num_edge_prototypes,
                    "schema_cache_path": schema_cache_path,
                    "project_text_to_tangent": project_text_to_tangent,
                    "hyperbolic_dim": hyperbolic_dim,
                    "disable_semantic_routing": args.disable_semantic_routing,
                    "disable_moe": args.disable_moe,
                    "disable_hyperbolic_head": args.disable_hyperbolic_head,
                    "lora_path": args.lora_path,
                },
                "encoder_config": {
                    "text_model": args.text_model,
                    "lora_path": args.lora_path,
                    "project_text_to_tangent": project_text_to_tangent,
                    "hyperbolic_dim": hyperbolic_dim,
                    "disable_semantic_routing": args.disable_semantic_routing,
                    "disable_moe": args.disable_moe,
                    "disable_hyperbolic_head": args.disable_hyperbolic_head,
                },
            }, ckpt_path)
            print(f"Saved: {ckpt_path}")

    # Final save (include encoder config for experiment tracking)
    ckpt_path = os.path.join(args.save_dir, f"final-step-{global_step:07d}.pt")
    torch.save({
        "step": global_step,
        "model": model.state_dict(),
        "opt": opt.state_dict(),
        "config": {
            "hidden": args.hidden,
            "layers": args.layers,
            "heads": args.heads,
            "transformer_layers": args.transformer_layers,
            "temporal_layers": args.temporal_layers,
            "temporal_heads": args.temporal_heads,
            "max_seq_len": args.max_window_size + 16,
            "use_semantic_nsp": args.use_semantic_nsp,
            "num_nsp_prototypes": args.num_nsp_prototypes,
            "num_edge_prototypes": args.num_edge_prototypes,
            "schema_cache_path": schema_cache_path,
            "project_text_to_tangent": project_text_to_tangent,
            "hyperbolic_dim": hyperbolic_dim,
            "disable_semantic_routing": args.disable_semantic_routing,
            "disable_moe": args.disable_moe,
            "disable_hyperbolic_head": args.disable_hyperbolic_head,
            "lora_path": args.lora_path,
        },
        "encoder_config": {
            "text_model": args.text_model,
            "lora_path": args.lora_path,
            "project_text_to_tangent": project_text_to_tangent,
            "hyperbolic_dim": hyperbolic_dim,
            "disable_semantic_routing": args.disable_semantic_routing,
            "disable_moe": args.disable_moe,
            "disable_hyperbolic_head": args.disable_hyperbolic_head,
        },
    }, ckpt_path)
    writer.close()
    print(f"Training complete: {ckpt_path}")


if __name__ == "__main__":
    main()
