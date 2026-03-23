#!/usr/bin/env python3
"""
Training script for STRIPS-HGN adapted for NSP task.

Usage:
    python scripts/train_strips_hgn.py --data data/trace_pretrain --steps 10000

This script trains the STRIPS-HGN baseline on the same NSP task as PlanGFM
for fair comparison.
"""

import argparse
import json
import logging
import os
import sys
from collections import defaultdict
from datetime import datetime
from typing import Dict

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pretrain.baselines.strips_hgn_nsp import (
    STRIPSHGNforNSP,
    compute_nsp_loss,
    compute_accuracy,
)
from pretrain.datasets.curriculum_dataset import CurriculumTransitionDataset

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
_log = logging.getLogger(__name__)


def train_strips_hgn(
    data_path: str,
    output_dir: str,
    hidden_dim: int = 128,
    num_message_passing_steps: int = 5,
    total_steps: int = 10000,
    lr: float = 1e-4,
    weight_decay: float = 1e-5,
    log_interval: int = 100,
    eval_interval: int = 1000,
    device: str = "cuda:0",
    seed: int = 42,
) -> Dict:
    """
    Train STRIPS-HGN on NSP task.
    
    Args:
        data_path: Path to trace data directory
        output_dir: Directory to save checkpoints
        hidden_dim: Hidden dimension for the model
        num_message_passing_steps: Number of message passing iterations
        total_steps: Total training steps
        lr: Learning rate
        weight_decay: Weight decay for AdamW
        log_interval: Steps between logging
        eval_interval: Steps between evaluation
        device: Device to train on
        seed: Random seed
        
    Returns:
        Dict with training results
    """
    # Set seed
    torch.manual_seed(seed)
    np.random.seed(seed)
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    _log.info(f"Training STRIPS-HGN for NSP")
    _log.info(f"  Data: {data_path}")
    _log.info(f"  Output: {output_dir}")
    _log.info(f"  Hidden dim: {hidden_dim}")
    _log.info(f"  Message passing steps: {num_message_passing_steps}")
    _log.info(f"  Total steps: {total_steps}")
    _log.info(f"  Device: {device}")
    
    # Create model
    model = STRIPSHGNforNSP(
        hidden_dim=hidden_dim,
        num_message_passing_steps=num_message_passing_steps,
        node_feature_dim=64,
        edge_feature_dim=64,
        receiver_k=4,
        sender_k=4,
    ).to(device)
    
    num_params = sum(p.numel() for p in model.parameters())
    _log.info(f"Model parameters: {num_params:,}")
    
    # Optimizer and scheduler
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=lr * 0.01)
    
    # Loss function
    criterion = nn.BCEWithLogitsLoss()
    
    # Create dataset
    _log.info("Loading dataset...")
    train_dataset = CurriculumTransitionDataset(
        data_path=data_path,
        total_steps=total_steps,
        mask_ratio=0.0,
        curriculum_warmup=0.0,
        split='train',
        val_ratio=0.2,
        min_window_size=2,
        max_window_size=4,
    )
    
    # Training loop
    model.train()
    running_loss = 0.0
    running_count = 0
    step = 0
    
    results = {
        'train_losses': [],
        'eval_results': [],
        'config': {
            'hidden_dim': hidden_dim,
            'num_message_passing_steps': num_message_passing_steps,
            'total_steps': total_steps,
            'lr': lr,
        }
    }
    
    _log.info("Starting training...")
    
    for sample in train_dataset:
        if step >= total_steps:
            break
        
        graphs = sample.get('trajectory_data', sample.get('graphs', []))
        if not graphs:
            continue
        
        batch_loss = 0.0
        batch_count = 0
        
        for graph in graphs:
            try:
                graph = graph.to(device)
                loss, n_cand = compute_nsp_loss(model, graph, criterion)
                
                if n_cand > 0:
                    batch_loss = batch_loss + loss
                    batch_count += 1
            except Exception as e:
                _log.warning(f"Error processing graph: {e}")
                continue
        
        if batch_count > 0:
            batch_loss = batch_loss / batch_count
            
            optimizer.zero_grad()
            batch_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            
            running_loss += batch_loss.item()
            running_count += 1
            step += 1
            
            if step % log_interval == 0:
                avg_loss = running_loss / running_count
                current_lr = scheduler.get_last_lr()[0]
                _log.info(f"Step {step}/{total_steps} | Loss: {avg_loss:.4f} | LR: {current_lr:.2e}")
                results['train_losses'].append({'step': step, 'loss': avg_loss})
                running_loss = 0.0
                running_count = 0
            
            if step % eval_interval == 0:
                eval_result = evaluate_model(model, data_path, device, max_samples=200)
                results['eval_results'].append({'step': step, **eval_result})
                _log.info(f"Eval @ step {step}: Loss={eval_result['loss']:.4f}, Acc={eval_result['accuracy']:.4f}")
                model.train()
    
    # Save final model
    checkpoint_path = os.path.join(output_dir, "final.pt")
    torch.save({
        'model_state_dict': model.state_dict(),
        'config': results['config'],
        'step': step,
    }, checkpoint_path)
    _log.info(f"Model saved to {checkpoint_path}")
    
    # Save results
    results_path = os.path.join(output_dir, "training_results.json")
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    _log.info(f"Results saved to {results_path}")
    
    # Final evaluation
    _log.info("Running final evaluation...")
    final_eval = evaluate_model(model, data_path, device, max_samples=500)
    results['final_eval'] = final_eval
    _log.info(f"Final: Loss={final_eval['loss']:.4f}, Acc={final_eval['accuracy']:.4f}")
    
    return results


def evaluate_model(
    model: STRIPSHGNforNSP,
    data_path: str,
    device: str,
    max_samples: int = 500,
) -> Dict:
    """Evaluate model on validation set."""
    model.eval()
    
    # Load validation data
    val_dataset = CurriculumTransitionDataset(
        data_path=data_path,
        total_steps=max_samples,
        mask_ratio=0.0,
        curriculum_warmup=0.0,
        split='val',
        val_ratio=0.2,
        min_window_size=2,
        max_window_size=2,
    )
    
    all_losses = []
    total_correct = 0
    total_count = 0
    
    criterion = nn.BCEWithLogitsLoss()
    
    sample_count = 0
    with torch.no_grad():
        for sample in val_dataset:
            if sample_count >= max_samples:
                break
            
            graphs = sample.get('trajectory_data', sample.get('graphs', []))
            if not graphs:
                continue
            
            for graph in graphs:
                try:
                    graph = graph.to(device)
                    loss, n_cand = compute_nsp_loss(model, graph, criterion)
                    if n_cand > 0:
                        all_losses.append(loss.item())
                    
                    correct, total = compute_accuracy(model, graph)
                    total_correct += correct
                    total_count += total
                except Exception as e:
                    continue
            
            sample_count += 1
    
    avg_loss = np.mean(all_losses) if all_losses else 0.693
    accuracy = total_correct / total_count if total_count > 0 else 0.5
    
    return {
        'loss': avg_loss,
        'accuracy': accuracy,
        'num_samples': sample_count,
    }


def evaluate_per_domain(
    model: STRIPSHGNforNSP,
    data_path: str,
    device: str,
    max_samples_per_domain: int = 100,
) -> Dict:
    """Evaluate model per domain."""
    model.eval()
    
    domains = [d for d in os.listdir(data_path) 
               if os.path.isdir(os.path.join(data_path, d))]
    
    per_domain_results = {}
    criterion = nn.BCEWithLogitsLoss()
    
    for domain in domains:
        domain_path = os.path.join(data_path, domain, "samples.jsonl")
        if not os.path.exists(domain_path):
            continue
        
        try:
            val_dataset = CurriculumTransitionDataset(
                data_path=domain_path,
                total_steps=max_samples_per_domain,
                mask_ratio=0.0,
                curriculum_warmup=0.0,
                split='val',
                val_ratio=0.2,
                min_window_size=2,
                max_window_size=2,
            )
        except Exception as e:
            _log.warning(f"Skipping domain {domain}: {e}")
            continue
        
        domain_losses = []
        domain_correct = 0
        domain_total = 0
        
        sample_count = 0
        with torch.no_grad():
            for sample in val_dataset:
                if sample_count >= max_samples_per_domain:
                    break
                
                graphs = sample.get('trajectory_data', sample.get('graphs', []))
                for graph in graphs:
                    try:
                        graph = graph.to(device)
                        loss, n_cand = compute_nsp_loss(model, graph, criterion)
                        if n_cand > 0:
                            domain_losses.append(loss.item())
                        
                        correct, total = compute_accuracy(model, graph)
                        domain_correct += correct
                        domain_total += total
                    except:
                        continue
                
                sample_count += 1
        
        if domain_losses:
            per_domain_results[domain] = {
                'loss': np.mean(domain_losses),
                'accuracy': domain_correct / domain_total if domain_total > 0 else 0.5,
                'samples': domain_total,
            }
            _log.info(f"  {domain}: Loss={per_domain_results[domain]['loss']:.4f}, "
                     f"Acc={per_domain_results[domain]['accuracy']:.4f}")
    
    # Compute overall metrics
    all_losses = [r['loss'] for r in per_domain_results.values()]
    all_accs = [r['accuracy'] for r in per_domain_results.values()]
    
    overall = {
        'avg_loss': np.mean(all_losses) if all_losses else 0.693,
        'avg_accuracy': np.mean(all_accs) if all_accs else 0.5,
        'per_domain': per_domain_results,
    }
    
    return overall


def main():
    parser = argparse.ArgumentParser(description="Train STRIPS-HGN for NSP")
    parser.add_argument("--data", type=str, default="data/trace_pretrain",
                       help="Path to trace data")
    parser.add_argument("--output", type=str, default="results/strips_hgn",
                       help="Output directory")
    parser.add_argument("--hidden-dim", type=int, default=128,
                       help="Hidden dimension")
    parser.add_argument("--mp-steps", type=int, default=5,
                       help="Message passing steps")
    parser.add_argument("--steps", type=int, default=10000,
                       help="Total training steps")
    parser.add_argument("--lr", type=float, default=1e-4,
                       help="Learning rate")
    parser.add_argument("--device", type=str, default="cuda:0",
                       help="Device")
    parser.add_argument("--seed", type=int, default=42,
                       help="Random seed")
    parser.add_argument("--eval-only", action="store_true",
                       help="Only run evaluation on existing checkpoint")
    parser.add_argument("--checkpoint", type=str, default=None,
                       help="Path to checkpoint for evaluation")
    args = parser.parse_args()
    
    if args.eval_only:
        if args.checkpoint is None:
            args.checkpoint = os.path.join(args.output, "final.pt")
            legacy_path = os.path.join(args.output, "strips_hgn_nsp.pt")
            if not os.path.exists(args.checkpoint) and os.path.exists(legacy_path):
                args.checkpoint = legacy_path
        
        if not os.path.exists(args.checkpoint):
            _log.error(f"Checkpoint not found: {args.checkpoint}")
            return
        
        # Load model
        checkpoint = torch.load(args.checkpoint, map_location=args.device)
        config = checkpoint.get('config', {})
        
        model = STRIPSHGNforNSP(
            hidden_dim=config.get('hidden_dim', 128),
            num_message_passing_steps=config.get('num_message_passing_steps', 5),
        ).to(args.device)
        model.load_state_dict(checkpoint['model_state_dict'])
        
        _log.info("Running per-domain evaluation...")
        results = evaluate_per_domain(model, args.data, args.device)
        _log.info(f"Overall: Loss={results['avg_loss']:.4f}, Acc={results['avg_accuracy']:.4f}")
        
        # Save results
        os.makedirs(args.output, exist_ok=True)
        with open(os.path.join(args.output, "eval_results.json"), 'w') as f:
            json.dump(results, f, indent=2)
    else:
        train_strips_hgn(
            data_path=args.data,
            output_dir=args.output,
            hidden_dim=args.hidden_dim,
            num_message_passing_steps=args.mp_steps,
            total_steps=args.steps,
            lr=args.lr,
            device=args.device,
            seed=args.seed,
        )


if __name__ == "__main__":
    main()
