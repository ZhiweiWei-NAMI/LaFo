#!/usr/bin/env python3
"""
Training script for GPT-2 based planner on NSP task.

Usage:
    python scripts/train_gpt2_planner.py --data data/trace_pretrain --steps 5000

This provides a fair comparison of pre-trained LLM (GPT-2) with graph-based methods.
"""

import argparse
import json
import logging
import os
import sys
from datetime import datetime
from typing import Dict

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pretrain.baselines.gpt2_planner import GPT2PlannerSimple, compute_gpt2_loss
from pretrain.datasets.curriculum_dataset import CurriculumTransitionDataset

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
_log = logging.getLogger(__name__)


def train_gpt2_planner(
    data_path: str,
    output_dir: str,
    model_name: str = "gpt2",
    hidden_dim: int = 256,
    total_steps: int = 5000,
    lr: float = 1e-4,
    log_interval: int = 50,
    eval_interval: int = 500,
    device: str = "cuda:0",
    freeze_backbone: bool = True,
    seed: int = 42,
) -> Dict:
    """Train GPT-2 planner on NSP task."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    os.makedirs(output_dir, exist_ok=True)
    
    _log.info(f"Training GPT-2 Planner for NSP")
    _log.info(f"  Model: {model_name}")
    _log.info(f"  Data: {data_path}")
    _log.info(f"  Steps: {total_steps}")
    _log.info(f"  Freeze backbone: {freeze_backbone}")
    
    # Create model
    model = GPT2PlannerSimple(
        model_name=model_name,
        hidden_dim=hidden_dim,
        freeze_backbone=freeze_backbone,
    ).to(device)
    
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    _log.info(f"  Parameters: {trainable:,} trainable / {total:,} total")
    
    optimizer = AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr,
        weight_decay=1e-5,
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=lr * 0.01)
    criterion = nn.BCEWithLogitsLoss()
    
    # Dataset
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
    
    # Training
    model.train()
    running_loss = 0.0
    running_count = 0
    step = 0
    results = {'train_losses': [], 'eval_results': []}
    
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
                loss, n_cand = compute_gpt2_loss(model, graph.to(device), criterion)
                if n_cand > 0 and loss.requires_grad:
                    batch_loss = batch_loss + loss
                    batch_count += 1
            except Exception as e:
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
                _log.info(f"Step {step}/{total_steps} | Loss: {avg_loss:.4f}")
                results['train_losses'].append({'step': step, 'loss': avg_loss})
                running_loss = 0.0
                running_count = 0
            
            if step % eval_interval == 0:
                eval_result = evaluate_model(model, data_path, device, max_samples=100)
                results['eval_results'].append({'step': step, **eval_result})
                _log.info(f"Eval: Loss={eval_result['loss']:.4f}, Acc={eval_result['accuracy']:.4f}")
                model.train()
    
    # Save
    checkpoint_path = os.path.join(output_dir, "final.pt")
    torch.save({
        'model_state_dict': model.state_dict(),
        'config': {'model_name': model_name, 'hidden_dim': hidden_dim},
        'step': step,
    }, checkpoint_path)
    _log.info(f"Model saved to {checkpoint_path}")
    
    # Final eval
    final_eval = evaluate_model(model, data_path, device, max_samples=300)
    results['final_eval'] = final_eval
    _log.info(f"Final: Loss={final_eval['loss']:.4f}, Acc={final_eval['accuracy']:.4f}")
    
    with open(os.path.join(output_dir, "results.json"), 'w') as f:
        json.dump(results, f, indent=2)
    
    return results


def evaluate_model(model, data_path, device, max_samples=200):
    """Evaluate on validation set."""
    model.eval()
    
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
    
    losses = []
    correct, total = 0, 0
    criterion = nn.BCEWithLogitsLoss()
    
    with torch.no_grad():
        for i, sample in enumerate(val_dataset):
            if i >= max_samples:
                break
            
            graphs = sample.get('trajectory_data', sample.get('graphs', []))
            for graph in graphs:
                try:
                    loss, n = compute_gpt2_loss(model, graph.to(device), criterion)
                    if n > 0:
                        losses.append(loss.item())
                    
                    # Accuracy
                    outputs = model(graph.to(device))
                    for ntype, logits in outputs.items():
                        if 'y_exist' in graph[ntype]:
                            targets = graph[ntype]['y_exist'].float().to(device)
                            preds = (torch.sigmoid(logits) > 0.5).float()
                            correct += (preds == targets).sum().item()
                            total += targets.numel()
                except:
                    continue
    
    return {
        'loss': np.mean(losses) if losses else 0.693,
        'accuracy': correct / total if total > 0 else 0.5,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default="data/trace_pretrain")
    parser.add_argument("--output", type=str, default="results/gpt2_planner")
    parser.add_argument("--model", type=str, default="gpt2", 
                       help="gpt2, gpt2-medium, gpt2-large")
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--unfreeze", action="store_true", 
                       help="Fine-tune GPT-2 backbone")
    args = parser.parse_args()
    
    train_gpt2_planner(
        data_path=args.data,
        output_dir=args.output,
        model_name=args.model,
        hidden_dim=args.hidden_dim,
        total_steps=args.steps,
        lr=args.lr,
        device=args.device,
        freeze_backbone=not args.unfreeze,
    )


if __name__ == "__main__":
    main()
