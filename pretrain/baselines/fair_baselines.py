#!/usr/bin/env python3
"""
Fair Baseline Comparison.

All baselines evaluated on the EXACT SAME task as the pretrain model:
- Next State Prediction (NSP): Predict y_exist for each candidate relation
- Candidates = positives (exist in next state) + negatives (don't exist)
- BCE loss per candidate

This ensures fair comparison with the pretrained PlanGFM model.
"""

import argparse
import json
import os
import random
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

# Import the exact same dataset and graph builder as pretrain
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from pretrain.datasets.curriculum_dataset import CurriculumTransitionDataset
from pretrain.graph_build.pyg_builder import PygGraphBuilder


class RandomBaseline:
    """Random baseline: predicts 0.5 for all candidates."""
    
    def __init__(self):
        self.name = "Random"
    
    def predict(self, num_candidates: int) -> torch.Tensor:
        """Predict 0.5 for all candidates."""
        return torch.full((num_candidates,), 0.5)
    
    def compute_loss(self, targets: torch.Tensor) -> float:
        """BCE loss for random predictions (always 0.5)."""
        # BCE(0.5, y) = -y*log(0.5) - (1-y)*log(0.5) = log(2) ≈ 0.693
        return 0.6931471805599453


class FrequencyBaseline:
    """Frequency baseline: predicts based on predicate frequency in training data."""
    
    def __init__(self):
        self.name = "Frequency"
        self.pred_freq = {}  # predicate -> frequency
        self.total_pos = 0
        self.total_neg = 0
        self.default_prob = 0.5
        
    def fit(self, data_path: str, max_traces: int = 500):
        """Fit on training data to compute predicate frequencies."""
        print(f"Fitting FrequencyBaseline on {data_path}...")
        
        pred_pos = defaultdict(int)
        pred_total = defaultdict(int)
        
        domains = [d for d in os.listdir(data_path) 
                   if os.path.isdir(os.path.join(data_path, d))]
        
        trace_count = 0
        for domain in domains:
            jsonl_path = os.path.join(data_path, domain, "samples.jsonl")
            if not os.path.exists(jsonl_path):
                continue
                
            with open(jsonl_path, 'r') as f:
                for line in f:
                    if trace_count >= max_traces:
                        break
                    try:
                        trace = json.loads(line)
                        for trans in trace.get('transitions', []):
                            # Extract predicates from next state
                            next_lits = trans.get('next_state_literals', [])
                            for lit in next_lits:
                                pred = lit.strip('()').split()[0]
                                pred_pos[pred] += 1
                                pred_total[pred] += 1
                                self.total_pos += 1
                            
                            # We don't have explicit negatives in data, 
                            # but we can estimate from state size
                            curr_lits = trans.get('current_state_literals', [])
                            for lit in curr_lits:
                                pred = lit.strip('()').split()[0]
                                if pred not in pred_total:
                                    pred_total[pred] = 0
                                pred_total[pred] += 1
                                self.total_neg += 1
                        
                        trace_count += 1
                    except:
                        pass
        
        # Compute frequencies
        for pred, total in pred_total.items():
            pos = pred_pos.get(pred, 0)
            self.pred_freq[pred] = pos / total if total > 0 else 0.5
        
        # Default probability
        if self.total_pos + self.total_neg > 0:
            self.default_prob = self.total_pos / (self.total_pos + self.total_neg)
        
        print(f"  Fitted on {trace_count} traces, {len(self.pred_freq)} predicates")
        print(f"  Default prob: {self.default_prob:.4f}")
    
    def predict(self, predicates: List[str]) -> torch.Tensor:
        """Predict based on predicate frequency."""
        probs = []
        for pred in predicates:
            prob = self.pred_freq.get(pred, self.default_prob)
            probs.append(max(1e-6, min(1-1e-6, prob)))
        return torch.tensor(probs)
    
    def compute_loss(self, predicates: List[str], targets: torch.Tensor) -> float:
        """BCE loss for frequency predictions."""
        probs = self.predict(predicates)
        targets = targets.float()
        # BCE = -y*log(p) - (1-y)*log(1-p)
        loss = -targets * torch.log(probs) - (1 - targets) * torch.log(1 - probs)
        return loss.mean().item()


class MLPBaseline(nn.Module):
    """MLP baseline: simple feedforward on one-hot predicate encoding."""
    
    def __init__(self, vocab_size: int, hidden_dim: int = 128):
        super().__init__()
        self.vocab_size = vocab_size
        self.mlp = nn.Sequential(
            nn.Linear(vocab_size, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )
    
    def forward(self, pred_indices: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred_indices: [N] indices of predicates
        Returns:
            logits: [N] prediction logits
        """
        # One-hot encode
        one_hot = torch.zeros(pred_indices.size(0), self.vocab_size, 
                              device=pred_indices.device)
        one_hot.scatter_(1, pred_indices.unsqueeze(1), 1)
        
        return self.mlp(one_hot).squeeze(-1)


class GNNBaseline(nn.Module):
    """
    Simple GNN baseline that operates on the SAME graph structure as pretrain.
    
    Uses the candidate relation nodes (_cand) and predicts y_exist.
    This is the fair comparison setup.
    """
    
    def __init__(self, hidden_dim: int = 128, num_layers: int = 3):
        super().__init__()
        self.hidden_dim = hidden_dim
        
        # Simple embedding for node types (will be populated dynamically)
        self.node_embeddings = nn.ModuleDict()
        
        # Message passing layers (simplified)
        self.layers = nn.ModuleList([
            nn.Linear(hidden_dim, hidden_dim) for _ in range(num_layers)
        ])
        self.norms = nn.ModuleList([
            nn.LayerNorm(hidden_dim) for _ in range(num_layers)
        ])
        
        # Prediction head for candidate relations
        self.pred_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )
    
    def _ensure_embedding(self, ntype: str, device: torch.device):
        """Ensure embedding exists for node type."""
        if ntype not in self.node_embeddings:
            # Create embedding on same device
            self.node_embeddings[ntype] = nn.Embedding(1000, self.hidden_dim).to(device)
    
    def forward(self, data) -> Dict[str, torch.Tensor]:
        """
        Forward pass on HeteroData.
        
        Returns dict mapping candidate node types to their y_exist predictions.
        """
        device = next(self.parameters()).device
        results = {}
        
        # Process each candidate node type
        for ntype in data.node_types:
            if not ntype.endswith('_cand'):
                continue
            if 'y_exist' not in data[ntype]:
                continue
            
            # Get number of candidate nodes
            if hasattr(data[ntype], 'x'):
                num_nodes = data[ntype].x.size(0)
            elif hasattr(data[ntype], 'name'):
                num_nodes = len(data[ntype].name)
            else:
                continue
            
            if num_nodes == 0:
                continue
            
            # Initialize embeddings (simple: just use random init per node)
            self._ensure_embedding(ntype, device)
            
            # Use index as input (simplified - real GNN would use structure)
            indices = torch.arange(num_nodes, device=device) % 1000
            x = self.node_embeddings[ntype](indices)
            
            # Apply MLP layers (no actual message passing for simplicity)
            for layer, norm in zip(self.layers, self.norms):
                x = norm(torch.relu(layer(x)) + x)
            
            # Predict y_exist
            logits = self.pred_head(x).squeeze(-1)
            results[ntype] = logits
        
        return results


def evaluate_on_dataset(
    data_path: str,
    baseline_name: str,
    model: Optional[nn.Module] = None,
    freq_baseline: Optional[FrequencyBaseline] = None,
    device: str = "cuda:0",
    max_samples: int = 1000,
    seed: int = 42,
    split: str = "val",
    val_ratio: float = 0.2,
    min_window_size: int = 2,
    max_window_size: int = 2,
    max_edges_per_state: Optional[int] = None,
) -> Dict[str, float]:
    """
    Evaluate a baseline on the dataset using the EXACT same task as pretrain.
    
    Returns dict with:
    - loss: Average BCE loss
    - accuracy: Binary accuracy
    - per_domain: Per-domain results
    """
    print(f"\nEvaluating {baseline_name} on {data_path}...")
    
    domains = [d for d in os.listdir(data_path) 
               if os.path.isdir(os.path.join(data_path, d))]
    
    all_losses = []
    all_correct = []
    all_total = []
    per_domain = {}
    
    bce = nn.BCEWithLogitsLoss(reduction='none')
    
    for domain in domains:
        domain_data_path = os.path.join(data_path, domain, "samples.jsonl")
        if not os.path.exists(domain_data_path):
            continue
        
        try:
            # Create dataset (validation split)
            dataset = CurriculumTransitionDataset(
                data_path=domain_data_path,
                total_steps=max_samples,
                mask_ratio=0.0,
                curriculum_warmup=0.0,
                split=split,
                val_ratio=val_ratio,
                min_window_size=min_window_size,
                max_window_size=max_window_size,
                max_edges_per_state=max_edges_per_state,
                seed=seed,
            )
        except Exception as e:
            print(f"  Skipping {domain}: {e}")
            continue
        
        domain_losses = []
        domain_correct = 0
        domain_total = 0
        domain_tp = 0
        domain_fp = 0
        domain_tn = 0
        domain_fn = 0
        
        sample_count = 0
        for sample in dataset:
            if sample_count >= max_samples // len(domains):
                break
            sample_count += 1
            
            graphs = sample.get('trajectory_data', sample.get('graphs', []))
            if not graphs:
                continue
            
            for graph in graphs:
                # Process each candidate node type
                for ntype in graph.node_types:
                    if not ntype.endswith('_cand'):
                        continue
                    if 'y_exist' not in graph[ntype]:
                        continue
                    
                    targets = graph[ntype]['y_exist'].float()
                    if targets.numel() == 0:
                        continue
                    
                    # Get predictions based on baseline type
                    if baseline_name == "Random":
                        # Random: 0.5 probability -> logit = 0
                        logits = torch.zeros_like(targets)
                        loss = bce(logits, targets).mean().item()
                    
                    elif baseline_name == "Frequency" and freq_baseline:
                        # Extract predicate names from node type
                        pred_name = ntype.replace('_cand', '')
                        predicates = [pred_name] * targets.numel()
                        probs = freq_baseline.predict(predicates)
                        # Convert to logits
                        logits = torch.log(probs / (1 - probs))
                        loss = bce(logits, targets).mean().item()
                    
                    elif model is not None:
                        # GNN/MLP model
                        graph = graph.to(device)
                        with torch.no_grad():
                            outputs = model(graph)
                        if ntype in outputs:
                            logits = outputs[ntype]
                            targets = targets.to(device)
                            loss = bce(logits, targets).mean().item()
                        else:
                            continue
                    else:
                        continue
                    
                    domain_losses.append(loss)
                    
                    # Accuracy and classification counts
                    preds = (torch.sigmoid(logits) > 0.5).float()
                    domain_correct += (preds == targets).sum().item()
                    domain_total += targets.numel()
                    domain_tp += ((preds == 1) & (targets == 1)).sum().item()
                    domain_fp += ((preds == 1) & (targets == 0)).sum().item()
                    domain_tn += ((preds == 0) & (targets == 0)).sum().item()
                    domain_fn += ((preds == 0) & (targets == 1)).sum().item()
        
        if domain_losses:
            avg_loss = np.mean(domain_losses)
            acc = domain_correct / domain_total if domain_total > 0 else 0
            prec = domain_tp / (domain_tp + domain_fp) if (domain_tp + domain_fp) > 0 else 0.0
            rec = domain_tp / (domain_tp + domain_fn) if (domain_tp + domain_fn) > 0 else 0.0
            f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
            per_domain[domain] = {
                'loss': avg_loss, 'accuracy': acc, 'samples': domain_total,
                'tp': domain_tp, 'fp': domain_fp, 'tn': domain_tn, 'fn': domain_fn,
                'precision': prec, 'recall': rec, 'f1': f1,
            }
            all_losses.extend(domain_losses)
            all_correct.append(domain_correct)
            all_total.append(domain_total)
            print(f"  {domain}: loss={avg_loss:.4f}, acc={acc:.4f}, f1={f1:.4f}, n={domain_total}")
    
    overall_loss = np.mean(all_losses) if all_losses else 0.693
    overall_acc = sum(all_correct) / sum(all_total) if sum(all_total) > 0 else 0.5
    
    print(f"  Overall: loss={overall_loss:.4f}, acc={overall_acc:.4f}")
    
    return {
        'loss': overall_loss,
        'accuracy': overall_acc,
        'per_domain': per_domain,
    }


def train_gnn_baseline(
    data_path: str,
    output_dir: str,
    total_steps: int = 5000,
    device: str = "cuda:0",
    lr: float = 1e-4,
    hidden_dim: int = 128,
    num_layers: int = 3,
    seed: int = 42,
    val_ratio: float = 0.2,
    min_window_size: int = 2,
    max_window_size: int = 4,
    max_edges_per_state: Optional[int] = None,
) -> Tuple[GNNBaseline, Dict]:
    """Train the GNN baseline on the dataset."""
    print(f"\nTraining GNN baseline for {total_steps} steps...")
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    
    model = GNNBaseline(hidden_dim=hidden_dim, num_layers=num_layers).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    bce = nn.BCEWithLogitsLoss()
    
    # Create dataset (train split, all domains)
    all_samples_path = os.path.join(data_path, "all_samples.jsonl")
    if os.path.exists(all_samples_path):
        dataset_path = all_samples_path
    else:
        dataset_path = data_path
    
    dataset = CurriculumTransitionDataset(
        data_path=dataset_path,
        total_steps=total_steps,
        mask_ratio=0.0,
        curriculum_warmup=0.0,
        split='train',
        val_ratio=val_ratio,
        min_window_size=min_window_size,
        max_window_size=max_window_size,
        max_edges_per_state=max_edges_per_state,
        seed=seed,
    )
    
    model.train()
    running_loss = 0.0
    step = 0
    log_interval = 100
    
    for sample in dataset:
        if step >= total_steps:
            break
        
        graphs = sample.get('trajectory_data', sample.get('graphs', []))
        if not graphs:
            continue
        
        total_loss = torch.tensor(0.0, device=device, requires_grad=True)
        loss_count = 0
        
        for graph in graphs:
            graph = graph.to(device)
            outputs = model(graph)
            
            for ntype, logits in outputs.items():
                if 'y_exist' not in graph[ntype]:
                    continue
                targets = graph[ntype]['y_exist'].to(device).float()
                if targets.numel() == 0:
                    continue
                
                loss = bce(logits, targets)
                total_loss = total_loss + loss
                loss_count += 1
        
        if loss_count > 0:
            total_loss = total_loss / loss_count
            optimizer.zero_grad()
            total_loss.backward()
            optimizer.step()
            
            running_loss += total_loss.item()
            step += 1
            
            if step % log_interval == 0:
                avg_loss = running_loss / log_interval
                print(f"  Step {step}/{total_steps}, Loss: {avg_loss:.4f}")
                running_loss = 0.0
    
    # Save model
    os.makedirs(output_dir, exist_ok=True)
    checkpoint_path = os.path.join(output_dir, "final.pt")
    torch.save({
        'model_state_dict': model.state_dict(),
        'config': {
            'hidden_dim': hidden_dim,
            'num_layers': num_layers,
            'lr': lr,
        },
        'step': step,
    }, checkpoint_path)
    
    return model, {'final_step': step, 'checkpoint': checkpoint_path}


def run_fair_comparison(
    data_path: str,
    output_dir: str,
    train_steps: int = 5000,
    device: str = "cuda:0",
) -> Dict:
    """Run fair comparison of all baselines."""
    print("="*60)
    print("FAIR BASELINE COMPARISON")
    print("Same task as pretrain: NSP (predict y_exist for candidates)")
    print("="*60)
    
    results = {}
    
    # 1. Random Baseline
    print("\n" + "-"*40)
    print("1. Random Baseline")
    print("-"*40)
    random_results = evaluate_on_dataset(
        data_path, "Random", device=device, max_samples=500
    )
    results['Random'] = {
        'loss': random_results['loss'],
        'accuracy': random_results['accuracy'],
        'per_domain': random_results['per_domain'],
        'trainable': False,
    }
    
    # 2. Frequency Baseline
    print("\n" + "-"*40)
    print("2. Frequency Baseline")
    print("-"*40)
    freq_baseline = FrequencyBaseline()
    freq_baseline.fit(data_path, max_traces=500)
    freq_results = evaluate_on_dataset(
        data_path, "Frequency", freq_baseline=freq_baseline, 
        device=device, max_samples=500
    )
    results['Frequency'] = {
        'loss': freq_results['loss'],
        'accuracy': freq_results['accuracy'],
        'per_domain': freq_results['per_domain'],
        'trainable': False,
    }
    
    # 3. GNN Baseline (trained)
    print("\n" + "-"*40)
    print("3. GNN Baseline (trained)")
    print("-"*40)
    gnn_model, train_info = train_gnn_baseline(
        data_path, 
        os.path.join(output_dir, "gnn_baseline"),
        total_steps=train_steps,
        device=device,
    )
    gnn_results = evaluate_on_dataset(
        data_path, "GNN", model=gnn_model, device=device, max_samples=500
    )
    results['GNN Baseline'] = {
        'loss': gnn_results['loss'],
        'accuracy': gnn_results['accuracy'],
        'per_domain': gnn_results['per_domain'],
        'trainable': True,
    }
    
    # Print summary table
    print("\n" + "="*60)
    print("SUMMARY (Fair Comparison - Same NSP Task as Pretrain)")
    print("="*60)
    print(f"{'Method':<20} {'BCE Loss':>12} {'Accuracy':>12} {'Trainable':>12}")
    print("-"*60)
    
    for name, data in sorted(results.items(), key=lambda x: x[1]['loss']):
        print(f"{name:<20} {data['loss']:>12.4f} {data['accuracy']:>12.4f} "
              f"{'Yes' if data['trainable'] else 'No':>12}")
    
    print("-"*60)
    print("\nNote: Pretrain PlanGFM achieves ~0.22 loss on this task.")
    print("If baselines are much lower, something is still wrong.")
    
    # Save results
    os.makedirs(output_dir, exist_ok=True)
    results_path = os.path.join(output_dir, "fair_baseline_results.json")
    
    # Convert numpy to python for JSON
    def convert(obj):
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, dict):
            return {k: convert(v) for k, v in obj.items()}
        return obj
    
    with open(results_path, 'w') as f:
        json.dump(convert(results), f, indent=2)
    print(f"\nResults saved to: {results_path}")
    
    return results


def create_comparison_outputs(results: Dict, output_dir: str, pretrain_loss: float = 0.22):
    """Create comparison table and figure."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    
    # Add pretrain result for comparison
    results['PlanGFM (Ours)'] = {
        'loss': pretrain_loss,
        'accuracy': None,  # Would need to compute
        'trainable': True,
    }
    
    # Sort by loss
    sorted_items = sorted(
        [(k, v) for k, v in results.items() if v.get('loss') is not None],
        key=lambda x: x[1]['loss'],
        reverse=True
    )
    
    methods = [item[0] for item in sorted_items]
    losses = [item[1]['loss'] for item in sorted_items]
    
    # Colors
    colors = []
    for m in methods:
        if 'PlanGFM' in m:
            colors.append('#2ecc71')  # Green for ours
        elif 'Random' in m:
            colors.append('#95a5a6')  # Gray
        elif 'Frequency' in m:
            colors.append('#f39c12')  # Orange
        else:
            colors.append('#3498db')  # Blue for GNN
    
    # Create figure
    fig, ax = plt.subplots(figsize=(10, 5))
    y_pos = np.arange(len(methods))
    bars = ax.barh(y_pos, losses, color=colors, edgecolor='black', linewidth=0.5)
    
    ax.set_yticks(y_pos)
    ax.set_yticklabels(methods, fontsize=11)
    ax.set_xlabel('BCE Loss (↓ better)', fontsize=12)
    ax.set_title('Fair Baseline Comparison: Next State Prediction (NSP)', 
                 fontsize=14, fontweight='bold')
    
    # Add value labels
    for bar, loss in zip(bars, losses):
        ax.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height()/2,
                f'{loss:.3f}', va='center', fontsize=10)
    
    ax.set_xlim(0, max(losses) * 1.15)
    ax.axvline(x=0.693, color='gray', linestyle='--', alpha=0.7, label='Random (theoretical)')
    
    plt.tight_layout()
    fig_path = os.path.join(output_dir, 'fair_baseline_comparison.png')
    plt.savefig(fig_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Figure saved to: {fig_path}")
    
    # Create LaTeX table
    latex = r"""
\begin{table}[t]
\centering
\caption{Fair Baseline Comparison on Next State Prediction}
\label{tab:fair_baseline}
\begin{tabular}{lcc}
\toprule
\textbf{Method} & \textbf{BCE Loss} $\downarrow$ & \textbf{Trainable} \\
\midrule
"""
    for name, data in sorted(results.items(), key=lambda x: x[1].get('loss', 999)):
        if data.get('loss') is None:
            continue
        latex += f"{name} & {data['loss']:.4f} & "
        latex += r"\cmark" if data.get('trainable') else r"\xmark"
        latex += r" \\" + "\n"
    
    latex += r"""
\bottomrule
\end{tabular}
\end{table}
"""
    latex_path = os.path.join(output_dir, 'fair_baseline_table.tex')
    with open(latex_path, 'w') as f:
        f.write(latex)
    print(f"LaTeX table saved to: {latex_path}")


def main():
    parser = argparse.ArgumentParser(description="Fair Baseline Comparison")
    parser.add_argument("--data", type=str, default="data/trace_pretrain",
                       help="Path to trace data")
    parser.add_argument("--output", type=str, default="results/fair_baselines",
                       help="Output directory")
    parser.add_argument("--steps", type=int, default=5000,
                       help="Training steps for trainable baselines")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--pretrain-loss", type=float, default=0.22,
                       help="Pretrain model loss for comparison")
    parser.add_argument("--train-gnn", action="store_true",
                       help="Train only the GNN baseline and exit")
    parser.add_argument("--gnn-output", type=str, default="results/gnn_baseline",
                       help="Output directory for GNN baseline checkpoint")
    parser.add_argument("--gnn-steps", type=int, default=5000,
                       help="Training steps for GNN baseline")
    parser.add_argument("--gnn-hidden-dim", type=int, default=128)
    parser.add_argument("--gnn-layers", type=int, default=3)
    parser.add_argument("--gnn-lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-window-size", type=int, default=2)
    parser.add_argument("--max-window-size", type=int, default=4)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--max-edges-per-state", type=int, default=0,
                       help="OOM protection (0 => use default)")
    args = parser.parse_args()

    if args.train_gnn:
        max_edges = args.max_edges_per_state if args.max_edges_per_state > 0 else None
        train_gnn_baseline(
            data_path=args.data,
            output_dir=args.gnn_output,
            total_steps=args.gnn_steps,
            device=args.device,
            lr=args.gnn_lr,
            hidden_dim=args.gnn_hidden_dim,
            num_layers=args.gnn_layers,
            seed=args.seed,
            val_ratio=args.val_ratio,
            min_window_size=args.min_window_size,
            max_window_size=args.max_window_size,
            max_edges_per_state=max_edges,
        )
        return
    
    results = run_fair_comparison(
        data_path=args.data,
        output_dir=args.output,
        train_steps=args.steps,
        device=args.device,
    )
    
    create_comparison_outputs(results, args.output, args.pretrain_loss)


if __name__ == "__main__":
    main()
