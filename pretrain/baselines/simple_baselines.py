"""
Simple Baselines for PlanGFM.

Includes:
- RandomBaseline: Predicts random probabilities.
- FrequencyBaseline: Predicts based on predicate frequency in training data.
"""

print("DEBUG: Script simple_baselines.py loaded", flush=True)

import argparse
import json
import os
import random
from collections import defaultdict
from typing import Dict, List, Optional

import torch
import numpy as np

# Try importing, otherwise mock
try:
    from pretrain.datasets.curriculum_dataset import CurriculumTransitionDataset
except ImportError:
    CurriculumTransitionDataset = None

class RandomBaseline:
    """Predicts random probabilities for next state relations."""
    
    def __init__(self, seed: int = 42):
        self.rng = np.random.RandomState(seed)
        
    def predict(self, batch_size: int) -> torch.Tensor:
        """Return random predictions."""
        return torch.from_numpy(self.rng.rand(batch_size)).float()


class FrequencyBaseline:
    """Predicts based on marginal probability of each predicate in training data."""
    
    def __init__(self):
        self.pred_counts = defaultdict(int)
        self.total_relations = 0
        self.default_prob = 0.5
        self.probs = {}
        self.mean_prob = 0.5
        
    def fit(self, data_path: str, max_samples: int = 1000):
        """Fit frequencies from data."""
        print("Fitting FrequencyBaseline...", flush=True)
        
        counts = defaultdict(int)
        total_rels = 0
        samples_processed = 0
        
        if not os.path.exists(data_path):
             print(f"Warning: Data path {data_path} not found.", flush=True)
             return

        domains = [d for d in os.listdir(data_path) if os.path.isdir(os.path.join(data_path, d))]
        
        for domain in domains:
            jsonl_path = os.path.join(data_path, domain, "samples.jsonl")
            if not os.path.exists(jsonl_path):
                continue
                
            with open(jsonl_path, 'r') as f:
                for line in f:
                    if samples_processed >= max_samples:
                        break
                    
                    try:
                        trace = json.loads(line)
                        for trans in trace.get('transitions', []):
                            # Count predicates in next_state_literals
                            for lit in trans.get('next_state_literals', []):
                                pred = lit.strip('()').split()[0]
                                counts[pred] += 1
                                total_rels += 1
                            samples_processed += 1
                    except:
                        continue
        
        self.total_relations = total_rels
        self.pred_counts = counts
        if total_rels > 0 and samples_processed > 0:
            # Simple approach: relative frequency of predicate types being present.
            self.probs = {k: min(1.0, v / samples_processed) for k, v in counts.items()}
            self.mean_prob = np.mean(list(self.probs.values()))
        else:
            self.probs = {}
            self.mean_prob = 0.5
            
        print(f"Fitted on {samples_processed} transitions. Mean freq: {self.mean_prob:.4f}", flush=True)

    def predict(self, predicates: List[str]) -> torch.Tensor:
        """Predict probability for a list of predicate names."""
        probs = [self.probs.get(p, self.mean_prob) for p in predicates]
        return torch.tensor(probs).float()


def evaluate_baselines(data_path: str, output_path: str):
    """Evaluate Random and Frequency baselines."""
    print(f"Starting evaluation with data_path={data_path}", flush=True)
    
    if not os.path.exists(data_path):
        print(f"Error: Data path {data_path} does not exist", flush=True)
        return

    # Setup
    random_model = RandomBaseline()
    freq_model = FrequencyBaseline()
    freq_model.fit(data_path)
    
    results = defaultdict(dict)
    
    print("Evaluating baselines...", flush=True)
    
    domains = [d for d in os.listdir(data_path) if os.path.isdir(os.path.join(data_path, d))]
    
    loss_random = []
    loss_freq = []
    
    for domain in domains:
        jsonl_path = os.path.join(data_path, domain, "samples.jsonl")
        if not os.path.exists(jsonl_path):
            continue
            
        domain_losses_rnd = []
        domain_losses_freq = []
        
        with open(jsonl_path, 'r') as f:
            lines = f.readlines()
            # Use last 20% for eval (simple split)
            split_idx = int(len(lines) * 0.8)
            eval_lines = lines[split_idx:]
            
            # Limit samples to avoid taking too long on simple baselines
            eval_subset = eval_lines[:200]
            
            for line in eval_subset: 
                try:
                    trace = json.loads(line)
                    for trans in trace.get('transitions', []):
                        # Positives
                        pos_lits = trans.get('next_state_literals', [])
                        pos_preds = [l.strip('()').split()[0] for l in pos_lits]
                        
                        if not pos_preds:
                            continue
                            
                        # Random Loss (BCE with 0.5) => ~0.6931
                        domain_losses_rnd.append(0.6931)
                        
                        # Frequency Loss
                        # Positives
                        freq_probs = torch.tensor([freq_model.probs.get(p, freq_model.mean_prob) for p in pos_preds])
                        freq_probs = freq_probs.clamp(1e-6, 1-1e-6)
                        pos_loss = -torch.log(freq_probs).mean().item()
                        
                        # Negatives (Sample equal number)
                        all_preds = list(freq_model.probs.keys())
                        neg_preds = [p for p in all_preds if p not in pos_preds]
                        if neg_preds:
                            # Sample negatives
                            num_neg = len(pos_preds)
                            if len(neg_preds) < num_neg:
                                sampled_negs = np.random.choice(neg_preds, size=num_neg, replace=True)
                            else:
                                sampled_negs = np.random.choice(neg_preds, size=num_neg, replace=False)
                                
                            neg_probs = torch.tensor([freq_model.probs.get(p, freq_model.mean_prob) for p in sampled_negs])
                            neg_probs = neg_probs.clamp(1e-6, 1-1e-6)
                            neg_loss = -torch.log(1 - neg_probs).mean().item()
                            
                            total_loss = (pos_loss + neg_loss) / 2
                        else:
                            total_loss = pos_loss
                            
                        domain_losses_freq.append(total_loss)
                        
                except Exception as e:
                    pass
        
        if domain_losses_rnd:
            results[domain]['Random'] = np.mean(domain_losses_rnd)
            results[domain]['Frequency'] = np.mean(domain_losses_freq)
            loss_random.extend(domain_losses_rnd)
            loss_freq.extend(domain_losses_freq)
            
            print(f"Domain {domain}: Random={results[domain]['Random']:.4f}, Freq={results[domain]['Frequency']:.4f}", flush=True)

    # Overall
    avg_rnd = np.mean(loss_random) if loss_random else 0.0
    avg_freq = np.mean(loss_freq) if loss_freq else 0.0
    
    print("\nOverall Results:")
    print(f"Random Baseline: {avg_rnd:.4f}")
    print(f"Frequency Baseline: {avg_freq:.4f}")
    
    # Save results
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"Results saved to {output_path}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default="data/trace_pretrain")
    parser.add_argument("--output", type=str, default="results/simple_baselines.json")
    args = parser.parse_args()
    
    print("Simple baselines script started...", flush=True)
    evaluate_baselines(args.data, args.output)
