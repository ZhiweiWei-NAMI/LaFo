#!/usr/bin/env python3
"""
Unified Evaluation Script for PlanGFM and Baselines.

Evaluates all methods through a single entry point with:
1. Multiple metrics: Loss, Accuracy, Precision, Recall, F1, AUC-ROC
2. Results grouped by domain complexity (Easy/Medium/Hard)
3. Support for PlanGFM (all scales), ablations, and baselines
4. **Consistent test dataset** with fixed random seed for reproducibility

Key Design Principles:
- All methods evaluated on SAME validation samples (via fixed seed)
- Random seed controls: dataset sampling, batch order
- Results saved to results/eval/ for plots/ to consume

Usage:
    # Evaluate a single checkpoint
    python scripts/unified_eval.py \
      --checkpoint results/scaling/ckpts/scale_base/step-050000.pt \
      --data data/trace_pretrain \
      --output results/eval/scale_base.json \
      --device cuda:0

    # Evaluate all scaling experiments
    python scripts/unified_eval.py \
      --eval-all-scaling \
      --data data/trace_pretrain \
      --output results/eval/scaling_comparison.json
      
    # Evaluate with specific seed (for reproducibility)
    python scripts/unified_eval.py --checkpoint xxx --seed 42
"""
import argparse
import json
import os
import sys
import random
from collections import defaultdict
from typing import Dict, List, Optional, Tuple, Any, Sequence, Set

import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import DataLoader
from torch_geometric.data import Batch, HeteroData

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from configs.domain_complexity import (
    DOMAIN_COMPLEXITY, DIFFICULTY_STAGES, 
    get_stage, normalize_domain_name, get_complexity
)
from scripts.checkpoint_utils import resolve_checkpoint

# =============================================================================
# Global Configuration
# =============================================================================
DEFAULT_SEED = 42  # Fixed seed for reproducible evaluation


def set_seed(seed: int):
    """Set random seed for reproducibility across all methods."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # For deterministic behavior (may slow down)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def compute_binary_metrics(logits: torch.Tensor, targets: torch.Tensor) -> Dict[str, float]:
    """Compute binary classification metrics for edge prediction.
    
    Args:
        logits: Raw model outputs (before sigmoid)
        targets: Binary labels (0 or 1)
    
    Returns:
        Dict with loss, accuracy, precision, recall, f1, auc
    """
    with torch.no_grad():
        # BCE Loss
        bce = nn.BCEWithLogitsLoss(reduction='mean')
        loss = bce(logits, targets.float()).item()
        
        # Predictions
        probs = torch.sigmoid(logits)
        preds = (probs > 0.5).float()
        
        # Basic counts
        tp = ((preds == 1) & (targets == 1)).sum().float()
        fp = ((preds == 1) & (targets == 0)).sum().float()
        tn = ((preds == 0) & (targets == 0)).sum().float()
        fn = ((preds == 0) & (targets == 1)).sum().float()
        
        total = tp + fp + tn + fn
        
        # Accuracy
        accuracy = ((tp + tn) / total).item() if total > 0 else 0.0
        
        # Precision, Recall, F1
        precision = (tp / (tp + fp)).item() if (tp + fp) > 0 else 0.0
        recall = (tp / (tp + fn)).item() if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        
        # AUC-ROC (approximate)
        try:
            from sklearn.metrics import roc_auc_score
            if len(torch.unique(targets)) > 1:  # Need both classes
                auc = roc_auc_score(targets.cpu().numpy(), probs.cpu().numpy())
            else:
                auc = 0.5  # Default for single-class
        except:
            auc = 0.5
        
        return {
            'loss': loss,
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'auc': auc,
            'tp': int(tp.item()),
            'fp': int(fp.item()),
            'tn': int(tn.item()),
            'fn': int(fn.item()),
            'total': int(total.item()),
        }


def aggregate_metrics(metrics_list: List[Dict[str, float]]) -> Dict[str, float]:
    """Aggregate metrics from multiple batches."""
    if not metrics_list:
        return {}
    
    # Weighted average by total samples
    total_samples = sum(m.get('total', 1) for m in metrics_list)
    
    result = {}
    for key in [
        'loss', 'loss_total', 'loss_nsp', 'loss_nsp_bce', 'baseline_bce',
        'accuracy', 'precision', 'recall', 'f1', 'auc'
    ]:
        if key in metrics_list[0]:
            weighted_sum = sum(m[key] * m.get('total', 1) for m in metrics_list)
            result[key] = weighted_sum / total_samples if total_samples > 0 else 0.0
    
    # Sum counts
    for key in ['tp', 'fp', 'tn', 'fn', 'total']:
        if key in metrics_list[0]:
            result[key] = sum(m[key] for m in metrics_list)

    # Canonicalize display/export loss to NSP BCE for fair cross-model comparison.
    # This prevents confusion with training-total loss that may include auxiliaries.
    if 'loss_nsp_bce' in result:
        result['loss'] = result['loss_nsp_bce']
    elif 'loss_nsp' in result:
        result['loss'] = result['loss_nsp']
    elif 'loss_total' in result:
        result['loss'] = result['loss_total']

    return result


def _aggregate_baseline_domain_metrics(metrics_list: Sequence[Dict[str, float]]) -> Dict[str, float]:
    if not metrics_list:
        return {}

    total = sum(int(m.get('samples', m.get('total', 0))) for m in metrics_list)
    tp = sum(int(m.get('tp', 0)) for m in metrics_list)
    fp = sum(int(m.get('fp', 0)) for m in metrics_list)
    tn = sum(int(m.get('tn', 0)) for m in metrics_list)
    fn = sum(int(m.get('fn', 0)) for m in metrics_list)

    weighted_loss = sum(
        float(m.get('loss', 0.0)) * int(m.get('samples', m.get('total', 0)))
        for m in metrics_list
    )
    loss = weighted_loss / total if total > 0 else 0.0
    accuracy = (tp + tn) / total if total > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    return {
        'loss': loss,
        'loss_nsp_bce': loss,
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'tp': tp,
        'fp': fp,
        'tn': tn,
        'fn': fn,
        'total': total,
    }


def _canonicalize_baseline_results(raw_results: Dict[str, Any]) -> Dict[str, Any]:
    per_domain = raw_results.get('per_domain', {})
    if not isinstance(per_domain, dict):
        return raw_results

    overall = _aggregate_baseline_domain_metrics(list(per_domain.values()))
    by_complexity = {
        'Easy': {'domains': [], 'metrics': []},
        'Medium': {'domains': [], 'metrics': []},
        'Hard': {'domains': [], 'metrics': []},
    }

    for domain, metrics in per_domain.items():
        complexity = get_complexity(domain)
        stage = get_stage(complexity)
        by_complexity[stage]['domains'].append(domain)
        by_complexity[stage]['metrics'].append(metrics)

    for stage in ['Easy', 'Medium', 'Hard']:
        stage_metrics = by_complexity[stage]['metrics']
        by_complexity[stage]['aggregated'] = _aggregate_baseline_domain_metrics(stage_metrics)

    wrapped = dict(raw_results)
    wrapped['overall'] = overall
    wrapped['by_complexity'] = by_complexity
    wrapped['loss'] = overall.get('loss', raw_results.get('loss', 0.0))
    wrapped['accuracy'] = overall.get('accuracy', raw_results.get('accuracy', 0.0))
    return wrapped


def _sanitize_model_name(name: str) -> str:
    safe = name.strip().lower()
    for ch in [' ', '/', '\\', ':', ';', ',', '|', '[', ']', '(', ')']:
        safe = safe.replace(ch, '_')
    while '__' in safe:
        safe = safe.replace('__', '_')
    safe = safe.strip('_')
    return safe or 'model'


def _build_per_domain_eval(results: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    per_domain = results.get('per_domain', {})
    if not isinstance(per_domain, dict):
        return {}

    output = {}
    for domain, metrics in per_domain.items():
        if not isinstance(metrics, dict):
            continue

        # Display/export loss should prioritize NSP-only loss for fair comparison
        # across LaFo (multi-loss training) and all baselines.
        mean_loss = metrics.get('loss_nsp_bce')
        if mean_loss is None:
            mean_loss = metrics.get('loss_nsp')
        if mean_loss is None:
            mean_loss = metrics.get('loss')
        if mean_loss is None:
            mean_loss = metrics.get('loss_total')
        if mean_loss is None:
            continue

        entry = {
            'mean_loss': float(mean_loss),
            'std_loss': float(metrics.get('std_loss', 0.0)),
            'num_samples': int(metrics.get('total', metrics.get('samples', 0))),
        }

        for key in ['loss_nsp', 'loss_nsp_bce', 'baseline_bce', 'accuracy', 'precision', 'recall', 'f1', 'auc']:
            if key in metrics:
                entry[key] = metrics[key]

        output[domain] = entry

    return output


def export_per_domain_eval_files(
    all_results: Dict[str, Any],
    output_dir: str,
    default_model_name: Optional[str] = None,
) -> List[str]:
    os.makedirs(output_dir, exist_ok=True)
    outputs = []
    for model_name, results in all_results.items():
        if model_name.startswith('_'):
            continue
        if not isinstance(results, dict) or 'error' in results:
            continue

        per_domain_eval = _build_per_domain_eval(results)
        if not per_domain_eval:
            continue

        file_name = model_name
        if model_name == 'model' and default_model_name:
            file_name = default_model_name

        safe_name = _sanitize_model_name(file_name)
        output_path = os.path.join(output_dir, f"per_domain_eval_{safe_name}.json")
        with open(output_path, 'w') as f:
            json.dump(per_domain_eval, f, indent=2)
        outputs.append(output_path)

    return outputs


def _infer_gnn_config_from_state(
    state: Dict[str, torch.Tensor],
    fallback_hidden_dim: int,
    fallback_layers: int,
) -> Tuple[int, int]:
    hidden_dim = fallback_hidden_dim
    num_layers = fallback_layers
    layer_indices = set()

    for key, value in state.items():
        if not isinstance(value, torch.Tensor):
            continue
        if key.startswith('layers.') and key.endswith('.weight') and value.dim() == 2:
            parts = key.split('.')
            if len(parts) >= 3 and parts[1].isdigit():
                layer_indices.add(int(parts[1]))
            hidden_dim = value.shape[0]
        elif key.startswith('pred_head.0.weight') and value.dim() == 2:
            hidden_dim = value.shape[0]
        elif key.startswith('node_embeddings.') and key.endswith('.weight') and value.dim() == 2:
            hidden_dim = value.shape[1]

    if layer_indices:
        num_layers = max(layer_indices) + 1

    return hidden_dim, num_layers


def _filter_state_dict_by_shape(
    state: Dict[str, torch.Tensor],
    model_state: Dict[str, torch.Tensor],
) -> Tuple[Dict[str, torch.Tensor], List[str], List[str]]:
    filtered = {}
    mismatched = []
    unexpected = []

    for key, value in state.items():
        if key in model_state:
            if model_state[key].shape == value.shape:
                filtered[key] = value
            else:
                mismatched.append(key)
        else:
            unexpected.append(key)

    return filtered, mismatched, unexpected


def metrics_from_counts(tp: float, fp: float, tn: float, fn: float) -> Dict[str, float]:
    total = tp + fp + tn + fn
    accuracy = ((tp + tn) / total) if total > 0 else 0.0
    precision = (tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = (tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        'accuracy': float(accuracy),
        'precision': float(precision),
        'recall': float(recall),
        'f1': float(f1),
    }


def trajectory_collate_fn(batch_list):
    """Collate trajectory windows into batched format."""
    if not batch_list:
        return None
    
    B = len(batch_list)
    L = min(len(item['graphs']) for item in batch_list)
    if L < 2:
        return None
    
    trajectory_data = []
    for t in range(L):
        graphs_at_t = [batch_list[b]['graphs'][t] for b in range(B)]
        batched = Batch.from_data_list(graphs_at_t)
        trajectory_data.append(batched)
    
    goal_texts = [batch_list[b]['goal_text'] for b in range(B)]
    step_ids = torch.tensor([batch_list[b]['step_ids'][:L] for b in range(B)])
    domains = [batch_list[b].get('domain', 'unknown') for b in range(B)]
    
    return {
        'trajectory_data': trajectory_data,
        'goal_texts': goal_texts,
        'step_ids': step_ids,
        'domains': domains,
    }


def load_plangfm_model(
    checkpoint_path: str,
    device: str,
    text_model: str = "BAAI/bge-m3",
    schema_cache_path_override: Optional[str] = None,
    no_text_encoder: bool = False,
) -> Tuple[Any, Any]:
    """Load PlanGFM model from checkpoint."""
    from pretrain.model.graph_transformer_openvocab import GraphPretrainer
    from pretrain.semantics.text_encoder import TextEncoder
    
    ckpt = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    state_dict = ckpt.get('model', ckpt)
    
    # Get config from checkpoint or infer
    config = ckpt.get('config') or {}
    encoder_config = ckpt.get('encoder_config') or {}
    lora_path = encoder_config.get('lora_path', config.get('lora_path', None))
    project_text_to_tangent = encoder_config.get(
        'project_text_to_tangent',
        config.get('project_text_to_tangent', True),
    )
    hyperbolic_dim = encoder_config.get('hyperbolic_dim', config.get('hyperbolic_dim', 1024))
    disable_semantic_routing = encoder_config.get(
        'disable_semantic_routing',
        config.get('disable_semantic_routing', False),
    )
    disable_moe = encoder_config.get('disable_moe', config.get('disable_moe', False))
    disable_hyperbolic_head = encoder_config.get(
        'disable_hyperbolic_head',
        config.get('disable_hyperbolic_head', False),
    )
    schema_cache_path = schema_cache_path_override or config.get('schema_cache_path', None)

    def _infer_hidden() -> Optional[int]:
        if 'encoder.lin_in.weight' in state_dict:
            return state_dict['encoder.lin_in.weight'].shape[0]
        if 'encoder.token_in_proj.weight' in state_dict:
            return state_dict['encoder.token_in_proj.weight'].shape[0]
        if 'encoder.latent_tokens' in state_dict:
            return state_dict['encoder.latent_tokens'].shape[1]
        if 'encoder.edge_encoder.text_proj.0.weight' in state_dict:
            return state_dict['encoder.edge_encoder.text_proj.0.weight'].shape[0]
        return None

    def _infer_layers(prefix: str, index_pos: int) -> Optional[int]:
        max_idx = None
        for key in state_dict.keys():
            if not key.startswith(prefix):
                continue
            parts = key.split('.')
            if len(parts) <= index_pos:
                continue
            try:
                idx = int(parts[index_pos])
            except ValueError:
                continue
            max_idx = idx if max_idx is None else max(max_idx, idx)
        return (max_idx + 1) if max_idx is not None else None

    def _infer_heads_from_hidden(hidden_dim: int) -> int:
        if hidden_dim >= 768:
            return 12
        if hidden_dim >= 256:
            return 8
        return 4

    def _infer_num_edge_prototypes() -> Optional[int]:
        anchors = state_dict.get('encoder.edge_prototype_anchors')
        if anchors is None:
            return None
        num_routed = anchors.shape[0]
        return num_routed + 1  # + shared convs

    def _infer_module_count(prefix_parts: List[str]) -> Optional[int]:
        indices = set()
        for key in state_dict.keys():
            parts = key.split('.')
            if parts[:len(prefix_parts)] != prefix_parts:
                continue
            if len(parts) <= len(prefix_parts):
                continue
            try:
                idx = int(parts[len(prefix_parts)])
            except ValueError:
                continue
            indices.add(idx)
        return (max(indices) + 1) if indices else None

    def _infer_num_nsp_prototypes() -> Optional[int]:
        shared = _infer_module_count(['semantic_nsp_head', 'shared_heads'])
        routed = None
        anchors = state_dict.get('semantic_nsp_head.prototype_anchors')
        if anchors is not None:
            routed = anchors.shape[0]
        if routed is None:
            routed = _infer_module_count(['semantic_nsp_head', 'routed_heads'])
        if routed is None and 'semantic_nsp_head.expert_counts' in state_dict:
            routed = state_dict['semantic_nsp_head.expert_counts'].shape[0]
        if shared is None:
            shared = 1
        if routed is None:
            return None
        return shared + routed

    hidden = config.get('hidden') or _infer_hidden() or 128
    layers = config.get('layers') or _infer_layers('encoder.shared_convs.', 2) or _infer_layers('encoder.routed_convs.', 2) or 4
    transformer_layers = config.get('transformer_layers') or _infer_layers('encoder.token_transformer.layers.', 3) or 2
    temporal_layers = config.get('temporal_layers') or _infer_layers('temporal_transformer.layers.', 2) or 2
    max_seq_len = config.get('max_seq_len')
    if max_seq_len is None and 'temporal_transformer.time_embedding.weight' in state_dict:
        max_seq_len = state_dict['temporal_transformer.time_embedding.weight'].shape[0]
    max_seq_len = max_seq_len or 28

    heads = config.get('heads') or _infer_heads_from_hidden(hidden)
    temporal_heads = config.get('temporal_heads') or _infer_heads_from_hidden(hidden)

    use_semantic_nsp = config.get('use_semantic_nsp')
    if use_semantic_nsp is None:
        use_semantic_nsp = any(k.startswith('semantic_nsp_head') for k in state_dict.keys())
    inferred_nsp = _infer_num_nsp_prototypes()
    num_nsp_prototypes = inferred_nsp or config.get('num_nsp_prototypes') or 32
    inferred_edge = _infer_num_edge_prototypes()
    num_edge_prototypes = inferred_edge or config.get('num_edge_prototypes') or 32
    
    print(f"Model config: hidden={hidden}, layers={layers}, temporal_layers={temporal_layers}")
    print(f"  use_semantic_nsp={use_semantic_nsp}, num_prototypes={num_nsp_prototypes}")
    
    # Create text encoder
    if no_text_encoder:
        text_encoder = None
    else:
        text_encoder = TextEncoder(
            model_name=text_model,
            trainable=False,
            device=device,
            lora_path=lora_path if lora_path and os.path.isdir(str(lora_path)) else None,
            disable_geometric_head=disable_hyperbolic_head,
        )
    
    # Create model
    model = GraphPretrainer(
        text_encoder=text_encoder,
        hidden=hidden,
        layers=layers,
        heads=heads,
        task_weights={'NSP': 1.0},
        max_tokens=64,
        transformer_layers=transformer_layers,
        temporal_layers=temporal_layers,
        temporal_heads=temporal_heads,
        max_seq_len=max_seq_len,
        use_semantic_nsp=use_semantic_nsp,
        num_nsp_prototypes=num_nsp_prototypes,
        num_edge_prototypes=num_edge_prototypes,
        schema_cache_path=schema_cache_path,
        hyperbolic_dim=hyperbolic_dim,
        project_text_to_tangent=project_text_to_tangent,
        disable_semantic_routing=disable_semantic_routing,
        disable_moe=disable_moe,
    ).to(device)
    
    # Load weights
    result = model.load_state_dict(state_dict, strict=False)
    if result.unexpected_keys:
        print(f"  Unexpected keys: {len(result.unexpected_keys)}")
    if result.missing_keys:
        # Filter out dynamic keys
        static_missing = [k for k in result.missing_keys if 'nsp_head.' not in k or 'semantic_nsp_head' in k]
        if static_missing:
            print(f"  Missing static keys: {len(static_missing)}")
    
    model.eval()
    return model, text_encoder


def evaluate_plangfm(
    model: Any,
    text_encoder: Any,
    data_path: str,
    device: str,
    num_samples: int = 1000,
    batch_size: int = 8,
    seed: int = DEFAULT_SEED,
    split: str = 'val',
    val_ratio: float = 0.2,
    min_window_size: int = 2,
    max_window_size: int = 12,
    max_edges_per_state: int = 2000,
    goal_cache_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Evaluate PlanGFM model with full metrics.
    
    Uses fixed seed for reproducible sample selection, ensuring all models
    are evaluated on the exact same validation samples.
    """
    from pretrain.datasets.curriculum_dataset import CurriculumTransitionDataset
    
    goal_cache = None
    if goal_cache_path:
        if os.path.exists(goal_cache_path):
            goal_cache = torch.load(goal_cache_path, map_location='cpu')
        else:
            print(f"[WARN] Goal cache not found: {goal_cache_path}")

    # Create dataset with fixed seed for reproducibility
    dataset = CurriculumTransitionDataset(
        data_path=data_path,
        total_steps=100000,
        mask_ratio=0.0,
        curriculum_warmup=0.0,
        split=split,
        val_ratio=val_ratio,
        min_window_size=min_window_size,
        max_window_size=max_window_size,
        max_edges_per_state=max_edges_per_state,
        seed=seed,  # Fixed seed for reproducible sampling
    )
    
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=0,
        collate_fn=trajectory_collate_fn,
    )
    
    def _extract_nsp_loss(batch_losses: Dict[str, torch.Tensor]) -> Optional[float]:
        nsp_values = [v.item() for k, v in batch_losses.items() if k.startswith('NSP/')]
        if not nsp_values:
            return None
        return sum(nsp_values) / len(nsp_values)

    # Collect metrics per domain
    domain_metrics: Dict[str, List[Dict]] = defaultdict(list)
    all_metrics: List[Dict] = []
    
    print(f"Evaluating on {split} split...")
    total_samples = 0
    data_iter = iter(dataloader)
    
    model.eval()
    with torch.no_grad():
        while total_samples < num_samples:
            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(dataloader)
                batch = next(data_iter)
            
            if batch is None:
                continue
            
            trajectory_data = [g.to(device) for g in batch['trajectory_data']]
            goal_texts = batch['goal_texts']
            step_ids = batch['step_ids'].to(device)
            domains = batch['domains']
            
            if goal_cache is not None:
                goal_embs = []
                misses = 0
                for gt in goal_texts:
                    if gt in goal_cache:
                        goal_embs.append(goal_cache[gt])
                    else:
                        misses += 1
                        goal_embs.append(torch.zeros(1024))
                if misses:
                    print(f"  [WARN] Goal cache misses in batch: {misses}")
                goal_emb = torch.stack(goal_embs).to(device)
            else:
                if text_encoder is None:
                    raise RuntimeError("Text encoder disabled but no goal cache provided")
                goal_emb = text_encoder.encode(goal_texts).to(device)
            
            # Forward pass
            losses, _ = model(
                trajectory_data=trajectory_data,
                goal_emb=goal_emb,
                step_ids=step_ids,
                collect_nsp_metrics=True,
            )
            
            # Collect all logits and targets for detailed metrics
            all_logits = []
            all_targets = []
            
            for t, state_data in enumerate(trajectory_data):
                for ntype in state_data.node_types:
                    if not ntype.endswith('_cand'):
                        continue
                    if 'y_exist' not in state_data[ntype]:
                        continue
                    
                    targets = state_data[ntype]['y_exist'].to(device)
                    if targets.numel() == 0:
                        continue
                    
                    # Get model predictions for this type
                    # Note: we approximate by using the batch loss distribution
                    # For exact per-candidate metrics, we'd need to modify the model
                    all_targets.append(targets)
            
            if all_targets:
                total_loss = losses['total'].item()
                nsp_loss_unweighted = _extract_nsp_loss(losses)
                if nsp_loss_unweighted is None:
                    nsp_loss_unweighted = total_loss

                nsp_metrics = getattr(model, '_last_nsp_metrics', None)
                per_sample = None if not isinstance(nsp_metrics, dict) else nsp_metrics.get('per_sample')

                if per_sample is None:
                    display_loss = nsp_loss_unweighted
                    batch_metrics = {
                        'loss': display_loss,
                        'loss_total': total_loss,
                        'loss_nsp': nsp_loss_unweighted,
                        'loss_nsp_bce': display_loss,
                        'total': len(domains),
                    }
                    all_metrics.append(batch_metrics)
                    for domain in domains:
                        domain_norm = normalize_domain_name(domain)
                        domain_metrics[domain_norm].append(batch_metrics)
                else:
                    tp_v = per_sample['tp']
                    fp_v = per_sample['fp']
                    tn_v = per_sample['tn']
                    fn_v = per_sample['fn']
                    tot_v = per_sample['total']
                    loss_bce_v = per_sample['loss_bce']

                    for i, domain in enumerate(domains):
                        cand_total = int(tot_v[i].item())
                        if cand_total <= 0:
                            continue
                        tp = float(tp_v[i].item())
                        fp = float(fp_v[i].item())
                        tn = float(tn_v[i].item())
                        fn = float(fn_v[i].item())
                        pos = tp + fn
                        p = pos / max(1.0, (tp + fp + tn + fn))
                        eps = 1e-12
                        p_clamped = min(max(p, eps), 1.0 - eps)
                        baseline_bce = -(p_clamped * np.log(p_clamped) + (1.0 - p_clamped) * np.log(1.0 - p_clamped))
                        nsp_bce_i = float(loss_bce_v[i].item())

                        sample_metrics = {
                            'loss': nsp_bce_i,
                            'loss_total': total_loss,
                            'loss_nsp': nsp_bce_i,
                            'loss_nsp_bce': nsp_bce_i,
                            'baseline_bce': float(baseline_bce),
                            'tp': int(tp),
                            'fp': int(fp),
                            'tn': int(tn),
                            'fn': int(fn),
                            'total': cand_total,
                        }
                        sample_metrics.update(metrics_from_counts(tp, fp, tn, fn))

                        all_metrics.append(sample_metrics)
                        domain_norm = normalize_domain_name(domain)
                        domain_metrics[domain_norm].append(sample_metrics)
            
            total_samples += len(domains)
            
            if total_samples % 200 == 0:
                avg_nsp = sum(m.get('loss', 0.0) for m in all_metrics) / len(all_metrics) if all_metrics else 0
                avg_acc = sum(m.get('accuracy', 0.0) for m in all_metrics) / len(all_metrics) if all_metrics else 0
                print(
                    f"  Processed {total_samples}/{num_samples}, "
                    f"avg NSP loss (display): {avg_nsp:.4f}, acc: {avg_acc:.4f}"
                )
    
    # Aggregate results
    results = {
        'overall': aggregate_metrics(all_metrics),
        'per_domain': {},
        'by_complexity': {
            'Easy': {'domains': [], 'metrics': []},
            'Medium': {'domains': [], 'metrics': []},
            'Hard': {'domains': [], 'metrics': []},
        },
    }
    
    # Per-domain results with complexity grouping
    for domain, metrics_list in domain_metrics.items():
        agg = aggregate_metrics(metrics_list)
        results['per_domain'][domain] = agg
        
        # Get complexity stage
        complexity = get_complexity(domain)
        stage = get_stage(complexity)
        
        results['by_complexity'][stage]['domains'].append(domain)
        results['by_complexity'][stage]['metrics'].append(agg)
    
    # Aggregate by complexity stage
    for stage in ['Easy', 'Medium', 'Hard']:
        stage_metrics = results['by_complexity'][stage]['metrics']
        if stage_metrics:
            results['by_complexity'][stage]['aggregated'] = aggregate_metrics(stage_metrics)
        else:
            results['by_complexity'][stage]['aggregated'] = {}
    
    return results


def print_results(results: Dict, model_name: str = "Model"):
    """Print formatted results."""
    print("\n" + "="*80)
    print(f"{model_name} EVALUATION RESULTS")
    print("="*80)
    
    # Overall
    overall = results.get('overall', {})
    loss_total = overall.get('loss_total')
    loss_display = overall.get('loss_nsp_bce', overall.get('loss_nsp', overall.get('loss', loss_total)))
    loss_nsp = overall.get('loss_nsp')
    acc = overall.get('accuracy')
    f1 = overall.get('f1')
    loss_nsp_bce = overall.get('loss_nsp_bce')
    baseline_bce = overall.get('baseline_bce')
    if loss_display is None:
        print("\nOverall: NSP Loss=NA")
    else:
        extra = ""
        if loss_total is not None:
            extra += f" | Total(aux)={loss_total:.4f}"
        if loss_nsp_bce is not None and loss_nsp is not None and abs(loss_nsp_bce - loss_nsp) > 1e-8:
            extra += f" | NSP(unweighted)={loss_nsp:.4f}"
        if baseline_bce is not None:
            extra += f" | BaseBCE={baseline_bce:.4f}"
        if acc is not None and f1 is not None:
            extra += f" | Acc={acc:.4f} F1={f1:.4f}"
        print(f"\nOverall: NSP Loss={loss_display:.4f}{extra}")
    
    # By complexity
    print("\nBy Complexity Stage:")
    print("-"*60)
    header = f"{'Stage':<10} {'NSP Loss':>10} {'Domains':>10}"
    print(header)
    print("-"*60)
    
    for stage in ['Easy', 'Medium', 'Hard']:
        stage_data = results.get('by_complexity', {}).get(stage, {})
        agg = stage_data.get('aggregated', {})
        num_domains = len(stage_data.get('domains', []))
        loss_stage = agg.get('loss_nsp_bce', agg.get('loss_nsp', agg.get('loss', agg.get('loss_total'))))
        loss_stage_str = f"{loss_stage:>10.4f}" if isinstance(loss_stage, (float, int)) else f"{'-':>10}"
        print(f"{stage:<10} {loss_stage_str} {num_domains:>10}")
    
    # Per domain
    print("\nPer Domain:")
    print("-"*60)
    header = f"{'Domain':<25} {'Complexity':<10} {'NSP Loss':>10}"
    print(header)
    print("-"*60)
    
    per_domain = results.get('per_domain', {})
    sorted_domains = sorted(per_domain.keys(), 
                           key=lambda d: per_domain[d].get('loss', float('inf')))
    
    for domain in sorted_domains:
        metrics = per_domain[domain]
        complexity = get_complexity(domain)
        stage = get_stage(complexity)
        loss_domain = metrics.get('loss_nsp_bce', metrics.get('loss_nsp', metrics.get('loss', metrics.get('loss_total'))))
        loss_domain_str = f"{loss_domain:>10.4f}" if isinstance(loss_domain, (float, int)) else f"{'-':>10}"
        print(f"{domain:<25} {stage:<10} {loss_domain_str}")
    
    print("="*80)


def find_checkpoints(base_dir: str, pattern: str = "step-*.pt") -> List[str]:
    """Find checkpoint files matching pattern."""
    import glob
    checkpoints = []
    for root, dirs, files in os.walk(base_dir):
        for f in files:
            if f.startswith("step-") and f.endswith(".pt"):
                checkpoints.append(os.path.join(root, f))
    return sorted(checkpoints)


def _finalize_grouped_results(
    domain_metrics: Dict[str, List[Dict[str, float]]],
    all_metrics: List[Dict[str, float]],
) -> Dict[str, Any]:
    results = {
        'overall': aggregate_metrics(all_metrics),
        'per_domain': {},
        'by_complexity': {
            'Easy': {'domains': [], 'metrics': []},
            'Medium': {'domains': [], 'metrics': []},
            'Hard': {'domains': [], 'metrics': []},
        },
    }

    for domain, metrics_list in domain_metrics.items():
        agg = aggregate_metrics(metrics_list)
        results['per_domain'][domain] = agg
        complexity = get_complexity(domain)
        stage = get_stage(complexity)
        results['by_complexity'][stage]['domains'].append(domain)
        results['by_complexity'][stage]['metrics'].append(agg)

    for stage in ['Easy', 'Medium', 'Hard']:
        stage_metrics = results['by_complexity'][stage]['metrics']
        results['by_complexity'][stage]['aggregated'] = (
            aggregate_metrics(stage_metrics) if stage_metrics else {}
        )

    return results


def _evaluate_baseline_aligned(
    baseline_name: str,
    data_path: str,
    device: str,
    num_samples: int,
    batch_size: int,
    seed: int,
    split: str,
    val_ratio: float,
    min_window_size: int,
    max_window_size: int,
    max_edges_per_state: int,
    model: Optional[Any] = None,
    freq_baseline: Optional[Any] = None,
) -> Dict[str, Any]:
    from pretrain.datasets.curriculum_dataset import CurriculumTransitionDataset

    dataset = CurriculumTransitionDataset(
        data_path=data_path,
        total_steps=100000,
        mask_ratio=0.0,
        curriculum_warmup=0.0,
        split=split,
        val_ratio=val_ratio,
        min_window_size=min_window_size,
        max_window_size=max_window_size,
        max_edges_per_state=max_edges_per_state,
        seed=seed,
    )
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=0,
        collate_fn=trajectory_collate_fn,
    )

    bce_none = nn.BCEWithLogitsLoss(reduction='none')
    domain_metrics: Dict[str, List[Dict[str, float]]] = defaultdict(list)
    all_metrics: List[Dict[str, float]] = []

    if model is not None:
        model.eval()

    print(f"Evaluating {baseline_name} on {split} split (aligned sampler)...")
    total_samples = 0
    data_iter = iter(dataloader)

    with torch.no_grad():
        while total_samples < num_samples:
            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(dataloader)
                batch = next(data_iter)

            if batch is None:
                continue

            trajectory_data = [g.to(device) for g in batch['trajectory_data']]
            domains = batch['domains']
            batch_size_now = len(domains)

            tp_v = torch.zeros(batch_size_now, device=device)
            fp_v = torch.zeros(batch_size_now, device=device)
            tn_v = torch.zeros(batch_size_now, device=device)
            fn_v = torch.zeros(batch_size_now, device=device)
            tot_v = torch.zeros(batch_size_now, device=device)
            loss_sum_v = torch.zeros(batch_size_now, device=device)

            for state_data in trajectory_data:
                outputs = {}
                if model is not None:
                    try:
                        outputs = model(state_data)
                    except KeyError as exc:
                        if baseline_name == 'unigraph_style_nsp':
                            raise RuntimeError(
                                "UniGraph-style evaluation failed because text cache is incomplete. "
                                "Please rebuild pretrain/cache/unigraph_style_text_cache.pt with full eval vocabulary."
                            ) from exc
                        raise

                for ntype in state_data.node_types:
                    if not ntype.endswith('_cand'):
                        continue
                    if 'y_exist' not in state_data[ntype]:
                        continue

                    targets = state_data[ntype]['y_exist'].float().to(device)
                    if targets.numel() == 0:
                        continue

                    if baseline_name == 'random':
                        logits = torch.zeros_like(targets, dtype=torch.float32, device=device)
                    elif baseline_name == 'frequency':
                        if freq_baseline is None:
                            raise RuntimeError("Frequency baseline requested without fitted model")
                        pred_name = ntype.replace('_cand', '')
                        probs = freq_baseline.predict([pred_name] * targets.numel()).to(
                            device=device,
                            dtype=torch.float32,
                        )
                        probs = probs.clamp(1e-6, 1.0 - 1e-6)
                        logits = torch.log(probs / (1.0 - probs))
                    else:
                        if ntype not in outputs:
                            continue
                        logits = outputs[ntype].view(-1)
                        if logits.numel() != targets.numel():
                            keep = min(logits.numel(), targets.numel())
                            logits = logits[:keep]
                            targets = targets[:keep]
                            if keep == 0:
                                continue

                    node_batch = getattr(state_data[ntype], 'batch', None)
                    if not isinstance(node_batch, torch.Tensor):
                        node_batch = torch.zeros(targets.numel(), dtype=torch.long, device=device)
                    else:
                        node_batch = node_batch.to(device=device, dtype=torch.long)
                        if node_batch.numel() != targets.numel():
                            keep = min(node_batch.numel(), targets.numel())
                            node_batch = node_batch[:keep]
                            logits = logits[:keep]
                            targets = targets[:keep]
                            if keep == 0:
                                continue

                    probs = torch.sigmoid(logits)
                    preds = (probs > 0.5).to(targets.dtype)
                    per_elem_loss = bce_none(logits, targets)

                    is_tp = ((preds == 1) & (targets == 1)).to(torch.float32)
                    is_fp = ((preds == 1) & (targets == 0)).to(torch.float32)
                    is_tn = ((preds == 0) & (targets == 0)).to(torch.float32)
                    is_fn = ((preds == 0) & (targets == 1)).to(torch.float32)

                    tp_v.scatter_add_(0, node_batch, is_tp)
                    fp_v.scatter_add_(0, node_batch, is_fp)
                    tn_v.scatter_add_(0, node_batch, is_tn)
                    fn_v.scatter_add_(0, node_batch, is_fn)
                    tot_v.scatter_add_(0, node_batch, torch.ones_like(is_tp))
                    loss_sum_v.scatter_add_(0, node_batch, per_elem_loss.to(torch.float32))

            for i, domain in enumerate(domains):
                cand_total = int(tot_v[i].item())
                if cand_total <= 0:
                    continue
                tp = float(tp_v[i].item())
                fp = float(fp_v[i].item())
                tn = float(tn_v[i].item())
                fn = float(fn_v[i].item())

                pos = tp + fn
                p = pos / max(1.0, tp + fp + tn + fn)
                eps = 1e-12
                p_clamped = min(max(p, eps), 1.0 - eps)
                baseline_bce = -(p_clamped * np.log(p_clamped) + (1.0 - p_clamped) * np.log(1.0 - p_clamped))
                nsp_bce_i = float(loss_sum_v[i].item() / max(1, cand_total))

                sample_metrics = {
                    'loss': nsp_bce_i,
                    'loss_total': nsp_bce_i,
                    'loss_nsp': nsp_bce_i,
                    'loss_nsp_bce': nsp_bce_i,
                    'baseline_bce': float(baseline_bce),
                    'tp': int(tp),
                    'fp': int(fp),
                    'tn': int(tn),
                    'fn': int(fn),
                    'total': cand_total,
                }
                sample_metrics.update(metrics_from_counts(tp, fp, tn, fn))

                all_metrics.append(sample_metrics)
                domain_norm = normalize_domain_name(domain)
                domain_metrics[domain_norm].append(sample_metrics)

            total_samples += batch_size_now
            if total_samples % 200 == 0:
                avg_nsp = sum(m.get('loss', 0.0) for m in all_metrics) / len(all_metrics) if all_metrics else 0.0
                avg_acc = sum(m.get('accuracy', 0.0) for m in all_metrics) / len(all_metrics) if all_metrics else 0.0
                print(
                    f"  Processed {total_samples}/{num_samples}, "
                    f"avg NSP loss: {avg_nsp:.4f}, acc: {avg_acc:.4f}"
                )

    return _finalize_grouped_results(domain_metrics, all_metrics)


def evaluate_baselines(
    data_path: str,
    device: str,
    num_samples: int = 1000,
    seed: int = DEFAULT_SEED,
    split: str = 'val',
    val_ratio: float = 0.2,
    min_window_size: int = 2,
    max_window_size: int = 12,
    max_edges_per_state: int = 2000,
    gnn_checkpoint: Optional[str] = None,
    strips_checkpoint: Optional[str] = None,
    gpt2_checkpoint: Optional[str] = None,
    unigraph_style_checkpoint: Optional[str] = None,
    gpt2_model_name: str = 'gpt2',
    gpt2_hidden_dim: int = 256,
    gpt2_freeze_backbone: bool = True,
    gnn_hidden_dim: int = 128,
    gnn_layers: int = 3,
    selected_baselines: Optional[Sequence[str]] = None,
    batch_size: int = 8,
) -> Dict[str, Any]:
    """Evaluate baselines with the same sampler/aggregation flow as PlanGFM."""
    from pretrain.baselines.fair_baselines import FrequencyBaseline, GNNBaseline
    from pretrain.baselines.strips_hgn_nsp import STRIPSHGNforNSP
    from pretrain.baselines.gpt2_planner import GPT2PlannerSimple
    from pretrain.baselines.unigraph_style_nsp import load_unigraph_style_nsp_model

    results = {}
    selected: Optional[Set[str]] = None
    if selected_baselines is not None:
        selected = {item.strip() for item in selected_baselines if item and item.strip()}

    if selected is None or 'random' in selected:
        print("\nEvaluating Random Baseline...")
        results['random'] = _evaluate_baseline_aligned(
            baseline_name='random',
            model=None,
            data_path=data_path,
            device=device,
            num_samples=num_samples,
            batch_size=batch_size,
            seed=seed,
            split=split,
            val_ratio=val_ratio,
            min_window_size=min_window_size,
            max_window_size=max_window_size,
            max_edges_per_state=max_edges_per_state,
        )

    if selected is None or 'frequency' in selected:
        print("Evaluating Frequency Baseline...")
        freq_baseline = FrequencyBaseline()
        freq_baseline.fit(data_path, max_traces=min(500, num_samples))
        results['frequency'] = _evaluate_baseline_aligned(
            baseline_name='frequency',
            model=None,
            freq_baseline=freq_baseline,
            data_path=data_path,
            device=device,
            num_samples=num_samples,
            batch_size=batch_size,
            seed=seed,
            split=split,
            val_ratio=val_ratio,
            min_window_size=min_window_size,
            max_window_size=max_window_size,
            max_edges_per_state=max_edges_per_state,
        )

    if gnn_checkpoint and (selected is None or 'gnn_baseline' in selected):
        print("Evaluating GNN Baseline...")
        checkpoint = torch.load(gnn_checkpoint, map_location=device)
        config = checkpoint.get('config', {})
        state = checkpoint.get('model_state_dict', checkpoint)
        if not isinstance(state, dict):
            raise RuntimeError("GNN checkpoint missing state_dict")

        inferred_hidden_dim, inferred_layers = _infer_gnn_config_from_state(
            state,
            fallback_hidden_dim=config.get('hidden_dim', gnn_hidden_dim),
            fallback_layers=config.get('num_layers', gnn_layers),
        )
        gnn_model = GNNBaseline(
            hidden_dim=inferred_hidden_dim,
            num_layers=inferred_layers,
        ).to(device)

        embed_types = set()
        for key in state.keys():
            if key.startswith('node_embeddings.'):
                parts = key.split('.')
                if len(parts) >= 3:
                    embed_types.add(parts[1])
        for ntype in sorted(embed_types):
            gnn_model._ensure_embedding(ntype, device)

        filtered_state, mismatched, unexpected = _filter_state_dict_by_shape(
            state,
            gnn_model.state_dict(),
        )
        incompatible = gnn_model.load_state_dict(filtered_state, strict=False)
        if mismatched or unexpected or incompatible.missing_keys or incompatible.unexpected_keys:
            print(
                "[Warning] GNN checkpoint mismatch: "
                f"mismatched={len(mismatched)}, "
                f"unexpected={len(unexpected)}, "
                f"missing={len(incompatible.missing_keys)}"
            )
        gnn_model.eval()
        results['gnn_baseline'] = _evaluate_baseline_aligned(
            baseline_name='gnn_baseline',
            model=gnn_model,
            data_path=data_path,
            device=device,
            num_samples=num_samples,
            batch_size=batch_size,
            seed=seed,
            split=split,
            val_ratio=val_ratio,
            min_window_size=min_window_size,
            max_window_size=max_window_size,
            max_edges_per_state=max_edges_per_state,
        )

    if strips_checkpoint and (selected is None or 'strips_hgn' in selected):
        print("Evaluating STRIPS-HGN Baseline...")
        checkpoint = torch.load(strips_checkpoint, map_location=device)
        config = checkpoint.get('config', {})
        strips_model = STRIPSHGNforNSP(
            hidden_dim=config.get('hidden_dim', 128),
            num_message_passing_steps=config.get('num_message_passing_steps', 5),
        ).to(device)
        strips_model.load_state_dict(checkpoint['model_state_dict'])
        strips_model.eval()
        results['strips_hgn'] = _evaluate_baseline_aligned(
            baseline_name='strips_hgn',
            model=strips_model,
            data_path=data_path,
            device=device,
            num_samples=num_samples,
            batch_size=batch_size,
            seed=seed,
            split=split,
            val_ratio=val_ratio,
            min_window_size=min_window_size,
            max_window_size=max_window_size,
            max_edges_per_state=max_edges_per_state,
        )

    if gpt2_checkpoint and (selected is None or 'gpt2_planner' in selected):
        print("Evaluating GPT-2 Planner Baseline...")
        gpt2_model = GPT2PlannerSimple(
            model_name=gpt2_model_name,
            hidden_dim=gpt2_hidden_dim,
            freeze_backbone=gpt2_freeze_backbone,
        ).to(device)
        checkpoint = torch.load(gpt2_checkpoint, map_location=device)
        gpt2_model.load_state_dict(checkpoint['model_state_dict'])
        gpt2_model.eval()
        results['gpt2_planner'] = _evaluate_baseline_aligned(
            baseline_name='gpt2_planner',
            model=gpt2_model,
            data_path=data_path,
            device=device,
            num_samples=num_samples,
            batch_size=batch_size,
            seed=seed,
            split=split,
            val_ratio=val_ratio,
            min_window_size=min_window_size,
            max_window_size=max_window_size,
            max_edges_per_state=max_edges_per_state,
        )

    if unigraph_style_checkpoint and (selected is None or 'unigraph_style_nsp' in selected):
        print("Evaluating UniGraph-style NSP Baseline...")
        unigraph_style_model = load_unigraph_style_nsp_model(unigraph_style_checkpoint, device=device)
        results['unigraph_style_nsp'] = _evaluate_baseline_aligned(
            baseline_name='unigraph_style_nsp',
            model=unigraph_style_model,
            data_path=data_path,
            device=device,
            num_samples=num_samples,
            batch_size=batch_size,
            seed=seed,
            split=split,
            val_ratio=val_ratio,
            min_window_size=min_window_size,
            max_window_size=max_window_size,
            max_edges_per_state=max_edges_per_state,
        )

    return results


def aggregate_by_complexity(domain_losses: Dict[str, List[float]]) -> Dict[str, Dict]:
    """Aggregate losses by complexity stage."""
    by_stage = {'Easy': [], 'Medium': [], 'Hard': []}
    
    for domain, losses in domain_losses.items():
        complexity = get_complexity(domain)
        stage = get_stage(complexity)
        by_stage[stage].extend(losses)
    
    result = {}
    for stage, losses in by_stage.items():
        if losses:
            result[stage] = {
                'aggregated': {'loss': sum(losses) / len(losses)},
                'count': len(losses),
            }
        else:
            result[stage] = {'aggregated': {}, 'count': 0}
    
    return result


def main():
    parser = argparse.ArgumentParser(description="Unified Evaluation for PlanGFM")
    parser.add_argument("--checkpoint", type=str, help="Path to model checkpoint")
    parser.add_argument("--data", type=str, default="data/trace_pretrain", help="Path to data")
    parser.add_argument("--output", type=str, default="results/eval/results.json", help="Output path")
    parser.add_argument("--per-domain-output-dir", type=str, default="results",
                       help="Directory for per_domain_eval_*.json outputs used by plots")
    parser.add_argument("--device", type=str, default="cuda:0", help="Device")
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size")
    parser.add_argument("--samples", type=int, default=1000, help="Number of samples")

    parser.add_argument("--split", type=str, default="val", choices=["train", "val"],
                       help="Dataset split")
    parser.add_argument("--val-ratio", type=float, default=0.2,
                       help="Validation ratio used for deterministic split")
    parser.add_argument("--min-window-size", type=int, default=2,
                       help="Minimum trajectory window size")
    parser.add_argument("--max-window-size", type=int, default=12,
                       help="Maximum trajectory window size")
    parser.add_argument("--max-edges-per-state", type=int, default=2000,
                       help="Skip samples with too many edges (OOM protection)")

    parser.add_argument("--schema-cache", type=str, default="",
                       help="Override schema cache path (pt). Empty => infer/default")
    parser.add_argument("--goal-cache", type=str, default="",
                       help="Goal embedding cache path (pt). Recommended for eval consistency")
    parser.add_argument("--no-text-encoder", action="store_true",
                       help="Disable runtime text encoder (requires --goal-cache)")
    
    # Batch evaluation modes
    parser.add_argument("--eval-all-scaling", action="store_true",
                       help="Evaluate all scaling experiments")
    parser.add_argument("--eval-all-ablations", action="store_true",
                       help="Evaluate all ablation experiments")
    parser.add_argument("--eval-baselines", action="store_true",
                       help="Evaluate simple baselines (Random, Frequency)")
    parser.add_argument(
        "--baseline-names",
        type=str,
        default="",
        help=(
            "Optional comma-separated subset of baselines to evaluate when using --eval-baselines. "
            "Choices: random,frequency,gnn_baseline,strips_hgn,gpt2_planner,unigraph_style_nsp"
        ),
    )
    parser.add_argument("--gnn-checkpoint", type=str, default="results/gnn_baseline/final.pt",
                       help="Path to GNN baseline checkpoint for eval")
    parser.add_argument("--strips-checkpoint", type=str, default="results/strips_hgn/final.pt",
                       help="Path to STRIPS-HGN checkpoint for baseline eval")
    parser.add_argument("--gpt2-checkpoint", type=str, default="results/gpt2_planner/final.pt",
                       help="Path to GPT-2 planner checkpoint for baseline eval")
    parser.add_argument("--unigraph-style-checkpoint", type=str, default="results/unigraph_style_nsp/final.pt",
                       help="Path to UniGraph-style NSP checkpoint for baseline eval")
    parser.add_argument("--gpt2-model", type=str, default="gpt2",
                       help="GPT-2 model name (gpt2, gpt2-medium, gpt2-large)")
    parser.add_argument("--gpt2-hidden-dim", type=int, default=256,
                       help="Hidden dimension for GPT-2 planner head")
    parser.add_argument("--gpt2-unfreeze", action="store_true",
                       help="Unfreeze GPT-2 backbone during training (eval uses checkpoint)")
    parser.add_argument("--gnn-hidden-dim", type=int, default=128,
                       help="Hidden dimension for GNN baseline")
    parser.add_argument("--gnn-layers", type=int, default=3,
                       help="Number of GNN message passing layers")
    parser.add_argument("--scaling-dir", type=str, default="results/scaling/ckpts",
                       help="Directory with scaling checkpoints")
    parser.add_argument("--ablation-dir", type=str, default="results/ablations/ckpts",
                       help="Directory with ablation checkpoints")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED,
                       help=f"Random seed for reproducible evaluation (default: {DEFAULT_SEED})")
    parser.add_argument("--no-markdown", action="store_true",
                       help="Disable markdown comparison output")
    
    args = parser.parse_args()
    
    # Set seed FIRST to ensure all methods use same random state
    set_seed(args.seed)
    print(f"Random seed: {args.seed} (for reproducible evaluation)")
    
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    
    if args.no_text_encoder and not args.goal_cache:
        raise RuntimeError("--no-text-encoder requires --goal-cache")

    schema_cache_path = args.schema_cache.strip() if args.schema_cache else None
    goal_cache_path = args.goal_cache.strip() if args.goal_cache else None

    all_results = {
        '_metadata': {
            'seed': args.seed,
            'data_path': args.data,
            'samples': args.samples,
            'batch_size': args.batch_size,
            'device': args.device,
            'split': args.split,
            'val_ratio': args.val_ratio,
            'min_window_size': args.min_window_size,
            'max_window_size': args.max_window_size,
            'max_edges_per_state': args.max_edges_per_state,
            'schema_cache_path': schema_cache_path,
            'goal_cache_path': goal_cache_path,
            'no_text_encoder': bool(args.no_text_encoder),
            'checkpoint': args.checkpoint,
        }
    }
    
    if args.eval_all_scaling:
        print("="*60)
        print("Evaluating ALL Scaling Experiments")
        print("="*60)
        
        scale_names = ['tiny', 'little', 'small', 'base', 'large']
        for scale in scale_names:
            ckpt_dir = os.path.join(args.scaling_dir, f"scale_{scale}")
            checkpoints = find_checkpoints(ckpt_dir)
            
            if not checkpoints:
                print(f"[{scale}] No checkpoints found in {ckpt_dir}")
                continue
            
            # Use latest checkpoint
            ckpt_path = checkpoints[-1]
            print(f"\n[{scale}] Loading: {ckpt_path}")
            
            try:
                model, text_encoder = load_plangfm_model(
                    ckpt_path,
                    args.device,
                    schema_cache_path_override=schema_cache_path,
                    no_text_encoder=args.no_text_encoder,
                )
                # Reset seed before each model to ensure same samples
                set_seed(args.seed)
                results = evaluate_plangfm(
                    model, text_encoder, args.data, args.device,
                    num_samples=args.samples, batch_size=args.batch_size,
                    seed=args.seed,
                    split=args.split,
                    val_ratio=args.val_ratio,
                    min_window_size=args.min_window_size,
                    max_window_size=args.max_window_size,
                    max_edges_per_state=args.max_edges_per_state,
                    goal_cache_path=goal_cache_path,
                )
                all_results[f"scale_{scale}"] = results
                print_results(results, f"PlanGFM-{scale.capitalize()}")
                
                # Free memory
                del model, text_encoder
                torch.cuda.empty_cache()
            except Exception as e:
                print(f"[{scale}] Error: {e}")
                all_results[f"scale_{scale}"] = {'error': str(e)}
    
    elif args.eval_all_ablations:
        print("="*60)
        print("Evaluating ALL Ablation Experiments")
        print("="*60)
        
        ablation_names = ['ablation_no_richtext', 'ablation_no_temporal', 'ablation_no_semantic_nsp']
        for ablation in ablation_names:
            ckpt_dir = os.path.join(args.ablation_dir, ablation)
            checkpoints = find_checkpoints(ckpt_dir)
            
            if not checkpoints:
                print(f"[{ablation}] No checkpoints found")
                continue
            
            ckpt_path = checkpoints[-1]
            print(f"\n[{ablation}] Loading: {ckpt_path}")
            
            try:
                model, text_encoder = load_plangfm_model(ckpt_path, args.device)
                # Reset seed before each model to ensure same samples
                set_seed(args.seed)
                results = evaluate_plangfm(
                    model, text_encoder, args.data, args.device,
                    num_samples=args.samples, batch_size=args.batch_size,
                    seed=args.seed
                )
                all_results[ablation] = results
                print_results(results, ablation)
                
                del model, text_encoder
                torch.cuda.empty_cache()
            except Exception as e:
                print(f"[{ablation}] Error: {e}")
                all_results[ablation] = {'error': str(e)}
    
    elif args.eval_baselines:
        print("="*60)
        print("Evaluating Simple Baselines")
        print("="*60)
        
        try:
            # Reset seed for baselines too
            set_seed(args.seed)
            strips_ckpt = resolve_checkpoint(
                args.strips_checkpoint.strip() or "",
                ["results/strips_hgn/strips_hgn_nsp.pt"],
            ) or None
            gpt2_ckpt = resolve_checkpoint(
                args.gpt2_checkpoint.strip() or "",
                ["results/gpt2_planner/gpt2_planner.pt"],
            ) or None
            gnn_ckpt = resolve_checkpoint(
                args.gnn_checkpoint.strip() or "",
                [
                    "results/gnn_baseline/gnn_baseline.pt",
                    "results/fair_baselines/gnn_baseline/gnn_baseline.pt",
                ],
            ) or None
            unigraph_style_ckpt = resolve_checkpoint(
                args.unigraph_style_checkpoint.strip() or "",
                ["results/unigraph_style_nsp/unigraph_style_nsp.pt"],
            ) or None
            baseline_results = evaluate_baselines(
                args.data,
                args.device,
                num_samples=args.samples,
                batch_size=args.batch_size,
                seed=args.seed,
                split=args.split,
                val_ratio=args.val_ratio,
                min_window_size=args.min_window_size,
                max_window_size=args.max_window_size,
                max_edges_per_state=args.max_edges_per_state,
                gnn_checkpoint=gnn_ckpt,
                strips_checkpoint=strips_ckpt,
                gpt2_checkpoint=gpt2_ckpt,
                unigraph_style_checkpoint=unigraph_style_ckpt,
                gpt2_model_name=args.gpt2_model,
                gpt2_hidden_dim=args.gpt2_hidden_dim,
                gpt2_freeze_backbone=not args.gpt2_unfreeze,
                gnn_hidden_dim=args.gnn_hidden_dim,
                gnn_layers=args.gnn_layers,
                selected_baselines=[
                    item.strip() for item in args.baseline_names.split(",") if item.strip()
                ] or None,
            )
            all_results.update(baseline_results)
            
            for name, results in baseline_results.items():
                print_results(results, name.capitalize())
        except Exception as e:
            print(f"Baseline evaluation error: {e}")
            import traceback
            traceback.print_exc()
    
    elif args.checkpoint:
        print(f"Loading model from: {args.checkpoint}")
        model, text_encoder = load_plangfm_model(
            args.checkpoint,
            args.device,
            schema_cache_path_override=schema_cache_path,
            no_text_encoder=args.no_text_encoder,
        )
        
        # Reset seed to ensure reproducibility
        set_seed(args.seed)
        results = evaluate_plangfm(
            model, text_encoder, args.data, args.device,
            num_samples=args.samples, batch_size=args.batch_size,
            seed=args.seed,
            split=args.split,
            val_ratio=args.val_ratio,
            min_window_size=args.min_window_size,
            max_window_size=args.max_window_size,
            max_edges_per_state=args.max_edges_per_state,
            goal_cache_path=goal_cache_path,
        )
        all_results['model'] = results
        print_results(results, os.path.basename(args.checkpoint))
    
    else:
        parser.print_help()
        return
    
    # Save results
    with open(args.output, 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f"\nResults saved to: {args.output}")

    per_domain_dir = args.per_domain_output_dir.strip() if args.per_domain_output_dir else ""
    if per_domain_dir:
        default_name = os.path.splitext(os.path.basename(args.output))[0] if args.output else None
        exported = export_per_domain_eval_files(
            all_results,
            per_domain_dir,
            default_model_name=default_name,
        )
        if exported:
            print("Per-domain eval files written:")
            for path in exported:
                print(f"  - {path}")

    # Generate comparison table if multiple models
    if len(all_results) > 1 and not args.no_markdown:
        generate_comparison_table(all_results, args.output.replace('.json', '.md'))


def generate_comparison_table(all_results: Dict, output_path: str):
    """Generate Markdown comparison table."""
    with open(output_path, 'w') as f:
        f.write("# Evaluation Results Comparison\n\n")
        
        # Overall table
        f.write("## Overall Performance\n\n")
        f.write("| Model | NSP Loss | Accuracy | F1 |\n")
        f.write("|-------|----------|----------|----|\n")
        
        for model_name, results in all_results.items():
            if 'error' in results:
                f.write(f"| {model_name} | ERROR | - | - |\n")
                continue
            
            overall = results.get('overall', {})
            loss_display = overall.get('loss_nsp_bce', overall.get('loss_nsp', overall.get('loss', overall.get('loss_total'))))
            loss_display_str = f"{loss_display:.4f}" if isinstance(loss_display, (float, int)) else "-"
            acc = overall.get('accuracy', 0)
            f1_score = overall.get('f1', 0)
            f.write(f"| {model_name} | {loss_display_str} | {acc:.4f} | {f1_score:.4f} |\n")
        
        # By complexity table
        f.write("\n## Performance by Complexity\n\n")
        f.write("| Model | Easy | Medium | Hard |\n")
        f.write("|-------|------|--------|------|\n")
        
        for model_name, results in all_results.items():
            if 'error' in results:
                continue
            
            by_complexity = results.get('by_complexity', {})
            easy_agg = by_complexity.get('Easy', {}).get('aggregated', {})
            medium_agg = by_complexity.get('Medium', {}).get('aggregated', {})
            hard_agg = by_complexity.get('Hard', {}).get('aggregated', {})
            easy = easy_agg.get('loss_nsp_bce', easy_agg.get('loss_nsp', easy_agg.get('loss', easy_agg.get('loss_total', '-'))))
            medium = medium_agg.get('loss_nsp_bce', medium_agg.get('loss_nsp', medium_agg.get('loss', medium_agg.get('loss_total', '-'))))
            hard = hard_agg.get('loss_nsp_bce', hard_agg.get('loss_nsp', hard_agg.get('loss', hard_agg.get('loss_total', '-'))))
            
            easy_str = f"{easy:.4f}" if isinstance(easy, float) else easy
            medium_str = f"{medium:.4f}" if isinstance(medium, float) else medium
            hard_str = f"{hard:.4f}" if isinstance(hard, float) else hard
            
            f.write(f"| {model_name} | {easy_str} | {medium_str} | {hard_str} |\n")
    
    print(f"Comparison table saved to: {output_path}")


if __name__ == "__main__":
    main()
