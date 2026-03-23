"""
Baseline Comparison Plotting Module.

Generates comparison plots between different model configurations and baselines.
"""
import json
import os
from typing import Dict, List, Optional, Tuple

from .config import (
    PlotConfig,
    normalize_domain_name,
    normalize_method_name,
    load_domains_config,
    apply_plot_style,
)

try:
    import matplotlib.pyplot as plt
    import matplotlib
    matplotlib.use('Agg')
    import numpy as np
    HAS_PLOTTING = True
except ImportError:
    HAS_PLOTTING = False


def load_multiple_results(
    results_paths: Dict[str, str]
) -> Dict[str, Dict[str, Dict]]:
    """Load multiple evaluation results for comparison."""
    results = {}
    for name, path in results_paths.items():
        if os.path.exists(path):
            with open(path) as f:
                results[name] = json.load(f)
            print(f"Loaded results for {name}: {len(results[name])} domains")
        else:
            print(f"[Warning] Results file not found: {path}")
    return results


def plot_ablation_bar_chart(
    results_dict: Dict[str, Dict[str, Dict]],
    config: PlotConfig,
    output_dir: str,
) -> Optional[str]:
    """Plot ablation study as grouped bar chart."""
    if not HAS_PLOTTING:
        return None
    
    apply_plot_style()
    
    # Calculate average loss per model
    model_avgs = {}
    model_stds = {}
    for model, results in results_dict.items():
        losses = [r['mean_loss'] for r in results.values() if 'mean_loss' in r]
        if losses:
            model_avgs[model] = sum(losses) / len(losses)
            model_stds[model] = (sum((l - model_avgs[model])**2 for l in losses) / len(losses)) ** 0.5
    
    if not model_avgs:
        return None
    
    # Sort by average loss
    models = sorted(model_avgs.keys(), key=lambda m: model_avgs[m])
    avgs = [model_avgs[m] for m in models]
    stds = [model_stds[m] for m in models]
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    colors = plt.cm.viridis(np.linspace(0.2, 0.8, len(models)))
    
    x = range(len(models))
    bars = ax.bar(x, avgs, color=colors, alpha=0.8, edgecolor='black', linewidth=0.5)
    ax.errorbar(x, avgs, yerr=stds, fmt='none', ecolor='gray', capsize=5, alpha=0.7)
    
    display_models = [normalize_method_name(m, config) for m in models]
    ax.set_xticks(x)
    ax.set_xticklabels(display_models, rotation=30, ha='right', fontsize=11)
    ax.set_ylabel('Average NSP Loss', fontsize=12)
    ax.set_title('Ablation Study: Model Configuration Comparison', fontsize=14)
    ax.grid(True, alpha=0.3, axis='y')
    
    # Add value labels on bars
    for i, (bar, avg) in enumerate(zip(bars, avgs)):
        ax.annotate(f'{avg:.4f}', (bar.get_x() + bar.get_width()/2, bar.get_height()),
                   textcoords="offset points", xytext=(0, 5), ha='center', fontsize=9)
    
    plt.tight_layout()
    
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, f'ablation_comparison.{config.figure_format}')
    plt.savefig(output_path, dpi=config.figure_dpi, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")
    return output_path


def plot_training_curves(
    tensorboard_dirs: Dict[str, str],
    config: PlotConfig,
    output_dir: str,
    metric: str = "train_loss",
) -> Optional[str]:
    """Plot training curves from TensorBoard logs."""
    if not HAS_PLOTTING:
        return None
    
    try:
        from tensorboard.backend.event_processing import event_accumulator
    except ImportError:
        print("[Warning] tensorboard not installed, skipping training curves")
        return None
    
    apply_plot_style()
    
    fig, ax = plt.subplots(figsize=(12, 6))
    colors = plt.cm.Set1(np.linspace(0, 1, len(tensorboard_dirs)))
    
    for (name, log_dir), color in zip(tensorboard_dirs.items(), colors):
        if not os.path.isdir(log_dir):
            continue
        
        # Find event files
        event_files = []
        for f in os.listdir(log_dir):
            if f.startswith('events.out.tfevents'):
                event_files.append(os.path.join(log_dir, f))
        
        if not event_files:
            continue
        
        # Load events
        steps = []
        values = []
        
        for ef in sorted(event_files):
            ea = event_accumulator.EventAccumulator(ef)
            ea.Reload()
            
            if metric in ea.Tags().get('scalars', []):
                for event in ea.Scalars(metric):
                    steps.append(event.step)
                    values.append(event.value)
        
        if steps:
            # Sort by step
            sorted_data = sorted(zip(steps, values))
            steps, values = zip(*sorted_data)
            ax.plot(steps, values, label=name, color=color, linewidth=1.5, alpha=0.8)
    
    ax.set_xlabel('Training Step', fontsize=12)
    ax.set_ylabel('Loss', fontsize=12)
    ax.set_title(f'Training Curves: {metric}', fontsize=14)
    ax.legend(loc='upper right')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, f'training_curves.{config.figure_format}')
    plt.savefig(output_path, dpi=config.figure_dpi, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")
    return output_path


def plot_scaling_analysis(
    results_by_scale: Dict[str, Dict[str, Dict]],
    scale_labels: List[str],
    config: PlotConfig,
    output_dir: str,
    scale_type: str = "data",
) -> Optional[str]:
    """Plot scaling analysis (data or model size)."""
    if not HAS_PLOTTING:
        return None
    
    apply_plot_style()
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    scales = []
    avgs = []
    stds = []
    
    for scale in scale_labels:
        if scale not in results_by_scale:
            continue
        
        results = results_by_scale[scale]
        losses = [r['mean_loss'] for r in results.values() if 'mean_loss' in r]
        
        if losses:
            scales.append(scale)
            avgs.append(sum(losses) / len(losses))
            stds.append((sum((l - avgs[-1])**2 for l in losses) / len(losses)) ** 0.5)
    
    if not scales:
        return None
    
    x = range(len(scales))
    
    ax.errorbar(x, avgs, yerr=stds, fmt='o-', linewidth=2, markersize=8,
               capsize=5, color='#2ecc71', ecolor='gray')
    
    display_scales = [normalize_method_name(s, config) for s in scales]
    ax.set_xticks(x)
    ax.set_xticklabels(display_scales, fontsize=11)
    ax.set_ylabel('Average NSP Loss', fontsize=12)
    
    if scale_type == "data":
        ax.set_xlabel('Training Data Size', fontsize=12)
        ax.set_title('Data Scaling Analysis', fontsize=14)
    else:
        ax.set_xlabel('Model Size', fontsize=12)
        ax.set_title('Model Scaling Analysis', fontsize=14)
    
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, f'scaling_{scale_type}.{config.figure_format}')
    plt.savefig(output_path, dpi=config.figure_dpi, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")
    return output_path


def plot_zeroshot_comparison(
    seen_results: Dict[str, Dict],
    unseen_results: Dict[str, Dict],
    config: PlotConfig,
    output_dir: str,
) -> Optional[str]:
    """Plot zero-shot generalization comparison."""
    if not HAS_PLOTTING:
        return None
    
    apply_plot_style()
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Calculate averages
    seen_losses = [r['mean_loss'] for r in seen_results.values() if 'mean_loss' in r]
    unseen_losses = [r['mean_loss'] for r in unseen_results.values() if 'mean_loss' in r]
    
    seen_avg = sum(seen_losses) / len(seen_losses) if seen_losses else 0
    unseen_avg = sum(unseen_losses) / len(unseen_losses) if unseen_losses else 0
    
    seen_std = (sum((l - seen_avg)**2 for l in seen_losses) / len(seen_losses)) ** 0.5 if seen_losses else 0
    unseen_std = (sum((l - unseen_avg)**2 for l in unseen_losses) / len(unseen_losses)) ** 0.5 if unseen_losses else 0
    
    x = [0, 1]
    heights = [seen_avg, unseen_avg]
    errors = [seen_std, unseen_std]
    labels = ['Seen Domains', 'Unseen Domains']
    colors = ['#3498db', '#e74c3c']
    
    bars = ax.bar(x, heights, color=colors, alpha=0.8, edgecolor='black', linewidth=0.5)
    ax.errorbar(x, heights, yerr=errors, fmt='none', ecolor='gray', capsize=8, linewidth=2)
    
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=12)
    ax.set_ylabel('Average NSP Loss', fontsize=12)
    ax.set_title('Zero-Shot Generalization: Seen vs. Unseen Domains', fontsize=14)
    ax.grid(True, alpha=0.3, axis='y')
    
    # Add value labels
    for bar, height in zip(bars, heights):
        ax.annotate(f'{height:.4f}', (bar.get_x() + bar.get_width()/2, height),
                   textcoords="offset points", xytext=(0, 8), ha='center', fontsize=11, fontweight='bold')
    
    # Add domain counts
    ax.annotate(f'n={len(seen_losses)} domains', (0, 0.01), ha='center', fontsize=9)
    ax.annotate(f'n={len(unseen_losses)} domains', (1, 0.01), ha='center', fontsize=9)
    
    plt.tight_layout()
    
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, f'zeroshot_comparison.{config.figure_format}')
    plt.savefig(output_path, dpi=config.figure_dpi, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")
    return output_path


def generate_all_comparison_plots(
    results_paths: Dict[str, str],
    config: PlotConfig,
    output_dir: str,
) -> List[str]:
    """Generate all baseline comparison plots."""
    results_dict = load_multiple_results(results_paths)
    
    if not results_dict:
        print("No results loaded for comparison")
        return []
    
    outputs = []
    
    # Model comparison
    from .domain_analysis import plot_model_comparison
    domain_config = load_domains_config(config)
    path = plot_model_comparison(results_dict, domain_config, config, output_dir)
    if path:
        outputs.append(path)
    
    # Ablation bar chart
    path = plot_ablation_bar_chart(results_dict, config, output_dir)
    if path:
        outputs.append(path)
    
    return outputs
