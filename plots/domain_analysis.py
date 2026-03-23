"""
Per-Domain Evaluation Analysis Plotting Module.

Generates plots for analyzing model performance across different planning domains.
"""
import json
import os
from typing import Dict, List, Optional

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


def load_eval_results(results_path: str) -> Dict[str, Dict]:
    """Load evaluation results from JSON."""
    if not os.path.exists(results_path):
        print(f"[Warning] Results file not found: {results_path}")
        return {}
    with open(results_path) as f:
        return json.load(f)


def plot_difficulty_vs_loss(
    eval_results: Dict[str, Dict],
    domain_config: Dict[str, Dict],
    config: PlotConfig,
    output_dir: str,
    model_name: str = "model",
) -> Optional[str]:
    """Plot difficulty score vs NSP loss scatter plot."""
    if not HAS_PLOTTING:
        print("Skipping plot: matplotlib/numpy not available")
        return None
    
    apply_plot_style()
    
    domains, difficulties, losses = [], [], []
    
    for domain, result in eval_results.items():
        if 'error' in result or 'mean_loss' not in result:
            continue
        
        domain_key = normalize_domain_name(domain, config)
        cfg = domain_config.get(domain_key, {})
        difficulty = cfg.get('difficulty', 5.0)
        
        domains.append(domain_key)
        difficulties.append(difficulty)
        losses.append(result['mean_loss'])
    
    if not domains:
        print("No valid data points for difficulty vs loss plot")
        return None
    
    display_model_name = normalize_method_name(model_name, config)

    fig, ax = plt.subplots(figsize=(10, 6))
    
    scatter = ax.scatter(difficulties, losses, c=difficulties, cmap=config.colormap,
                        s=150, alpha=0.8, edgecolors='black', linewidths=0.5)
    
    for x, y, d in zip(difficulties, losses, domains):
        ax.annotate(d, (x, y), textcoords="offset points", 
                   xytext=(5, 5), fontsize=9, fontweight='bold')
    
    if len(difficulties) >= 3:
        z = np.polyfit(difficulties, losses, 1)
        p = np.poly1d(z)
        x_line = np.linspace(min(difficulties), max(difficulties), 100)
        
        # Calculate R²
        y_pred = p(difficulties)
        ss_res = sum((l - yp)**2 for l, yp in zip(losses, y_pred))
        ss_tot = sum((l - sum(losses)/len(losses))**2 for l in losses)
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0
        
        ax.plot(x_line, p(x_line), '--', color='#333', alpha=0.7, linewidth=2,
                label=f'Linear fit (R²={r2:.3f})')
    
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label('Difficulty Score', fontsize=11)
    
    ax.set_xlabel('Domain Difficulty', fontsize=12)
    ax.set_ylabel('NSP Loss', fontsize=12)
    ax.set_title(f'Domain Difficulty vs. NSP Loss ({display_model_name})', fontsize=14)
    ax.legend(loc='upper left')
    ax.grid(True, alpha=0.3)
    
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, f'difficulty_vs_loss_{model_name}.{config.figure_format}')
    plt.savefig(output_path, dpi=config.figure_dpi, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")
    return output_path


def plot_loss_distribution(
    eval_results: Dict[str, Dict],
    domain_config: Dict[str, Dict],
    config: PlotConfig,
    output_dir: str,
    model_name: str = "model",
) -> Optional[str]:
    """Plot NSP loss distribution bar chart."""
    if not HAS_PLOTTING:
        print("Skipping plot: matplotlib/numpy not available")
        return None
    
    apply_plot_style()
    
    data = []
    for domain, result in eval_results.items():
        if 'error' in result or 'mean_loss' not in result:
            continue
        
        domain_key = normalize_domain_name(domain, config)
        cfg = domain_config.get(domain_key, {})
        difficulty = cfg.get('difficulty', 5.0)
        
        data.append({
            'domain': domain_key,
            'loss': result['mean_loss'],
            'std': result.get('std_loss', 0),
            'difficulty': difficulty,
        })
    
    if not data:
        return None
    
    data.sort(key=lambda x: x['loss'])
    
    display_model_name = normalize_method_name(model_name, config)

    fig, ax = plt.subplots(figsize=(12, 6))
    
    x = range(len(data))
    losses = [d['loss'] for d in data]
    stds = [d['std'] for d in data]
    names = [d['domain'] for d in data]
    difficulties = [d['difficulty'] for d in data]
    
    colors = plt.cm.get_cmap(config.colormap)(np.array(difficulties) / 10.0)
    
    bars = ax.bar(x, losses, color=colors, alpha=0.8, edgecolor='black', linewidth=0.5)
    ax.errorbar(x, losses, yerr=stds, fmt='none', ecolor='gray', capsize=3, alpha=0.5)
    
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=45, ha='right', fontsize=10)
    ax.set_ylabel('NSP Loss', fontsize=12)
    ax.set_xlabel('Domain (sorted by loss →)', fontsize=12)
    ax.set_title(f'Per-Domain NSP Loss Distribution ({display_model_name})', fontsize=14)
    ax.grid(True, alpha=0.3, axis='y')
    
    sm = plt.cm.ScalarMappable(cmap=config.colormap, norm=plt.Normalize(0, 10))
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax)
    cbar.set_label('Difficulty', fontsize=11)
    
    plt.tight_layout()
    
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, f'loss_distribution_{model_name}.{config.figure_format}')
    plt.savefig(output_path, dpi=config.figure_dpi, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")
    return output_path


def plot_model_comparison(
    results_dict: Dict[str, Dict[str, Dict]],
    domain_config: Dict[str, Dict],
    config: PlotConfig,
    output_dir: str,
) -> Optional[str]:
    """Plot comparison of multiple models across domains."""
    if not HAS_PLOTTING:
        return None
    
    apply_plot_style()
    
    # Collect all domains
    all_domains = set()
    for results in results_dict.values():
        for domain in results.keys():
            if 'mean_loss' in results[domain]:
                all_domains.add(normalize_domain_name(domain, config))
    
    domains = sorted(all_domains, key=lambda d: domain_config.get(d, {}).get('difficulty', 5.0))
    models = list(results_dict.keys())
    
    if not domains or not models:
        return None
    
    fig, ax = plt.subplots(figsize=(14, 6))
    
    x = np.arange(len(domains))
    width = 0.8 / len(models)
    colors = plt.cm.Set2(np.linspace(0, 1, len(models)))
    
    for i, (model, results) in enumerate(results_dict.items()):
        losses = []
        for domain in domains:
            # Find matching domain in results
            loss = None
            for d, r in results.items():
                if normalize_domain_name(d, config) == domain and 'mean_loss' in r:
                    loss = r['mean_loss']
                    break
            losses.append(loss if loss is not None else 0)
        
        offset = (i - len(models) / 2 + 0.5) * width
        display_name = normalize_method_name(model, config)
        bars = ax.bar(x + offset, losses, width, label=display_name, color=colors[i], alpha=0.8)
    
    ax.set_xticks(x)
    ax.set_xticklabels(domains, rotation=45, ha='right')
    ax.set_ylabel('NSP Loss')
    ax.set_xlabel('Domain (sorted by difficulty →)')
    ax.set_title('Model Comparison: Per-Domain NSP Loss')
    ax.legend(loc='upper left')
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, f'model_comparison.{config.figure_format}')
    plt.savefig(output_path, dpi=config.figure_dpi, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")
    return output_path


def plot_stage_boxplot(
    eval_results: Dict[str, Dict],
    domain_config: Dict[str, Dict],
    config: PlotConfig,
    output_dir: str,
    model_name: str = "model",
) -> Optional[str]:
    """Plot box plot of losses by difficulty stage (Easy/Medium/Hard)."""
    if not HAS_PLOTTING:
        return None
    
    apply_plot_style()
    
    stages = {'Easy': [], 'Medium': [], 'Hard': []}
    
    for domain, result in eval_results.items():
        if 'error' in result or 'mean_loss' not in result:
            continue
        
        domain_key = normalize_domain_name(domain, config)
        cfg = domain_config.get(domain_key, {})
        difficulty = cfg.get('difficulty', 5.0)
        
        if difficulty < 3:
            stage = 'Easy'
        elif difficulty < 6:
            stage = 'Medium'
        else:
            stage = 'Hard'
        
        stages[stage].append(result['mean_loss'])
    
    fig, ax = plt.subplots(figsize=(8, 6))
    
    stage_names = ['Easy', 'Medium', 'Hard']
    stage_data = [stages[s] for s in stage_names]
    colors = ['#2ecc71', '#f39c12', '#e74c3c']
    
    bp = ax.boxplot(stage_data, labels=stage_names, patch_artist=True)
    
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    
    ax.set_ylabel('NSP Loss')
    ax.set_xlabel('Difficulty Stage')
    ax.set_title('NSP Loss Distribution by Difficulty Stage')
    ax.grid(True, alpha=0.3, axis='y')
    
    # Add sample counts
    for i, (stage, data) in enumerate(zip(stage_names, stage_data)):
        ax.annotate(f'n={len(data)}', (i + 1, max(data) if data else 0),
                   textcoords="offset points", xytext=(0, 5), ha='center', fontsize=9)
    
    plt.tight_layout()
    
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, f'stage_boxplot_{model_name}.{config.figure_format}')
    plt.savefig(output_path, dpi=config.figure_dpi, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")
    return output_path


def generate_all_domain_plots(
    eval_results_path: str,
    config: PlotConfig,
    output_dir: str,
    model_name: str = "model",
) -> List[str]:
    """Generate all domain analysis plots."""
    results = load_eval_results(eval_results_path)
    if not results:
        print(f"No results loaded from {eval_results_path}")
        return []
    
    domain_config = load_domains_config(config)
    
    outputs = []
    
    path = plot_difficulty_vs_loss(results, domain_config, config, output_dir, model_name)
    if path:
        outputs.append(path)
    
    path = plot_loss_distribution(results, domain_config, config, output_dir, model_name)
    if path:
        outputs.append(path)
    
    path = plot_stage_boxplot(results, domain_config, config, output_dir, model_name)
    if path:
        outputs.append(path)
    
    return outputs
