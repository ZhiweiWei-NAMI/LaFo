"""
LaTeX Table Generation Module.

Generates publication-ready LaTeX tables from evaluation results.
"""
import json
import os
from typing import Dict, List, Optional, Tuple

from .config import PlotConfig, normalize_domain_name, normalize_method_name, load_domains_config


def escape_latex(text: str) -> str:
    """Escape special LaTeX characters."""
    replacements = {
        '_': r'\_',
        '%': r'\%',
        '&': r'\&',
        '#': r'\#',
        '$': r'\$',
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    return text


def format_number(value: float, precision: int = 4) -> str:
    """Format a number with specified precision."""
    return f"{value:.{precision}f}"


def generate_domain_results_table(
    eval_results: Dict[str, Dict],
    domain_config: Dict[str, Dict],
    config: PlotConfig,
    output_path: str,
    caption: str = "Per-domain NSP evaluation results",
    label: str = "tab:domain-results",
) -> str:
    """Generate LaTeX table for per-domain results."""
    
    data = []
    for domain, result in eval_results.items():
        if 'error' in result or 'mean_loss' not in result:
            continue
        
        domain_key = normalize_domain_name(domain, config)
        cfg = domain_config.get(domain_key, {})
        difficulty = cfg.get('difficulty', 5.0)
        
        data.append({
            'domain': domain_key,
            'difficulty': difficulty,
            'loss': result['mean_loss'],
            'std': result.get('std_loss', 0),
            'samples': result.get('num_samples', 0),
        })
    
    data.sort(key=lambda x: x['difficulty'])
    
    # Build LaTeX table
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        r"\begin{tabular}{lcrrr}",
        r"\toprule",
        r"Domain & Difficulty & Loss & Std & Samples \\",
        r"\midrule",
    ]
    
    for d in data:
        domain_tex = escape_latex(d['domain'])
        lines.append(
            f"{domain_tex} & {d['difficulty']:.2f} & "
            f"{d['loss']:.{config.table_float_precision}f} & "
            f"{d['std']:.{config.table_float_precision}f} & "
            f"{d['samples']} \\\\"
        )
    
    # Add summary row
    if data:
        avg_loss = sum(d['loss'] for d in data) / len(data)
        lines.append(r"\midrule")
        lines.append(f"\\textbf{{Average}} & -- & \\textbf{{{avg_loss:.{config.table_float_precision}f}}} & -- & -- \\\\")
    
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ])
    
    latex_content = '\n'.join(lines)
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w') as f:
        f.write(latex_content)
    
    print(f"Saved LaTeX table: {output_path}")
    return latex_content


def generate_model_comparison_table(
    results_dict: Dict[str, Dict[str, Dict]],
    domain_config: Dict[str, Dict],
    config: PlotConfig,
    output_path: str,
    caption: str = "Model comparison across domains",
    label: str = "tab:model-comparison",
) -> str:
    """Generate LaTeX table comparing multiple models."""
    
    # Collect all domains
    all_domains = set()
    for results in results_dict.values():
        for domain in results.keys():
            if 'mean_loss' in results[domain]:
                all_domains.add(normalize_domain_name(domain, config))
    
    domains = sorted(all_domains, key=lambda d: domain_config.get(d, {}).get('difficulty', 5.0))
    models = list(results_dict.keys())
    
    if not domains or not models:
        return ""
    
    # Build header
    model_headers = ' & '.join([escape_latex(normalize_method_name(m, config)) for m in models])
    
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        r"\small",
        r"\begin{tabular}{l" + 'r' * len(models) + r"}",
        r"\toprule",
        f"Domain & {model_headers} \\\\",
        r"\midrule",
    ]
    
    # Build rows
    model_avgs = {m: [] for m in models}
    
    for domain in domains:
        row = [escape_latex(domain)]
        for model in models:
            results = results_dict[model]
            loss = None
            for d, r in results.items():
                if normalize_domain_name(d, config) == domain and 'mean_loss' in r:
                    loss = r['mean_loss']
                    break
            
            if loss is not None:
                row.append(f"{loss:.{config.table_float_precision}f}")
                model_avgs[model].append(loss)
            else:
                row.append("--")
        
        lines.append(' & '.join(row) + r" \\")
    
    # Add average row
    lines.append(r"\midrule")
    avg_row = [r"\textbf{Average}"]
    for model in models:
        if model_avgs[model]:
            avg = sum(model_avgs[model]) / len(model_avgs[model])
            avg_row.append(f"\\textbf{{{avg:.{config.table_float_precision}f}}}")
        else:
            avg_row.append("--")
    lines.append(' & '.join(avg_row) + r" \\")
    
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ])
    
    latex_content = '\n'.join(lines)
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w') as f:
        f.write(latex_content)
    
    print(f"Saved LaTeX table: {output_path}")
    return latex_content


def generate_ablation_table(
    results_dict: Dict[str, Dict[str, Dict]],
    config: PlotConfig,
    output_path: str,
    caption: str = "Ablation study results",
    label: str = "tab:ablation",
) -> str:
    """Generate LaTeX table for ablation study."""
    
    models = list(results_dict.keys())
    
    # Calculate average loss per model
    model_stats = {}
    for model, results in results_dict.items():
        losses = [r['mean_loss'] for r in results.values() if 'mean_loss' in r]
        if losses:
            model_stats[model] = {
                'avg': sum(losses) / len(losses),
                'min': min(losses),
                'max': max(losses),
                'count': len(losses),
            }
    
    if not model_stats:
        return ""
    
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"Configuration & Avg Loss & Min & Max & Domains \\",
        r"\midrule",
    ]
    
    # Sort by average loss (best first)
    sorted_models = sorted(model_stats.keys(), key=lambda m: model_stats[m]['avg'])
    
    for model in sorted_models:
        stats = model_stats[model]
        model_tex = escape_latex(normalize_method_name(model, config))
        lines.append(
            f"{model_tex} & {stats['avg']:.{config.table_float_precision}f} & "
            f"{stats['min']:.{config.table_float_precision}f} & "
            f"{stats['max']:.{config.table_float_precision}f} & "
            f"{stats['count']} \\\\"
        )
    
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ])
    
    latex_content = '\n'.join(lines)
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w') as f:
        f.write(latex_content)
    
    print(f"Saved LaTeX table: {output_path}")
    return latex_content


def generate_difficulty_table(
    domain_config: Dict[str, Dict],
    output_path: str,
    config: PlotConfig,
    caption: str = "Domain difficulty metrics",
    label: str = "tab:difficulty",
) -> str:
    """Generate LaTeX table of domain difficulty scores."""
    
    data = [
        {'name': name, 'difficulty': info['difficulty']}
        for name, info in domain_config.items()
    ]
    data.sort(key=lambda x: x['difficulty'])
    
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        r"\begin{tabular}{lrr}",
        r"\toprule",
        r"Domain & Difficulty & Stage \\",
        r"\midrule",
    ]
    
    for d in data:
        diff = d['difficulty']
        if diff < 3:
            stage = "Easy"
        elif diff < 6:
            stage = "Medium"
        else:
            stage = "Hard"
        
        lines.append(f"{escape_latex(d['name'])} & {diff:.2f} & {stage} \\\\")
    
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ])
    
    latex_content = '\n'.join(lines)
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w') as f:
        f.write(latex_content)
    
    print(f"Saved LaTeX table: {output_path}")
    return latex_content


def generate_markdown_table(
    eval_results: Dict[str, Dict],
    domain_config: Dict[str, Dict],
    config: PlotConfig,
    output_path: str,
) -> str:
    """Generate Markdown table (for README/documentation)."""
    
    data = []
    for domain, result in eval_results.items():
        if 'error' in result or 'mean_loss' not in result:
            continue
        
        domain_key = normalize_domain_name(domain, config)
        cfg = domain_config.get(domain_key, {})
        difficulty = cfg.get('difficulty', 5.0)
        
        data.append({
            'domain': domain_key,
            'difficulty': difficulty,
            'loss': result['mean_loss'],
            'std': result.get('std_loss', 0),
            'samples': result.get('num_samples', 0),
        })
    
    data.sort(key=lambda x: x['difficulty'])
    
    lines = [
        "# Domain Evaluation Results",
        "",
        "| Domain | Difficulty | NSP Loss | Std | Samples |",
        "|--------|------------|----------|-----|---------|",
    ]
    
    for d in data:
        lines.append(
            f"| {d['domain']} | {d['difficulty']:.2f} | "
            f"{d['loss']:.{config.table_float_precision}f} | "
            f"{d['std']:.{config.table_float_precision}f} | {d['samples']} |"
        )
    
    if data:
        avg_loss = sum(d['loss'] for d in data) / len(data)
        lines.append(f"\n**Average NSP Loss**: {avg_loss:.{config.table_float_precision}f}")
    
    content = '\n'.join(lines)
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w') as f:
        f.write(content)
    
    print(f"Saved Markdown table: {output_path}")
    return content
