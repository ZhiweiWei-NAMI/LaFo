#!/usr/bin/env python3
"""
PlanGFM Unified Plotting System - Main Entry Point.

Single entry point for generating all publication-ready figures and LaTeX tables.
Supports multiple tasks through CLI or programmatic API.

Usage:
    # Generate all outputs
    python -m plots.main --all --output plots/output/
    
    # Specific tasks
    python -m plots.main --task domain --eval-results results/per_domain_eval.json
    python -m plots.main --task comparison --results-dir results/
    python -m plots.main --task latex --eval-results results/per_domain_eval.json
    
    # List available tasks
    python -m plots.main --list-tasks
"""
import argparse
import json
import os
import sys
from typing import Dict, List, Optional

from .config import PlotConfig, load_config, load_domains_config
from .domain_analysis import (
    generate_all_domain_plots,
    load_eval_results,
    plot_model_comparison,
)
from .latex_tables import (
    generate_domain_results_table,
    generate_model_comparison_table,
    generate_ablation_table,
    generate_difficulty_table,
    generate_markdown_table,
)
from .baseline_comparison import (
    generate_all_comparison_plots,
    load_multiple_results,
    plot_ablation_bar_chart,
    plot_training_curves,
)


AVAILABLE_TASKS = {
    'domain': 'Per-domain evaluation plots (difficulty vs loss, distribution, etc.)',
    'comparison': 'Model comparison plots (ablation, baselines)',
    'latex': 'LaTeX table generation',
    'markdown': 'Markdown table generation',
    'training': 'Training curves from TensorBoard logs',
    'all': 'Generate all available outputs',
}


def find_eval_results(config: PlotConfig) -> Dict[str, str]:
    """Automatically find evaluation result files."""
    results_dir = config.resolve_path(config.eval_results_dir)
    results = {}
    
    if not os.path.isdir(results_dir):
        return results
    
    for f in os.listdir(results_dir):
        if f.endswith('.json') and 'eval' in f.lower():
            name = f.replace('.json', '').replace('_eval', '').replace('per_domain_', '')
            results[name] = os.path.join(results_dir, f)
    
    # Also check for standard named files
    standard_names = {
        'base': 'per_domain_eval_base.json',
        'lora': 'per_domain_eval_lora.json', 
        'hyperbolic': 'per_domain_eval_hyperbolic.json',
        'nocurr': 'per_domain_eval_nocurr.json',
    }
    
    for name, filename in standard_names.items():
        path = os.path.join(results_dir, filename)
        if os.path.exists(path) and name not in results:
            results[name] = path
    
    return results


def find_tensorboard_dirs(config: PlotConfig) -> Dict[str, str]:
    """Find TensorBoard log directories."""
    runs_dir = config.resolve_path('runs')
    dirs = {}
    
    if not os.path.isdir(runs_dir):
        return dirs
    
    for d in os.listdir(runs_dir):
        path = os.path.join(runs_dir, d)
        if os.path.isdir(path):
            # Check if it contains event files
            for f in os.listdir(path):
                if f.startswith('events.out.tfevents'):
                    dirs[d] = path
                    break
    
    return dirs


def run_domain_task(
    config: PlotConfig,
    eval_results_path: Optional[str] = None,
    model_name: str = "model",
) -> List[str]:
    """Run per-domain analysis task."""
    output_dir = config.get_output_subdir('domain')
    
    if eval_results_path:
        resolved_name = model_name
        if resolved_name == "model":
            base = os.path.basename(eval_results_path)
            if base.startswith('per_domain_eval_') and base.endswith('.json'):
                resolved_name = base[len('per_domain_eval_'):-len('.json')]
            elif base.endswith('.json'):
                resolved_name = base[:-len('.json')]
        return generate_all_domain_plots(eval_results_path, config, output_dir, resolved_name)
    
    # Try to find results automatically
    results_files = find_eval_results(config)
    outputs = []
    
    if not results_files:
        print("[Warning] No evaluation results found. Run eval_per_domain.py first.")
        return outputs
    
    for name, path in results_files.items():
        outputs.extend(generate_all_domain_plots(path, config, output_dir, name))
    
    return outputs


def run_comparison_task(
    config: PlotConfig,
    results_dir: Optional[str] = None,
) -> List[str]:
    """Run model comparison task."""
    output_dir = config.get_output_subdir('comparison')
    
    if results_dir:
        results_paths = {}
        for f in os.listdir(results_dir):
            if f.endswith('.json'):
                name = f.replace('.json', '').replace('_eval', '').replace('per_domain_', '')
                results_paths[name] = os.path.join(results_dir, f)
    else:
        results_paths = find_eval_results(config)
    
    if not results_paths:
        print("[Warning] No results found for comparison.")
        return []
    
    return generate_all_comparison_plots(results_paths, config, output_dir)


def run_latex_task(
    config: PlotConfig,
    eval_results_path: Optional[str] = None,
) -> List[str]:
    """Run LaTeX table generation task."""
    output_dir = config.get_output_subdir('tables')
    outputs = []
    
    domain_config = load_domains_config(config)
    
    # Generate difficulty table (always possible)
    path = os.path.join(output_dir, 'difficulty.tex')
    generate_difficulty_table(domain_config, path, config)
    outputs.append(path)
    
    # Find results
    results_files = find_eval_results(config)
    if eval_results_path:
        results_files = {'model': eval_results_path}
    
    if not results_files:
        print("[Warning] No evaluation results found for tables.")
        return outputs
    
    # Single model table
    for name, path in results_files.items():
        results = load_eval_results(path)
        if results:
            out_path = os.path.join(output_dir, f'domain_results_{name}.tex')
            generate_domain_results_table(
                results, domain_config, config, out_path,
                caption=f"Per-domain NSP evaluation results ({name})",
                label=f"tab:domain-results-{name}",
            )
            outputs.append(out_path)
    
    # Comparison table if multiple models
    if len(results_files) > 1:
        results_dict = load_multiple_results(results_files)
        out_path = os.path.join(output_dir, 'model_comparison.tex')
        generate_model_comparison_table(
            results_dict, domain_config, config, out_path,
        )
        outputs.append(out_path)
        
        # Ablation table
        out_path = os.path.join(output_dir, 'ablation.tex')
        generate_ablation_table(results_dict, config, out_path)
        outputs.append(out_path)
    
    return outputs


def run_markdown_task(
    config: PlotConfig,
    eval_results_path: Optional[str] = None,
) -> List[str]:
    """Run Markdown table generation task."""
    output_dir = config.get_output_subdir('tables')
    outputs = []
    
    domain_config = load_domains_config(config)
    
    results_files = find_eval_results(config)
    if eval_results_path:
        results_files = {'model': eval_results_path}
    
    for name, path in results_files.items():
        results = load_eval_results(path)
        if results:
            out_path = os.path.join(output_dir, f'results_{name}.md')
            generate_markdown_table(results, domain_config, config, out_path)
            outputs.append(out_path)
    
    return outputs


def run_training_task(config: PlotConfig) -> List[str]:
    """Run training curves task."""
    output_dir = config.get_output_subdir('training')
    
    tb_dirs = find_tensorboard_dirs(config)
    if not tb_dirs:
        print("[Warning] No TensorBoard logs found in runs/")
        return []
    
    outputs = []
    path = plot_training_curves(tb_dirs, config, output_dir)
    if path:
        outputs.append(path)
    
    return outputs


def run_all_plots(config: PlotConfig) -> Dict[str, List[str]]:
    """Run all plotting tasks."""
    results = {}
    
    print("\n" + "="*60)
    print("PlanGFM Unified Plotting System")
    print("="*60)
    
    print("\n[1/5] Generating per-domain analysis plots...")
    results['domain'] = run_domain_task(config)
    
    print("\n[2/5] Generating model comparison plots...")
    results['comparison'] = run_comparison_task(config)
    
    print("\n[3/5] Generating LaTeX tables...")
    results['latex'] = run_latex_task(config)
    
    print("\n[4/5] Generating Markdown tables...")
    results['markdown'] = run_markdown_task(config)
    
    print("\n[5/5] Generating training curves...")
    results['training'] = run_training_task(config)
    
    # Summary
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    
    total = 0
    for task, outputs in results.items():
        count = len(outputs)
        total += count
        print(f"  {task}: {count} files generated")
    
    print(f"\nTotal: {total} files generated")
    print(f"Output directory: {config.resolve_path(config.output_dir)}")
    
    return results


def main():
    parser = argparse.ArgumentParser(
        description="PlanGFM Unified Plotting System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python -m plots.main --all
    python -m plots.main --task domain --eval-results results/per_domain_eval.json
    python -m plots.main --task latex --output plots/output/
        """,
    )
    
    parser.add_argument("--task", type=str, choices=list(AVAILABLE_TASKS.keys()),
                       help="Specific task to run")
    parser.add_argument("--all", action="store_true",
                       help="Run all tasks")
    parser.add_argument("--list-tasks", action="store_true",
                       help="List available tasks")
    
    parser.add_argument("--eval-results", type=str,
                       help="Path to evaluation results JSON")
    parser.add_argument("--model-name", type=str, default="model",
                       help="Model name used in domain-plot labels/filenames")
    parser.add_argument("--results-dir", type=str,
                       help="Directory containing multiple result files")
    parser.add_argument("--output", type=str, default="plots/output",
                       help="Output directory")
    parser.add_argument("--config", type=str,
                       help="Path to configuration YAML file")
    
    parser.add_argument("--dpi", type=int, default=150,
                       help="Figure DPI")
    parser.add_argument("--format", type=str, default="png",
                       choices=["png", "pdf", "svg"],
                       help="Output figure format")
    
    args = parser.parse_args()
    
    if args.list_tasks:
        print("\nAvailable tasks:")
        for name, desc in AVAILABLE_TASKS.items():
            print(f"  {name:15} {desc}")
        return
    
    if not args.task and not args.all:
        parser.print_help()
        print("\n[Error] Please specify --task or --all")
        sys.exit(1)
    
    # Load configuration
    config = load_config(args.config)
    config.output_dir = args.output
    config.figure_dpi = args.dpi
    config.figure_format = args.format
    
    # Run tasks
    if args.all:
        run_all_plots(config)
    elif args.task == 'domain':
        run_domain_task(config, args.eval_results, args.model_name)
    elif args.task == 'comparison':
        run_comparison_task(config, args.results_dir)
    elif args.task == 'latex':
        run_latex_task(config, args.eval_results)
    elif args.task == 'markdown':
        run_markdown_task(config, args.eval_results)
    elif args.task == 'training':
        run_training_task(config)


if __name__ == "__main__":
    main()
