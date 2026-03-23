"""
Planning Evaluation Analysis Plotting Module.

Generates publication-ready figures and flat summaries from planning
results JSON produced by scripts/eval_planning.py.
"""

import csv
import json
import os
from typing import Any, Dict, List, Optional, Tuple

from .config import (
    PlotConfig,
    apply_plot_style,
    normalize_heuristic_name,
    normalize_planning_domain_name,
)

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    HAS_PLOTTING = True
except ImportError:
    HAS_PLOTTING = False


def load_planning_results(results_path: str) -> Dict[str, Any]:
    """Load planning evaluation results JSON."""
    if not os.path.exists(results_path):
        print(f"[Warning] Planning results file not found: {results_path}")
        return {}
    with open(results_path) as f:
        return json.load(f)


def _collect_domains_heuristics(all_results: Dict[str, Any]) -> Tuple[List[str], List[str]]:
    """Collect domain and heuristic labels while preserving file order."""
    results = all_results.get("results", {})
    domains = list(results.keys())

    heuristics: List[str] = []
    seen = set()
    for domain in domains:
        for heuristic in results.get(domain, {}).keys():
            if heuristic not in seen:
                seen.add(heuristic)
                heuristics.append(heuristic)

    return domains, heuristics


def _metric_matrix(
    all_results: Dict[str, Any],
    domains: List[str],
    heuristics: List[str],
    metric_key: str,
):
    """Build metric matrix [heuristics, domains], missing values as NaN."""
    matrix = np.full((len(heuristics), len(domains)), np.nan, dtype=float)
    results = all_results.get("results", {})

    for i, heuristic in enumerate(heuristics):
        for j, domain in enumerate(domains):
            value = results.get(domain, {}).get(heuristic, {}).get(metric_key)
            if value is None:
                continue
            try:
                matrix[i, j] = float(value)
            except (TypeError, ValueError):
                continue

    return matrix


def plot_metric_heatmap(
    all_results: Dict[str, Any],
    domains: List[str],
    heuristics: List[str],
    metric_key: str,
    title: str,
    value_format: str,
    cmap: str,
    config: PlotConfig,
    output_dir: str,
    log_scale: bool = False,
) -> Optional[str]:
    """Plot one planning metric heatmap."""
    if not HAS_PLOTTING:
        print("Skipping plot: matplotlib/numpy not available")
        return None

    apply_plot_style()
    matrix = _metric_matrix(all_results, domains, heuristics, metric_key)
    display_matrix = matrix.copy()
    if log_scale:
        matrix = np.where(np.isnan(matrix), np.nan, np.log10(np.maximum(matrix, 1e-12)))
    masked = np.ma.masked_invalid(matrix)

    domain_labels = [normalize_planning_domain_name(d, config) for d in domains]
    heuristic_labels = [normalize_heuristic_name(h, config) for h in heuristics]

    fig_w = max(9.0, 1.2 * len(domains) + 3.5)
    fig_h = max(5.0, 0.45 * len(heuristics) + 2.5)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))

    im = ax.imshow(masked, aspect="auto", cmap=cmap)
    ax.set_xticks(np.arange(len(domains)))
    ax.set_xticklabels(domain_labels, rotation=25, ha="right")
    ax.set_yticks(np.arange(len(heuristics)))
    ax.set_yticklabels(heuristic_labels)
    ax.set_title(title)

    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            val = display_matrix[i, j]
            txt = "N/A" if np.isnan(val) else value_format.format(val)
            ax.text(j, i, txt, ha="center", va="center", fontsize=11, color="black")

    cbar = fig.colorbar(im, ax=ax)
    cbar.ax.tick_params(labelsize=11)
    if log_scale:
        cbar.set_label("log10 scale", fontsize=12)

    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, f"{metric_key}_heatmap.{config.figure_format}")
    plt.tight_layout()
    plt.savefig(output_path, dpi=config.figure_dpi, bbox_inches="tight")
    plt.close()
    print(f"Saved: {output_path}")
    return output_path


def _per_instance_vectors(
    all_results: Dict[str, Any],
    domains: List[str],
    heuristics: List[str],
    metric_key: str,
):
    """Return per-instance arrays: mean, lo, hi (95% CI) matrices [H, D]."""
    try:
        from scipy import stats as sp_stats
        _use_scipy = True
    except ImportError:
        _use_scipy = False

    n_h, n_d = len(heuristics), len(domains)
    means = np.full((n_h, n_d), np.nan)
    ci_lo = np.full((n_h, n_d), np.nan)
    ci_hi = np.full((n_h, n_d), np.nan)

    results = all_results.get("results", {})
    for i, heuristic in enumerate(heuristics):
        for j, domain in enumerate(domains):
            entry = results.get(domain, {}).get(heuristic, {})
            details = entry.get("details", [])
            vals = np.array(
                [d[metric_key] for d in details if d.get("success") and d.get(metric_key) is not None],
                dtype=float,
            )
            if len(vals) == 0:
                continue
            m = np.mean(vals)
            means[i, j] = m
            if len(vals) >= 2:
                se = np.std(vals, ddof=1) / np.sqrt(len(vals))
                if _use_scipy:
                    t_crit = sp_stats.t.ppf(0.975, df=len(vals) - 1)
                else:
                    t_crit = 1.96
                ci_lo[i, j] = m - t_crit * se
                ci_hi[i, j] = m + t_crit * se
            else:
                ci_lo[i, j] = m
                ci_hi[i, j] = m
    return means, ci_lo, ci_hi


def plot_nodes_by_domain(
    all_results: Dict[str, Any],
    domains: List[str],
    heuristics: List[str],
    config: PlotConfig,
    output_dir: str,
) -> Optional[str]:
    """Plot avg_nodes_expanded lines across domains for each heuristic with 95% CI bands."""
    if not HAS_PLOTTING:
        print("Skipping plot: matplotlib/numpy not available")
        return None

    apply_plot_style()
    means, ci_lo, ci_hi = _per_instance_vectors(
        all_results, domains, heuristics, "nodes_expanded",
    )
    domain_labels = [normalize_planning_domain_name(d, config) for d in domains]

    x = np.arange(len(domains))
    fig, ax = plt.subplots(figsize=(6.8, 4.2))

    target_labels = {"Blind", "GoalCount", "GPT2", "LaFo"}
    chosen = []
    seen_display = set()
    for i, heuristic in enumerate(heuristics):
        display_heuristic = normalize_heuristic_name(heuristic, config)
        if display_heuristic in target_labels and display_heuristic not in seen_display:
            chosen.append((i, heuristic, display_heuristic))
            seen_display.add(display_heuristic)

    if not chosen:
        chosen = [(i, h, normalize_heuristic_name(h, config)) for i, h in enumerate(heuristics)]

    for i, _raw, display_heuristic in chosen:
        y = means[i, :]
        if np.all(np.isnan(y)):
            continue
        lo = ci_lo[i, :]
        hi = ci_hi[i, :]
        line = ax.plot(x, y, marker="o", markersize=6.5, linewidth=2.2,
                       label=display_heuristic, alpha=0.95)
        color = line[0].get_color()
        valid = ~np.isnan(lo)
        ax.fill_between(x[valid], lo[valid], hi[valid], color=color, alpha=0.15)

    ax.set_xticks(x)
    ax.set_xticklabels(domain_labels, fontsize=13)
    ax.tick_params(axis="y", labelsize=13)
    ax.set_ylabel("Avg Nodes Expanded", fontsize=15)
    ax.set_xlabel("Difficulty Regime", fontsize=15)
    ax.set_title("Planning Efficiency by Difficulty Regime", fontsize=16, pad=10)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=12, ncol=2)

    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, f"avg_nodes_expanded_by_domain.{config.figure_format}")
    plt.tight_layout()
    plt.savefig(output_path, dpi=config.figure_dpi, bbox_inches="tight")
    plt.close()
    print(f"Saved: {output_path}")
    return output_path


def save_planning_summary_csv(
    all_results: Dict[str, Any],
    domains: List[str],
    heuristics: List[str],
    config: PlotConfig,
    output_dir: str,
) -> str:
    """Save flattened planning summary CSV for downstream paper tables."""
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "planning_summary.csv")

    results = all_results.get("results", {})
    with open(output_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "heuristic",
            "heuristic_display",
            "domain",
            "domain_display",
            "success_rate",
            "avg_nodes_expanded",
            "avg_plan_length",
            "avg_search_time",
            "n_problems",
            "total_successes",
        ])

        for domain in domains:
            for heuristic in heuristics:
                row = results.get(domain, {}).get(heuristic, {})
                writer.writerow([
                    heuristic,
                    normalize_heuristic_name(heuristic, config),
                    domain,
                    normalize_planning_domain_name(domain, config),
                    row.get("success_rate", ""),
                    row.get("avg_nodes_expanded", ""),
                    row.get("avg_plan_length", ""),
                    row.get("avg_search_time", ""),
                    row.get("n_problems", ""),
                    row.get("total_successes", ""),
                ])

    print(f"Saved: {output_path}")
    return output_path


def generate_all_planning_plots(
    eval_results_path: str,
    config: PlotConfig,
    output_dir: str,
) -> List[str]:
    """Generate all planning figures + summary CSV from one result JSON."""
    all_results = load_planning_results(eval_results_path)
    if not all_results:
        print(f"No planning results loaded from {eval_results_path}")
        return []

    domains, heuristics = _collect_domains_heuristics(all_results)
    if not domains or not heuristics:
        print("Planning results JSON does not contain usable domain/heuristic data")
        return []

    outputs: List[str] = []

    path = plot_metric_heatmap(
        all_results,
        domains,
        heuristics,
        metric_key="avg_nodes_expanded",
        title="Avg Nodes Expanded (lower is better)",
        value_format="{:.0f}",
        cmap="magma",
        config=config,
        output_dir=output_dir,
        log_scale=True,
    )
    if path:
        outputs.append(path)

    path = plot_metric_heatmap(
        all_results,
        domains,
        heuristics,
        metric_key="success_rate",
        title="Success Rate",
        value_format="{:.2f}",
        cmap="YlGn",
        config=config,
        output_dir=output_dir,
    )
    if path:
        outputs.append(path)

    path = plot_metric_heatmap(
        all_results,
        domains,
        heuristics,
        metric_key="avg_search_time",
        title="Avg Search Time (s)",
        value_format="{:.3f}",
        cmap="Blues",
        config=config,
        output_dir=output_dir,
        log_scale=True,
    )
    if path:
        outputs.append(path)

    path = plot_nodes_by_domain(all_results, domains, heuristics, config, output_dir)
    if path:
        outputs.append(path)

    outputs.append(save_planning_summary_csv(all_results, domains, heuristics, config, output_dir))

    return outputs
