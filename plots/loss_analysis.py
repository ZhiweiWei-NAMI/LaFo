"""
Loss Evaluation Analysis Plotting Module.

Core plotting logic for per-domain NSP loss analysis.
Script entrypoint is kept in scripts/plot_complexity_analysis.py.
"""

import json
import os
from typing import Dict, List

import yaml

from .config import PlotConfig

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    HAS_PLOTTING = True
except ImportError:
    HAS_PLOTTING = False


def load_domains_config(config_path: str) -> Dict[str, Dict]:
    """Load domain configuration with difficulty scores."""
    with open(config_path) as f:
        config = yaml.safe_load(f)

    domains = {}
    for d in config.get("domains", []):
        domains[d["name"]] = {
            "difficulty": d.get("complexity", d.get("difficulty", d.get("norm_score", 5.0))),
            "path": d.get("path", ""),
        }

    return domains


def load_eval_results(results_path: str) -> Dict[str, Dict]:
    """Load evaluation results from JSON."""
    with open(results_path) as f:
        return json.load(f)


def plot_difficulty_vs_loss(
    eval_results: Dict[str, Dict],
    domain_config: Dict[str, Dict],
    output_dir: str,
):
    """Plot difficulty score vs NSP loss scatter plot."""
    if not HAS_PLOTTING:
        print("Skipping plot: matplotlib/numpy not available")
        return

    domains: List[str] = []
    difficulties: List[float] = []
    losses: List[float] = []

    name_map = {"visitall-opt11-strips": "visitall", "logistics98": "logistics"}

    for domain, result in eval_results.items():
        if "error" in result or "mean_loss" not in result:
            continue

        domain_key = name_map.get(domain, domain)
        cfg = domain_config.get(domain_key, {})
        difficulty = cfg.get("difficulty", 5.0)

        domains.append(domain_key)
        difficulties.append(difficulty)
        losses.append(result["mean_loss"])

    if not domains:
        print("No valid data points for plotting")
        return

    fig, ax = plt.subplots(figsize=(10, 6))

    scatter = ax.scatter(
        difficulties,
        losses,
        c=difficulties,
        cmap="RdYlGn_r",
        s=150,
        alpha=0.8,
        edgecolors="black",
        linewidths=0.5,
    )

    for x, y, d in zip(difficulties, losses, domains):
        ax.annotate(d, (x, y), textcoords="offset points", xytext=(5, 5), fontsize=9, fontweight="bold")

    if len(difficulties) >= 3:
        z = np.polyfit(difficulties, losses, 1)
        p = np.poly1d(z)
        x_line = np.linspace(min(difficulties), max(difficulties), 100)
        ax.plot(x_line, p(x_line), "--", color="#333", alpha=0.7, linewidth=2, label="Linear fit")

    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label("Difficulty Score", fontsize=11)

    ax.set_xlabel("Domain Difficulty", fontsize=12)
    ax.set_ylabel("NSP Loss", fontsize=12)
    ax.set_title("Domain Difficulty vs. NSP Loss", fontsize=14)
    ax.legend(loc="upper left")
    ax.grid(True, alpha=0.3)

    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "difficulty_vs_loss.png")
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {output_path}")


def plot_loss_distribution(
    eval_results: Dict[str, Dict],
    domain_config: Dict[str, Dict],
    output_dir: str,
):
    """Plot NSP loss distribution with difficulty color gradient."""
    if not HAS_PLOTTING:
        print("Skipping plot: matplotlib/numpy not available")
        return

    name_map = {"visitall-opt11-strips": "visitall", "logistics98": "logistics"}

    data = []
    for domain, result in eval_results.items():
        if "error" in result or "mean_loss" not in result:
            continue

        domain_key = name_map.get(domain, domain)
        cfg = domain_config.get(domain_key, {})
        difficulty = cfg.get("difficulty", 5.0)

        data.append(
            {
                "domain": domain_key,
                "loss": result["mean_loss"],
                "std": result.get("std_loss", 0),
                "difficulty": difficulty,
                "samples": result.get("num_samples", 0),
            }
        )

    data.sort(key=lambda x: x["loss"])
    if not data:
        print("No valid data points for plotting")
        return

    fig, ax = plt.subplots(figsize=(12, 6))

    x = range(len(data))
    losses = [d["loss"] for d in data]
    stds = [d["std"] for d in data]
    names = [d["domain"] for d in data]
    difficulties = [d["difficulty"] for d in data]

    colors = plt.cm.RdYlGn_r(np.array(difficulties) / 10.0)

    ax.bar(x, losses, color=colors, alpha=0.8, edgecolor="black", linewidth=0.5)
    ax.errorbar(x, losses, yerr=stds, fmt="none", ecolor="gray", capsize=3, alpha=0.5)

    ax.set_xticks(list(x))
    ax.set_xticklabels(names, rotation=45, ha="right", fontsize=10)
    ax.set_ylabel("NSP Loss", fontsize=12)
    ax.set_xlabel("Domain (sorted by loss ->)", fontsize=12)
    ax.set_title("Per-Domain NSP Loss Distribution", fontsize=14)
    ax.grid(True, alpha=0.3, axis="y")

    sm = plt.cm.ScalarMappable(cmap="RdYlGn_r", norm=plt.Normalize(0, 10))
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax)
    cbar.set_label("Difficulty", fontsize=11)

    plt.tight_layout()

    output_path = os.path.join(output_dir, "loss_distribution.png")
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {output_path}")


def plot_domain_summary(
    eval_results: Dict[str, Dict],
    domain_config: Dict[str, Dict],
    output_dir: str,
):
    """Plot summary table as a figure."""
    if not HAS_PLOTTING:
        print("Skipping plot: matplotlib/numpy not available")
        return

    name_map = {"visitall-opt11-strips": "visitall", "logistics98": "logistics"}

    data = []
    for domain, result in eval_results.items():
        if "error" in result or "mean_loss" not in result:
            continue

        domain_key = name_map.get(domain, domain)
        cfg = domain_config.get(domain_key, {})
        difficulty = cfg.get("difficulty", 5.0)

        data.append(
            {
                "domain": domain_key,
                "loss": result["mean_loss"],
                "difficulty": difficulty,
                "samples": result.get("num_samples", 0),
            }
        )

    data.sort(key=lambda x: x["difficulty"])

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.axis("off")

    table_data = [["Domain", "Difficulty", "NSP Loss", "Samples"]]
    for d in data:
        table_data.append(
            [
                d["domain"],
                f"{d['difficulty']:.2f}",
                f"{d['loss']:.4f}",
                str(d["samples"]),
            ]
        )

    table = ax.table(
        cellText=table_data,
        loc="center",
        cellLoc="center",
        colWidths=[0.25, 0.2, 0.2, 0.15],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1.2, 1.8)

    for j in range(4):
        table[(0, j)].set_facecolor("#4a90d9")
        table[(0, j)].set_text_props(color="white", fontweight="bold")

    for i, d in enumerate(data, 1):
        color = plt.cm.RdYlGn_r(d["difficulty"] / 10.0)
        for j in range(4):
            table[(i, j)].set_facecolor((*color[:3], 0.3))

    ax.set_title("Domain Evaluation Summary", fontsize=14, fontweight="bold", pad=20)
    plt.tight_layout()

    output_path = os.path.join(output_dir, "domain_summary.png")
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {output_path}")


def generate_difficulty_table(
    domain_config: Dict[str, Dict],
    eval_results: Dict[str, Dict],
    output_dir: str,
):
    """Generate markdown table of domain difficulty and loss metrics."""
    os.makedirs(output_dir, exist_ok=True)

    output_path = os.path.join(output_dir, "difficulty_table.md")

    name_map = {"visitall-opt11-strips": "visitall", "logistics98": "logistics"}

    data = []
    for domain, result in eval_results.items():
        if "error" in result or "mean_loss" not in result:
            continue

        domain_key = name_map.get(domain, domain)
        cfg = domain_config.get(domain_key, {})
        difficulty = cfg.get("difficulty", 5.0)

        data.append(
            {
                "domain": domain_key,
                "difficulty": difficulty,
                "loss": result["mean_loss"],
                "samples": result.get("num_samples", 0),
            }
        )

    data.sort(key=lambda x: x["difficulty"])

    with open(output_path, "w") as f:
        f.write("# Domain Difficulty Metrics\n\n")
        f.write("Difficulty scores are derived from empirical NSP loss values.\n\n")
        f.write("| Domain | Difficulty | NSP Loss | Samples |\n")
        f.write("|--------|------------|----------|--------|\n")
        for d in data:
            f.write(f"| {d['domain']} | {d['difficulty']:.2f} | {d['loss']:.4f} | {d['samples']} |\n")

        avg_loss = sum(d["loss"] for d in data) / len(data) if data else 0
        f.write(f"\n**Average NSP Loss**: {avg_loss:.4f}\n")

    print(f"Saved: {output_path}")


def generate_all_loss_outputs(
    eval_results_path: str,
    domains_config_path: str,
    output_dir: str,
) -> List[str]:
    """Generate all loss-analysis outputs."""
    print(f"Loading eval results from: {eval_results_path}")
    eval_results = load_eval_results(eval_results_path)

    print(f"Loading domain config from: {domains_config_path}")
    domain_config = load_domains_config(domains_config_path)

    os.makedirs(output_dir, exist_ok=True)

    plot_difficulty_vs_loss(eval_results, domain_config, output_dir)
    plot_loss_distribution(eval_results, domain_config, output_dir)
    plot_domain_summary(eval_results, domain_config, output_dir)
    generate_difficulty_table(domain_config, eval_results, output_dir)

    outputs = [
        os.path.join(output_dir, "difficulty_vs_loss.png"),
        os.path.join(output_dir, "loss_distribution.png"),
        os.path.join(output_dir, "domain_summary.png"),
        os.path.join(output_dir, "difficulty_table.md"),
    ]
    return [p for p in outputs if os.path.exists(p)]


def generate_all_loss_outputs_with_config(
    eval_results_path: str,
    config: PlotConfig,
    output_dir: str,
) -> List[str]:
    """Convenience wrapper using PlotConfig for domain-config resolution."""
    domains_cfg = config.resolve_path(config.domains_config)
    return generate_all_loss_outputs(eval_results_path, domains_cfg, output_dir)
