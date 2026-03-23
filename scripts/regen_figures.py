#!/usr/bin/env python3
"""
Regenerate corrected domain-analysis and ablation figures for the paper.

Outputs:
  pdf/figures/domain/difficulty_vs_loss_scale_base.pdf
  pdf/figures/domain/loss_distribution_scale_base.pdf
  pdf/figures/comparison/ablation_domain_grid.pdf   (9 domains + 1 overall)
"""
import json
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from plots.config import PlotConfig, load_domains_config

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ── helpers ──────────────────────────────────────────────────────────────
DOMAIN_ORDER = [
    "logistics", "driverlog", "zenotravel",
    "ferry", "gripper", "satellite",
    "rovers", "grid", "visitall",
]

VARIANT_FILES = {
    "scale_base":           "Full LaFo",
    "ablation_no_richtext": "w/o rich schema text",
    "ablation_no_temporal": "w/o temporal module",
    "ablation_base_bge":    "w/o LoRA alignment",
}

SCALE_FILES = {
    "scale_tiny":  "Tiny",
    "scale_little": "Little",
    "scale_small": "Small",
    "scale_base":  "Base",
    "scale_large": "Large",
}


def load_eval(name):
    path = os.path.join(PROJECT, "results", "eval", f"{name}.json")
    with open(path) as f:
        data = json.load(f)
    m = data["model"]
    per_domain = {}
    for d, stats in m["per_domain"].items():
        per_domain[d] = stats["loss"]
    overall = m["overall"]["loss"]
    return per_domain, overall


def get_difficulty_map():
    config = PlotConfig()
    dc = load_domains_config(config)
    return {name: info["difficulty"] for name, info in dc.items()}


# ── 1. Difficulty vs. NSP BCE (corrected) ────────────────────────────────
def plot_difficulty_vs_loss(output_path):
    diff_map = get_difficulty_map()
    per_domain, _ = load_eval("scale_base")

    domains, difficulties, losses = [], [], []
    for d in DOMAIN_ORDER:
        if d in per_domain and d in diff_map:
            domains.append(d)
            difficulties.append(diff_map[d])
            losses.append(per_domain[d])

    fig, ax = plt.subplots(figsize=(10, 6))
    scatter = ax.scatter(
        difficulties, losses,
        c=difficulties, cmap="RdYlGn_r",
        s=150, alpha=0.8, edgecolors="black", linewidths=0.5,
    )
    for x, y, d in zip(difficulties, losses, domains):
        ax.annotate(d, (x, y), textcoords="offset points",
                    xytext=(5, 5), fontsize=12, fontweight="bold")

    if len(difficulties) >= 3:
        z = np.polyfit(difficulties, losses, 1)
        p = np.poly1d(z)
        x_line = np.linspace(min(difficulties), max(difficulties), 100)
        y_pred = p(np.array(difficulties))
        ss_res = np.sum((np.array(losses) - y_pred) ** 2)
        ss_tot = np.sum((np.array(losses) - np.mean(losses)) ** 2)
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0
        ax.plot(x_line, p(x_line), "--", color="#333", alpha=0.7, linewidth=2,
                label=f"Linear fit (R²={r2:.3f})")

    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label("Difficulty Score", fontsize=13)
    ax.set_xlabel("Domain Difficulty", fontsize=14)
    ax.set_ylabel("NSP BCE Loss", fontsize=14)
    ax.set_title("Domain Difficulty vs. NSP BCE (LaFo-Base)", fontsize=16)
    ax.legend(loc="upper left")
    ax.grid(True, alpha=0.3)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {output_path}")


# ── 2. Loss distribution bar chart (corrected) ──────────────────────────
def plot_loss_distribution(output_path):
    diff_map = get_difficulty_map()
    per_domain, _ = load_eval("scale_base")

    data = []
    for d in DOMAIN_ORDER:
        if d in per_domain:
            data.append({
                "domain": d,
                "loss": per_domain[d],
                "difficulty": diff_map.get(d, 5.0),
            })
    data.sort(key=lambda x: x["loss"])

    fig, ax = plt.subplots(figsize=(12, 6))
    x = range(len(data))
    losses = [d["loss"] for d in data]
    names = [d["domain"] for d in data]
    difficulties = [d["difficulty"] for d in data]

    colors = plt.cm.RdYlGn_r(np.array(difficulties) / 10.0)
    ax.bar(x, losses, color=colors, alpha=0.8, edgecolor="black", linewidth=0.5)
    ax.set_xticks(list(x))
    ax.set_xticklabels(names, rotation=45, ha="right", fontsize=14)
    ax.set_ylabel("NSP BCE Loss", fontsize=16)
    ax.set_xlabel("Domain (sorted by loss \u2192)", fontsize=16)
    ax.set_title("Per-Domain NSP Loss Distribution (LaFo-Base)", fontsize=18)
    ax.grid(True, alpha=0.3, axis="y")

    sm = plt.cm.ScalarMappable(cmap="RdYlGn_r", norm=plt.Normalize(0, 10))
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax)
    cbar.set_label("Difficulty", fontsize=15)
    plt.tight_layout()

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {output_path}")


# ── 3. Ablation domain grid (9 domains + 1 overall) ─────────────────────
def plot_ablation_domain_grid(output_path):
    """10-subplot grid: one bar chart per domain + overall."""
    # Load all variants
    all_data = {}  # variant -> {domain: loss, "overall": loss}
    for key, label in {**VARIANT_FILES, **SCALE_FILES}.items():
        try:
            pd, ov = load_eval(key)
            all_data[key] = {**pd, "overall": ov}
        except FileNotFoundError:
            print(f"  [skip] {key} not found")

    # We show ablation variants only (no scaling)
    show_keys = list(VARIANT_FILES.keys())
    show_labels = dict(VARIANT_FILES)
    # Filter to available
    show_keys = [k for k in show_keys if k in all_data]

    subplots = DOMAIN_ORDER + ["overall"]
    n = len(subplots)
    ncols = 5
    nrows = (n + ncols - 1) // ncols

    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 3.5 * nrows),
                             sharey=False)
    axes_flat = axes.flatten()

    colors = plt.cm.Set2(np.linspace(0, 0.9, len(show_keys)))

    for idx, domain in enumerate(subplots):
        ax = axes_flat[idx]
        vals = []
        labels = []
        for k in show_keys:
            v = all_data[k].get(domain, None)
            if v is not None:
                vals.append(v)
                labels.append(show_labels[k])
            else:
                vals.append(0)
                labels.append(show_labels[k])

        x = np.arange(len(vals))
        bars = ax.bar(x, vals, color=colors[:len(vals)], alpha=0.85,
                      edgecolor="black", linewidth=0.4)
        for xi, v in zip(x, vals):
            ax.text(xi, v + 0.005, f"{v:.3f}", ha="center", fontsize=9,
                    rotation=0)

        title = domain.capitalize() if domain != "overall" else "Overall"
        ax.set_title(title, fontsize=13, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=40, ha="right", fontsize=9)
        ax.set_ylim(0, max(vals) * 1.18 if vals else 1)
        ax.grid(True, alpha=0.2, axis="y")

    # Hide unused axes
    for idx in range(len(subplots), len(axes_flat)):
        axes_flat[idx].set_visible(False)

    fig.suptitle("Per-Domain NSP BCE: Ablation Variants",
                 fontsize=17, fontweight="bold", y=1.01)
    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {output_path}")


# ── main ─────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=== Regenerating paper figures ===\n")

    plot_difficulty_vs_loss(
        os.path.join(PROJECT, "pdf/figures/domain/difficulty_vs_loss_scale_base.pdf"))

    plot_loss_distribution(
        os.path.join(PROJECT, "pdf/figures/domain/loss_distribution_scale_base.pdf"))

    plot_ablation_domain_grid(
        os.path.join(PROJECT, "pdf/figures/comparison/ablation_domain_grid.pdf"))

    print("\nDone.")
