#!/usr/bin/env python3
"""
Plot the manuscript PR operating-point scatter from threshold_scan_pr.json.

Output: manuscript/pdf/figures/pr_curve_base_vs_large.pdf
"""
import json
import os
import sys

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from plots.config import apply_plot_style

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PR_JSON = "results/eval/threshold_scan_pr.json"

# ── Styling ───────────────────────────────────────────────────────────────

STYLES = {
    "LaFo-Base": {"color": "#1f77b4", "marker": "*", "s": 320, "zorder": 10},
    "LaFo-Large": {"color": "#2ca02c", "marker": "*", "s": 240, "zorder": 9},
    "w/o rich schema text": {"color": "#17becf", "marker": "P", "s": 160, "zorder": 8},
    "w/o temporal module": {"color": "#9edae5", "marker": "X", "s": 160, "zorder": 8},
    "w/o LoRA alignment": {"color": "#aec7e8", "marker": "H", "s": 160, "zorder": 8},
    "GNN": {"color": "#d62728", "marker": "D", "s": 140, "zorder": 6},
    "STRIPS-HGN": {"color": "#ff7f0e", "marker": "^", "s": 140, "zorder": 6},
    "GPT-2": {"color": "#9467bd", "marker": "s", "s": 140, "zorder": 6},
    "UniGraph-style": {"color": "#17a2b8", "marker": "P", "s": 150, "zorder": 6},
    "Frequency": {"color": "#8c564b", "marker": "v", "s": 140, "zorder": 6},
}

# ── Main ──────────────────────────────────────────────────────────────────


def main():
    apply_plot_style()

    pr_json_path = os.path.join(PROJECT, PR_JSON)
    if not os.path.exists(pr_json_path):
        raise FileNotFoundError(
            f"Missing {pr_json_path}. Run scripts/eval_threshold_scan_pr.py first."
        )

    with open(pr_json_path) as f:
        payload = json.load(f)

    raw_points = payload.get("operating_points", {})
    if not raw_points:
        raise RuntimeError(
            f"{pr_json_path} does not contain operating_points. "
            "Regenerate it with the current scripts/eval_threshold_scan_pr.py."
        )

    label_map = {
        "scale_base": "LaFo-Base",
        "scale_large": "LaFo-Large",
        "ablation_no_richtext": "w/o rich schema text",
        "ablation_no_temporal": "w/o temporal module",
        "ablation_base_bge": "w/o LoRA alignment",
        "gnn_baseline": "GNN",
        "strips_hgn": "STRIPS-HGN",
        "gpt2_planner": "GPT-2",
        "unigraph_style_nsp": "UniGraph-style",
        "frequency": "Frequency",
    }
    points = {}
    for key, point in raw_points.items():
        label = label_map.get(key, key)
        points[label] = (point["precision"], point["recall"], point["f1"])

    # Plot
    fig, ax = plt.subplots(figsize=(7.5, 6))

    # Random guess line
    pos_rate = 0.5449
    scale_base = payload.get("models", {}).get("scale_base", {})
    if "positive_rate" in scale_base:
        pos_rate = float(scale_base["positive_rate"])
    ax.axhline(y=pos_rate, color="gray", linestyle=":", linewidth=1.2,
               alpha=0.6, label="Random Guess")

    for name, (prec, rec, f1) in points.items():
        st = STYLES.get(name, {"color": "gray", "marker": "o", "s": 100, "zorder": 5})
        ax.scatter([rec], [prec], c=st["color"], marker=st["marker"], s=st["s"],
                   edgecolors="white", linewidths=1.0, zorder=st["zorder"],
                   label=f"{name} (F1={f1:.3f})")

    # F1 iso-curves
    for f1_val in [0.5, 0.6, 0.7, 0.8]:
        r_vals = np.linspace(0.01, 1.0, 200)
        p_vals = f1_val * r_vals / (2 * r_vals - f1_val)
        mask = (p_vals > 0) & (p_vals <= 1)
        ax.plot(r_vals[mask], p_vals[mask], color="#dddddd", linewidth=0.8,
                linestyle="--", zorder=1)
        idx = np.where(mask)[0]
        if len(idx) > 0:
            li = idx[-1]
            ax.text(r_vals[li] + 0.01, p_vals[li], f"F1={f1_val}",
                    fontsize=9, color="#bbbbbb", va="center")

    ax.set_xlabel("Recall", fontsize=14)
    ax.set_ylabel("Precision", fontsize=14)
    ax.set_title("Precision-Recall Operating Points", fontsize=16, fontweight="bold")
    ax.set_xlim(0.35, 1.02)
    ax.set_ylim(0.40, 0.86)
    ax.tick_params(labelsize=12)
    ax.grid(True, alpha=0.2)

    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.10),
              fontsize=10, framealpha=0.9, ncol=3, columnspacing=1.0)

    output = os.path.join(PROJECT, "manuscript/pdf/figures/pr_curve_base_vs_large.pdf")
    os.makedirs(os.path.dirname(output), exist_ok=True)
    plt.tight_layout()
    plt.savefig(output, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
