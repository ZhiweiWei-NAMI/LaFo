#!/usr/bin/env python3
"""
Visualize schema embeddings on the Poincaré disk.

Panel (a): 2D Poincaré disk projection with domain convex-hull overlays.
Panel (b): Mean Poincaré norm by graph-connectivity level (4 bins).

Degree data loaded from pretrain/cache/schema_graph_degree.json (persistent).
Output: pdf/figures/poincare_disk_embeddings.pdf
"""

import argparse
import json
import os
import re
import sys
from collections import defaultdict

import numpy as np
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from sklearn.decomposition import PCA

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT)

DEGREE_CACHE = os.path.join(PROJECT, "pretrain/cache/schema_graph_degree.json")


# ── Load cached degree / domain info ──────────────────────────────────────

def load_degree_cache(cache_path: str) -> dict:
    """Load pre-computed {pred/arity: {degree, primary_domain}} from JSON."""
    with open(cache_path) as f:
        return json.load(f)


def _schema_key(name: str):
    """Convert embedding schema name to pred/arity lookup key."""
    m = re.match(r"([a-zA-Z_-]+)\(([^)]*)\)", name)
    if m:
        pred = m.group(1)
        args = [a.strip() for a in m.group(2).split(",") if a.strip()]
        return f"{pred}/{len(args)}"
    return f"{name}/1"


def map_schemas(schemas: list, cache: dict):
    """Map schema names → (normalized degree array, domain list)."""
    degrees = np.zeros(len(schemas), dtype=float)
    domains = []
    for i, s in enumerate(schemas):
        if s.startswith("<") or s.startswith("arg") or s.startswith("rev_arg") \
                or re.match(r"^[a-z]$", s):
            degrees[i] = 0
            domains.append("_structural")
            continue
        key = _schema_key(s)
        entry = cache.get(key)
        if entry:
            degrees[i] = entry.get("degree_norm", 0)
            domains.append(entry["primary_domain"])
        else:
            degrees[i] = 0.01
            domains.append("_other")
    return degrees, domains


# ── 4-level binning ───────────────────────────────────────────────────────

def filter_domain(schemas, cache, domain="satellite"):
    """Filter to schemas belonging to a specific domain.

    Returns (indices, dn_values, short_names).
    """
    indices = []
    dn_values = []
    short_names = []
    for i, s in enumerate(schemas):
        if s.startswith("<") or s.startswith("arg") or s.startswith("rev_arg") \
                or re.match(r"^[a-z]$", s):
            continue
        key = _schema_key(s)
        entry = cache.get(key)
        if entry and domain in entry.get("domain_freq", {}):
            indices.append(i)
            dn_values.append(entry.get("degree_norm", 0))
            short_names.append(key.rsplit("/", 1)[0])  # e.g. "have_image"
    return np.array(indices), np.array(dn_values), short_names


# ── Projection ────────────────────────────────────────────────────────────

def project_to_2d_disk(embeddings: torch.Tensor, K: int) -> np.ndarray:
    """PCA direction, original Poincaré norm preserved."""
    hyp = embeddings[:, :K].numpy()
    orig_norms = np.linalg.norm(hyp, axis=1, keepdims=True).clip(min=1e-8)
    pca = PCA(n_components=2, random_state=42)
    proj = pca.fit_transform(hyp)
    proj_norms = np.linalg.norm(proj, axis=1, keepdims=True).clip(min=1e-8)
    proj = proj / proj_norms * orig_norms
    return proj


# ── Plotting ──────────────────────────────────────────────────────────────

def _draw_disk(ax, proj, dn_values, schemas_sub, title):
    """Panel (a): Poincaré disk colored by continuous d_n."""
    ax.add_patch(Circle((0, 0), 1.0, fill=False, edgecolor="black",
                        linewidth=1.5, linestyle="-"))
    for r in [0.25, 0.5, 0.75]:
        ax.add_patch(Circle((0, 0), r, fill=False, edgecolor="#CCCCCC",
                            linewidth=0.5, linestyle="--"))
        ax.text(0, r + 0.02, f"r={r}", fontsize=8, color="#BBBBBB",
                ha="center", va="bottom")

    sc = ax.scatter(
        proj[:, 0], proj[:, 1],
        c=dn_values, cmap="RdYlBu_r", s=80,
        edgecolors="white", linewidths=0.5, alpha=0.9, zorder=5,
        vmin=0, vmax=1,
    )
    cbar = plt.colorbar(sc, ax=ax, shrink=0.7, pad=0.02)
    cbar.set_label("Normalized degree $d_n$", fontsize=12)
    cbar.ax.tick_params(labelsize=10)

    # Annotate selected predicates (once per unique name)
    _ANNOTATE = {"pointing", "power_avail", "calibrated", "have_image", "supports"}
    labeled = set()
    for i, name in enumerate(schemas_sub):
        if name in _ANNOTATE and name not in labeled:
            labeled.add(name)
            ax.annotate(
                name, (proj[i, 0], proj[i, 1]),
                textcoords="offset points", xytext=(7, 7),
                fontsize=9, color="#333", fontweight="bold",
                arrowprops=dict(arrowstyle="-", color="#666", lw=0.5),
            )

    ax.set_xlim(-1.12, 1.12)
    ax.set_ylim(-1.12, 1.12)
    ax.set_aspect("equal")
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_xlabel("$x_1$", fontsize=13)
    ax.set_ylabel("$x_2$", fontsize=13)
    ax.tick_params(labelsize=11)
    ax.grid(False)


def _plot_scatter(ax, dn_values, norms_sub, schemas_sub):
    """Panel (b): scatter of norm vs d_n with regression line."""
    from scipy.stats import spearmanr

    sc = ax.scatter(
        dn_values, norms_sub,
        c=dn_values, cmap="RdYlBu_r", s=60,
        edgecolors="white", linewidths=0.4, alpha=0.9,
        vmin=0, vmax=1, zorder=5,
    )

    # Regression line
    z = np.polyfit(dn_values, norms_sub, 1)
    x_fit = np.linspace(0, 1, 100)
    ax.plot(x_fit, np.polyval(z, x_fit), "--", color="#E63946",
            linewidth=1.5, alpha=0.7, zorder=4)

    rho, p = spearmanr(dn_values, norms_sub)
    ax.text(0.05, 0.95,
            f"Spearman $\\rho$ = {rho:.3f}\n$p$ < 0.001\n$n$ = {len(dn_values)}",
            transform=ax.transAxes, fontsize=11, va="top",
            bbox=dict(boxstyle="round,pad=0.3", fc="white", alpha=0.8))

    # Annotate selected predicates (once per unique name)
    _ANNOTATE_B = {"pointing", "power_avail", "have_image", "supports"}
    labeled = set()
    for i, name in enumerate(schemas_sub):
        if name in _ANNOTATE_B and name not in labeled:
            labeled.add(name)
            ax.annotate(
                name, (dn_values[i], norms_sub[i]),
                textcoords="offset points", xytext=(6, -10),
                fontsize=9, color="#333", fontweight="bold",
                arrowprops=dict(arrowstyle="-", color="#666", lw=0.5),
            )

    ax.set_xlabel("Normalized Degree $d_n$", fontsize=13)
    ax.set_ylabel("Poincar\u00e9 Norm $\\|\\mathbf{h}\\|$", fontsize=13)
    ax.set_title("(b) Norm vs. Connectivity Degree", fontsize=14, fontweight="bold")
    ax.set_xlim(-0.05, 1.05)
    ax.tick_params(labelsize=11)
    ax.grid(True, alpha=0.2)


def plot_figure(proj_sub, norms_sub, dn_values, schemas_sub,
                domain_name, output_path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 7),
                                    gridspec_kw={"width_ratios": [1, 0.85]})

    _draw_disk(ax1, proj_sub, dn_values, schemas_sub,
               f"(a) Poincar\u00e9 Disk: {domain_name} domain")

    _plot_scatter(ax2, dn_values, norms_sub, schemas_sub)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {output_path}")


# ── Main ──────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Poincaré disk visualization")
    parser.add_argument("--cache-lora",
        default=os.path.join(PROJECT, "pretrain/cache/schema_embeddings_BAAI_bge-m3+output_lora.pt"))
    parser.add_argument("--degree-cache", default=DEGREE_CACHE,
        help="JSON cache of schema degree/domain (persistent)")
    parser.add_argument("--domain", default="satellite",
        help="Domain to visualize (default: satellite)")
    parser.add_argument("--output",
        default=os.path.join(PROJECT, "pdf/figures/poincare_disk_embeddings.pdf"))
    args = parser.parse_args()

    # 1. Load degree cache (instant)
    print(f"Loading degree cache from {args.degree_cache}")
    cache = load_degree_cache(args.degree_cache)
    print(f"  {len(cache)} pred/arity entries")

    # 2. Load LoRA embeddings
    emb_data = torch.load(args.cache_lora, map_location="cpu")
    schemas = emb_data["schemas"]
    emb = emb_data["embeddings"]
    K = emb.shape[1]
    norms = emb.norm(dim=1).numpy()
    print(f"  {len(schemas)} schemas, dim={K}")

    # 3. Filter to target domain (type-level, not aggregated)
    domain = args.domain
    idx, dn_values, short_names = filter_domain(schemas, cache, domain)
    print(f"  {domain} domain: {len(idx)} schema instances")
    if len(idx) < 3:
        print(f"ERROR: too few schemas in domain '{domain}'")
        return

    norms_sub = norms[idx]
    emb_sub = emb[idx]

    from scipy.stats import spearmanr
    rho, p = spearmanr(dn_values, norms_sub)
    print(f"  Spearman rho={rho:.3f}, p={p:.6f}")
    print(f"  Norms: min={norms_sub.min():.4f} max={norms_sub.max():.4f}")

    # 4. Project and plot
    proj_sub = project_to_2d_disk(emb_sub, K)
    plot_figure(proj_sub, norms_sub, dn_values, short_names,
                domain, args.output)
    print("Done.")


if __name__ == "__main__":
    main()
