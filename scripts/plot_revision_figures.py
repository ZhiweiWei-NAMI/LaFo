#!/usr/bin/env python3
"""Generate revision figures and a shared metrics summary for the manuscript."""

import argparse
import json
import math
import os
from typing import Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm


OUTPUT_DIR = "manuscript/pdf/figures/revision"
SUMMARY_PATH = "results/eval/revision_summary.json"
MERGED_REVISION_DIR = "results/planning/merged_unigraph"
PREFERRED_PLANNING_HEURISTICS = [
    "A* + Goal Count",
    "A* + STRIPS-HGN NSP (PlanGraph)",
    "A* + GPT2 NSP (PlanGraph)",
    "A* + UniGraph-style NSP (PlanGraph)",
    "A* + PlanGFM (base)",
]
PLANNING_LABEL_MAP = {
    "A* + Goal Count": "GoalCount",
    "A* + STRIPS-HGN NSP (PlanGraph)": "STRIPS-HGN",
    "A* + GPT2 NSP (PlanGraph)": "GPT2",
    "A* + UniGraph-style NSP (PlanGraph)": "UniGraph-style",
    "A* + PlanGFM (base)": "LaFo",
}
SCALE_DOMAINS = ["uav_easy", "uav_medium", "uav_hard", "uav_extreme", "uav_large"]
SCALE_ROW_LABELS = ["easy", "medium", "hard", "large", "extreme"]
SHARED_DOMAINS = [
    "uav_easy_shared",
    "uav_medium_shared",
    "uav_hard_shared",
    "uav_extreme_shared",
    "uav_large_shared",
]
SHARED_ROW_LABELS = ["easy-s", "medium-s", "hard-s", "large-s", "extreme-s"]
SCHEMA_VERSION_ROWS = [
    ("uav_hard", "v1"),
    ("uav_hard", "v2"),
    ("uav_extreme", "v1"),
    ("uav_extreme", "v2"),
]
SCHEMA_VERSION_ROW_LABELS = ["hard-v1", "hard-v2", "large-v1", "large-v2"]


def _load_json(path: str) -> Dict:
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    with open(path) as handle:
        return json.load(handle)


def _ablation_metrics(path: str) -> Dict[str, float]:
    data = _load_json(path)["model"]
    easy = data["by_complexity"]["Easy"]["aggregated"]
    medium = data["by_complexity"]["Medium"]["aggregated"]
    hard = data["by_complexity"]["Hard"]["aggregated"]
    overall = data["overall"]
    return {
        "easy_bce": easy["loss"],
        "medium_bce": medium["loss"],
        "hard_bce": hard["loss"],
        "overall_bce": overall["loss"],
        "overall_f1": overall["f1"],
        "hard_f1": hard["f1"],
    }


def _load_revision_summary(paths: Dict[str, str]) -> Dict[str, Dict]:
    threshold_data = _load_json(paths["threshold"])
    candidate_data = _load_json(paths["candidate"])
    latency_data = _load_json(paths["latency"])
    canonical_planning = _load_json(paths["canonical_planning"])
    shared_planning = _load_json(paths["shared_planning"])
    online_hard = _load_json(paths["online_hard"])
    online_extreme = _load_json(paths["online_extreme"])
    schema_versioning = _load_json(paths["schema_versioning"])

    def _online_bucket(bucket: Dict) -> Dict[str, float]:
        summary = dict(bucket["summary"])
        details = bucket.get("details", [])
        base_total = len(details)
        base_successes = sum(1 for row in details if row.get("base_success"))
        replan_total = base_successes
        replan_successes = sum(
            1 for row in details if row.get("base_success") and row.get("replan_success")
        )
        summary.update(
            {
                "base_total": base_total,
                "base_successes": base_successes,
                "replan_total": replan_total,
                "replan_successes": replan_successes,
            }
        )
        return summary

    summary = {
        "ablation": {
            "Full": _ablation_metrics(paths["scale_base"]),
            "w/o hyperbolic": _ablation_metrics(paths["ablation_no_hyperbolic"]),
            "w/o routing": _ablation_metrics(paths["ablation_no_routing"]),
            "w/o MoE": _ablation_metrics(paths["ablation_no_moe"]),
        },
        "threshold_scan": threshold_data["models"]["scale_base"],
        "latency": latency_data,
        "candidate_scaling": candidate_data,
        "planning_configs": {
            "canonical": canonical_planning.get("config", {}),
            "shared": shared_planning.get("config", {}),
            "online_hard": online_hard.get("config", {}),
            "online_extreme": online_extreme.get("config", {}),
            "schema_versioning": schema_versioning.get("config", {}),
        },
        "scale_planning": canonical_planning["results"],
        "shared_planning": shared_planning["results"],
        "online_shift": {
            "uav_hard": {name: _online_bucket(bucket) for name, bucket in online_hard["results"].items()},
            "uav_extreme": {name: _online_bucket(bucket) for name, bucket in online_extreme["results"].items()},
        },
        "schema_versioning": schema_versioning["results"],
    }
    return summary


def _available_planning_heuristics(*planning_buckets: Dict) -> List[str]:
    seen = set()
    ordered: List[str] = []
    for heuristic in PREFERRED_PLANNING_HEURISTICS:
        for bucket in planning_buckets:
            if any(heuristic in per_domain for per_domain in bucket.values()):
                if heuristic not in seen:
                    seen.add(heuristic)
                    ordered.append(heuristic)
                break
    return ordered


def _save_summary(summary: Dict, output_path: str) -> None:
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w") as handle:
        json.dump(summary, handle, indent=2)


def _apply_shared_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 9,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def plot_ablation_components(summary: Dict, output_path: str) -> None:
    label_map = {
        "Full": "Full",
        "w/o hyperbolic": "-Hyp",
        "w/o routing": "-Route",
        "w/o MoE": "-MoE",
    }
    labels = list(label_map.keys())
    display_labels = [label_map[label] for label in labels]
    metrics = {
        "Overall BCE": [summary["ablation"][label]["overall_bce"] for label in labels],
        "Overall F1": [summary["ablation"][label]["overall_f1"] for label in labels],
        "Hard-stage F1": [summary["ablation"][label]["hard_f1"] for label in labels],
    }
    colors = ["#1f3b73", "#d55e00", "#007f5f", "#8f5fa8"]

    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.6))
    for ax, (title, values) in zip(axes, metrics.items()):
        bars = ax.bar(display_labels, values, color=colors, width=0.72)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25, linewidth=0.7)
        ax.set_axisbelow(True)
        ax.tick_params(axis="x", rotation=0)
        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + (0.005 if "F1" in title else 0.01),
                f"{value:.3f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )
    axes[0].set_ylim(0.54, 0.70)
    axes[1].set_ylim(0.50, 0.76)
    axes[2].set_ylim(0.50, 0.70)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_threshold_sensitivity(summary: Dict, output_path: str) -> None:
    scan = summary["threshold_scan"]["threshold_scan"]
    thresholds = [item["threshold"] for item in scan]
    precision = [item["precision"] for item in scan]
    recall = [item["recall"] for item in scan]
    f1 = [item["f1"] for item in scan]
    best = summary["threshold_scan"]["best_f1"]

    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    ax.plot(thresholds, precision, marker="o", linewidth=2.0, color="#d55e00", label="Precision")
    ax.plot(thresholds, recall, marker="s", linewidth=2.0, color="#007f5f", label="Recall")
    ax.plot(thresholds, f1, marker="^", linewidth=2.4, color="#1f3b73", label="F1")
    ax.axvline(0.5, linestyle="--", color="#666666", linewidth=1.2, label="Default $\\tau_{dec}=0.5$")
    ax.scatter([best["threshold"]], [best["f1"]], color="#1f3b73", s=60, zorder=5)
    ax.annotate(
        f"Best F1 = {best['f1']:.3f} @ {best['threshold']:.1f}",
        xy=(best["threshold"], best["f1"]),
        xytext=(best["threshold"] + 0.03, best["f1"] - 0.06),
        arrowprops={"arrowstyle": "->", "linewidth": 0.9, "color": "#444444"},
        fontsize=9,
    )
    ax.set_xlabel("Decision threshold $\\tau_{dec}$")
    ax.set_ylabel("Score")
    ax.set_ylim(0.40, 1.0)
    ax.set_xticks(thresholds)
    ax.grid(alpha=0.25, linewidth=0.7)
    ax.legend(frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_efficiency_transparency(summary: Dict, output_path: str) -> None:
    latency = summary["latency"]
    scales = ["scale_tiny", "scale_little", "scale_small", "scale_base", "scale_large"]
    labels = ["Tiny", "Little", "Small", "Base", "Large"]
    graph_ms = [latency[scale]["graph_build_ms"] for scale in scales]
    cand_ms = [latency[scale]["candidate_build_ms"] for scale in scales]
    model_ms = [latency[scale]["model_forward_ms"] for scale in scales]
    total_ms = [latency[scale]["total_end_to_end_ms"] for scale in scales]

    candidate = summary["candidate_scaling"]
    nsp_rows = candidate["nsp_val_split"]["rows"]
    planning_rows = candidate["planning_tasks"]["rows"]

    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.4))

    x = np.arange(len(labels))
    axes[0].bar(x, graph_ms, color="#b6c8e0", label="Graph build")
    axes[0].bar(x, cand_ms, bottom=graph_ms, color="#7ea0c4", label="Candidate build")
    stacked = np.array(graph_ms) + np.array(cand_ms)
    axes[0].bar(x, model_ms, bottom=stacked, color="#1f3b73", label="Model forward")
    axes[0].plot(x, total_ms, color="#d55e00", marker="o", linewidth=2.0, label="Total end-to-end")
    for idx, total in enumerate(total_ms):
        axes[0].text(idx, total + 6, f"{total:.0f}", ha="center", va="bottom", fontsize=8)
    axes[0].set_xticks(x, labels)
    axes[0].set_ylabel("Latency per step (ms)")
    axes[0].set_title("End-to-end latency breakdown")
    axes[0].grid(axis="y", alpha=0.25, linewidth=0.7)
    axes[0].legend(frameon=False, loc="upper left")

    axes[1].scatter(
        [row["object_count"] for row in nsp_rows],
        [row["num_infer_candidates"] for row in nsp_rows],
        s=7,
        alpha=0.15,
        color="#1f3b73",
        label="9-domain NSP val",
        rasterized=True,
    )
    axes[1].scatter(
        [row["object_count"] for row in planning_rows],
        [row["num_infer_candidates"] for row in planning_rows],
        s=18,
        alpha=0.75,
        color="#d55e00",
        label="UAV planning",
        rasterized=True,
    )
    axes[1].set_xscale("log")
    axes[1].set_yscale("log")
    axes[1].set_xlabel("Object count")
    axes[1].set_ylabel("Inference candidates")
    axes[1].set_title("Candidate scaling vs. object count")
    axes[1].grid(alpha=0.25, linewidth=0.7)
    axes[1].legend(frameon=False, loc="upper left")
    nsp_summary = candidate["nsp_val_split"]["summary"]
    planning_summary = candidate["planning_tasks"]["summary"]
    text = (
        "NSP val median/p95: "
        f"{nsp_summary['num_infer_candidates']['median']:.0f}/"
        f"{nsp_summary['num_infer_candidates']['p95']:.0f}\n"
        "Planning median/p95: "
        f"{planning_summary['num_infer_candidates']['median']:.0f}/"
        f"{planning_summary['num_infer_candidates']['p95']:.0f}"
    )
    axes[1].text(
        0.03,
        0.04,
        text,
        transform=axes[1].transAxes,
        fontsize=8.5,
        bbox={"facecolor": "white", "alpha": 0.9, "edgecolor": "#cccccc"},
    )

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def _annotated_heatmap(
    ax,
    matrix: np.ndarray,
    row_labels: List[str],
    col_labels: List[str],
    title: str,
    fmt: str,
    norm=None,
    cmap="Blues",
    row_dividers: Optional[List[int]] = None,
    annotation_fontsize: float = 15,
    tick_fontsize: Optional[float] = 12,
    title_fontsize: Optional[float] = 15,
) -> None:
    cmap_obj = plt.get_cmap(cmap).copy()
    cmap_obj.set_bad(color="#f5f5f5")
    image = ax.imshow(np.ma.masked_invalid(matrix), cmap=cmap_obj, aspect="auto", norm=norm)
    ax.set_xticks(np.arange(len(col_labels)), col_labels, rotation=18)
    ax.set_yticks(np.arange(len(row_labels)), row_labels)
    ax.set_title(title, fontsize=title_fontsize)
    if tick_fontsize is not None:
        ax.tick_params(axis="x", labelsize=tick_fontsize)
        ax.tick_params(axis="y", labelsize=tick_fontsize)
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            value = matrix[i, j]
            if isinstance(value, float) and (math.isinf(value) or math.isnan(value)):
                text = "--"
            else:
                text = format(value, fmt)
            ax.text(j, i, text, ha="center", va="center", fontsize=annotation_fontsize, color="#111111")
    for divider in row_dividers or []:
        ax.axhline(divider - 0.5, color="#666666", linewidth=1.1)
    plt.colorbar(image, ax=ax, fraction=0.046, pad=0.04)


def _planning_metric_matrix(
    planning_summary: Dict,
    domains: List[str],
    heuristics: List[str],
    metric: str,
) -> np.ndarray:
    rows = []
    for domain in domains:
        domain_bucket = planning_summary.get(domain, {})
        row = []
        for heuristic in heuristics:
            if heuristic in domain_bucket:
                row.append(float(domain_bucket[heuristic][metric]))
            else:
                row.append(float("nan"))
        rows.append(row)
    return np.array(rows, dtype=float)


def _planning_heatmap(
    output_path: str,
    planning_summary: Dict,
    domains: List[str],
    row_labels: List[str],
    heuristics: List[str],
    row_dividers: Optional[List[int]] = None,
) -> None:
    success = _planning_metric_matrix(planning_summary, domains, heuristics, "success_rate")
    nodes = _planning_metric_matrix(planning_summary, domains, heuristics, "avg_nodes_expanded")
    finite_nodes = nodes[np.isfinite(nodes)]
    node_norm = None
    fnt_sz = 15
    if finite_nodes.size:
        node_norm = LogNorm(vmin=max(1.0, float(finite_nodes.min())), vmax=float(finite_nodes.max()))
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 5.1))
    col_labels = [PLANNING_LABEL_MAP[h] for h in heuristics]
    _annotated_heatmap(
        axes[0],
        success,
        row_labels,
        col_labels,
        "Success rate",
        ".2f",
        cmap="Greens",
        row_dividers=row_dividers,
        annotation_fontsize=fnt_sz,
        tick_fontsize=12,
        title_fontsize=fnt_sz,
    )
    _annotated_heatmap(
        axes[1],
        nodes,
        row_labels,
        col_labels,
        "Expanded nodes",
        ".0f",
        norm=node_norm,
        cmap="YlOrBr",
        row_dividers=row_dividers,
        annotation_fontsize=fnt_sz,
        tick_fontsize=12,
        title_fontsize=fnt_sz,
    )
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_uav_scale(summary: Dict, output_path: str) -> None:
    heuristics = _available_planning_heuristics(summary["scale_planning"])
    _planning_heatmap(
        output_path,
        summary["scale_planning"],
        SCALE_DOMAINS,
        SCALE_ROW_LABELS,
        heuristics,
    )


def plot_uav_shared(summary: Dict, output_path: str) -> None:
    heuristics = _available_planning_heuristics(summary["shared_planning"])
    _planning_heatmap(
        output_path,
        summary["shared_planning"],
        SHARED_DOMAINS,
        SHARED_ROW_LABELS,
        heuristics,
    )


def _schema_version_metric_matrix(schema_summary: Dict, heuristics_to_plot: List[str], metric: str) -> np.ndarray:
    rows = []
    for domain, version in SCHEMA_VERSION_ROWS:
        heuristics = schema_summary[domain]["versions"][version]["heuristics"]
        rows.append([float(heuristics[heuristic][metric]) for heuristic in heuristics_to_plot])
    return np.array(rows, dtype=float)


def plot_schema_versioning(summary: Dict, output_path: str) -> None:
    heuristics_to_plot = _available_planning_heuristics(
        {
            domain: {
                key: value
                for version in payload["versions"].values()
                for key, value in version["heuristics"].items()
            }
            for domain, payload in summary["schema_versioning"].items()
        }
    )
    success = _schema_version_metric_matrix(summary["schema_versioning"], heuristics_to_plot, "success_rate")
    nodes = _schema_version_metric_matrix(summary["schema_versioning"], heuristics_to_plot, "avg_nodes_expanded")
    finite_nodes = nodes[np.isfinite(nodes)]
    node_norm = None
    if finite_nodes.size:
        node_norm = LogNorm(vmin=max(1.0, float(finite_nodes.min())), vmax=float(finite_nodes.max()))
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.4))
    col_labels = [PLANNING_LABEL_MAP[h] for h in heuristics_to_plot]
    _annotated_heatmap(
        axes[0],
        success,
        SCHEMA_VERSION_ROW_LABELS,
        col_labels,
        "Success rate",
        ".2f",
        cmap="Greens",
        row_dividers=[2],
    )
    _annotated_heatmap(
        axes[1],
        nodes,
        SCHEMA_VERSION_ROW_LABELS,
        col_labels,
        "Expanded nodes",
        ".0f",
        norm=node_norm,
        cmap="YlOrBr",
        row_dividers=[2],
    )
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_online_shift(summary: Dict, output_path: str) -> None:
    short = dict(PLANNING_LABEL_MAP)
    domains = ["uav_hard", "uav_extreme"]
    domain_labels = {"uav_hard": "Hard", "uav_extreme": "Large"}
    heuristics_to_plot = _available_planning_heuristics(
        summary["online_shift"]["uav_hard"], summary["online_shift"]["uav_extreme"]
    )

    entries: List[Tuple[str, str, Dict]] = []
    for domain in domains:
        for heuristic in heuristics_to_plot:
            entries.append((domain, heuristic, summary["online_shift"][domain][heuristic]))

    x = np.arange(len(entries))
    width = 0.36
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.2))
    fnt_sz = 15
    base_nodes = [item[2]["avg_base_nodes"] for item in entries]
    replan_nodes = [item[2]["avg_replan_nodes"] for item in entries]
    axes[0].bar(x - width / 2, base_nodes, width=width, color="#9aa9bf", label="Base search")
    axes[0].bar(x + width / 2, replan_nodes, width=width, color="#1f3b73", label="Replan")
    axes[0].set_yscale("log")
    axes[0].set_ylabel("Expanded nodes", fontsize=fnt_sz)
    axes[0].set_title("Base vs. replan search effort", fontsize=fnt_sz)
    axes[0].grid(axis="y", alpha=0.25, linewidth=0.7)
    axes[0].legend(frameon=False, loc="upper right", fontsize=fnt_sz)
    axes[0].set_xticks(
        x,
        [f"{domain_labels[domain]}\n{short[heuristic]}" for domain, heuristic, _ in entries],
    )
    axes[0].tick_params(axis="x", labelsize=10)
    axes[0].tick_params(axis="y", labelsize=10)

    replan_latency = [item[2]["avg_replan_latency"] for item in entries]
    axes[1].bar(x, replan_latency, width=0.65, color="#d55e00")
    axes[1].set_ylabel("Replan latency (s)", fontsize=fnt_sz)
    axes[1].set_title("Replan latency and robustness", fontsize=fnt_sz)
    axes[1].grid(axis="y", alpha=0.25, linewidth=0.7)
    axes[1].set_xticks(
        x,
        [f"{domain_labels[domain]}\n{short[heuristic]}" for domain, heuristic, _ in entries],
    )
    axes[1].tick_params(axis="x", labelsize=10)
    axes[1].tick_params(axis="y", labelsize=10)
    axes[1].margins(y=0.22)
    for idx, (_, _, stats) in enumerate(entries):
        base_count = f"{int(stats['base_successes'])}/{int(stats['base_total'])}"
        if stats["replan_total"]:
            replan_count = f"{int(stats['replan_successes'])}/{int(stats['replan_total'])}"
        else:
            replan_count = "0/0"
        axes[1].text(
            idx,
            replan_latency[idx] + 0.08,
            f"base {base_count}, replan {replan_count}\nCI={stats['avg_cost_inflation']:.2f}",
            ha="center",
            va="bottom",
            fontsize=12,
        )

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate revision manuscript figures")
    parser.add_argument("--output-dir", default=OUTPUT_DIR)
    parser.add_argument("--summary-output", default=SUMMARY_PATH)
    parser.add_argument("--canonical-planning", default="results/planning/eval_results_canonical.json")
    parser.add_argument("--shared-planning", default="results/planning/shared_eval.json")
    parser.add_argument("--online-hard", default="results/planning/online_shift_uav_hard.json")
    parser.add_argument("--online-extreme", default="results/planning/online_shift_uav_extreme.json")
    parser.add_argument("--schema-versioning", default="results/planning/schema_versioning_eval.json")
    args = parser.parse_args()

    def _prefer_merged_input(path: str, base_default: str) -> str:
        if path != base_default:
            return path
        merged_candidate = os.path.join(MERGED_REVISION_DIR, os.path.basename(base_default))
        if os.path.exists(merged_candidate):
            return merged_candidate
        return path

    canonical_planning = _prefer_merged_input(
        args.canonical_planning,
        "results/planning/eval_results_canonical.json",
    )
    shared_planning = _prefer_merged_input(
        args.shared_planning,
        "results/planning/shared_eval.json",
    )
    online_hard = _prefer_merged_input(
        args.online_hard,
        "results/planning/online_shift_uav_hard.json",
    )
    online_extreme = _prefer_merged_input(
        args.online_extreme,
        "results/planning/online_shift_uav_extreme.json",
    )
    schema_versioning = _prefer_merged_input(
        args.schema_versioning,
        "results/planning/schema_versioning_eval.json",
    )

    paths = {
        "scale_base": "results/eval/scale_base.json",
        "ablation_no_hyperbolic": "results/eval/ablation_no_hyperbolic.json",
        "ablation_no_routing": "results/eval/ablation_no_routing.json",
        "ablation_no_moe": "results/eval/ablation_no_moe.json",
        "threshold": "results/eval/threshold_scan_pr.json",
        "latency": "results/eval/inference_latency_by_scale_cuda0.json",
        "candidate": "results/eval/candidate_scaling_summary.json",
        "canonical_planning": canonical_planning,
        "shared_planning": shared_planning,
        "online_hard": online_hard,
        "online_extreme": online_extreme,
        "schema_versioning": schema_versioning,
    }

    _apply_shared_style()
    os.makedirs(args.output_dir, exist_ok=True)

    summary = _load_revision_summary(paths)
    _save_summary(summary, args.summary_output)

    plot_ablation_components(summary, os.path.join(args.output_dir, "ablation_components_tradeoffs.pdf"))
    plot_threshold_sensitivity(summary, os.path.join(args.output_dir, "threshold_sensitivity.pdf"))
    plot_efficiency_transparency(summary, os.path.join(args.output_dir, "efficiency_transparency.pdf"))
    plot_uav_scale(summary, os.path.join(args.output_dir, "uav_scale_planning.pdf"))
    plot_uav_shared(summary, os.path.join(args.output_dir, "uav_shared_planning.pdf"))
    plot_online_shift(summary, os.path.join(args.output_dir, "online_shift_replanning.pdf"))
    plot_schema_versioning(summary, os.path.join(args.output_dir, "schema_versioning_transfer.pdf"))

    print(f"Saved revision figures to {args.output_dir}")
    print(f"Saved summary metrics to {args.summary_output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
