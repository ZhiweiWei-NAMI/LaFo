#!/usr/bin/env python3
"""
Evaluate threshold-scan metrics and the manuscript PR operating-point figure.

Outputs:
- JSON summary: results/eval/threshold_scan_pr.json
- Figure: manuscript/pdf/figures/pr_curve_base_vs_large.pdf

Default model set uses canonical scale_base + scale_large metadata entries.
"""

import argparse
import json
import os
import random
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

# Allow direct script execution from project root.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pretrain.datasets.curriculum_dataset import CurriculumTransitionDataset
from scripts.unified_eval import load_plangfm_model, trajectory_collate_fn
from scripts.checkpoint_utils import find_latest_checkpoint, resolve_checkpoint, resolve_project_checkpoint

# Baseline checkpoint defaults (relative to project root)
_DEFAULT_GNN_CKPT = "results/gnn_baseline/final.pt"
_DEFAULT_GNN_CKPT_LEGACY = [
    "results/gnn_baseline/gnn_baseline.pt",
    "results/fair_baselines/gnn_baseline/gnn_baseline.pt",
]
_DEFAULT_STRIPS_CKPT = "results/strips_hgn/final.pt"
_DEFAULT_STRIPS_CKPT_LEGACY = ["results/strips_hgn/strips_hgn_nsp.pt"]
_DEFAULT_GPT2_CKPT = "results/gpt2_planner/final.pt"
_DEFAULT_GPT2_CKPT_LEGACY = ["results/gpt2_planner/gpt2_planner.pt"]
_DEFAULT_UNIGRAPH_STYLE_CKPT = "results/unigraph_style_nsp/final.pt"
_DEFAULT_UNIGRAPH_STYLE_CKPT_LEGACY = ["results/unigraph_style_nsp/unigraph_style_nsp.pt"]

_OPERATING_POINT_STYLES = {
    "scale_base": {"label": "LaFo-Base", "color": "#1f77b4", "marker": "*", "s": 320, "zorder": 10},
    "scale_large": {"label": "LaFo-Large", "color": "#2ca02c", "marker": "*", "s": 240, "zorder": 9},
    "ablation_no_richtext": {
        "label": "w/o rich schema text",
        "color": "#17becf",
        "marker": "P",
        "s": 160,
        "zorder": 8,
    },
    "ablation_no_temporal": {
        "label": "w/o temporal module",
        "color": "#9edae5",
        "marker": "X",
        "s": 160,
        "zorder": 8,
    },
    "ablation_base_bge": {
        "label": "w/o LoRA alignment",
        "color": "#aec7e8",
        "marker": "H",
        "s": 160,
        "zorder": 8,
    },
    "gnn_baseline": {"label": "GNN", "color": "#d62728", "marker": "D", "s": 140, "zorder": 6},
    "strips_hgn": {"label": "STRIPS-HGN", "color": "#ff7f0e", "marker": "^", "s": 140, "zorder": 6},
    "gpt2_planner": {"label": "GPT-2", "color": "#9467bd", "marker": "s", "s": 140, "zorder": 6},
    "unigraph_style_nsp": {
        "label": "UniGraph-style",
        "color": "#17a2b8",
        "marker": "P",
        "s": 150,
        "zorder": 6,
    },
    "frequency": {"label": "Frequency", "color": "#8c564b", "marker": "v", "s": 140, "zorder": 5},
}
_PREFERRED_OPERATING_POINT_ORDER = [
    "scale_base",
    "scale_large",
    "ablation_no_richtext",
    "ablation_no_temporal",
    "ablation_base_bge",
    "gnn_baseline",
    "strips_hgn",
    "gpt2_planner",
    "unigraph_style_nsp",
    "frequency",
]
_BASELINE_PLOT_TO_INTERNAL = {
    "gnn_baseline": "gnn",
    "strips_hgn": "strips_hgn",
    "gpt2_planner": "gpt2",
    "unigraph_style_nsp": "unigraph_style",
    "frequency": "frequency",
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _load_scale_metadata(project_root: str, scale_name: str) -> Dict[str, str]:
    path = os.path.join(project_root, "results", "eval", f"{scale_name}.json")
    with open(path) as f:
        meta = json.load(f)["_metadata"]
    checkpoint = meta["checkpoint"]
    scale_ckpt_dir = os.path.join(project_root, "results", "scaling", "ckpts", scale_name)
    latest = find_latest_checkpoint(scale_ckpt_dir)
    if latest:
        latest_rel = os.path.relpath(latest, project_root)
        resolved_abs = resolve_project_checkpoint(project_root, checkpoint, [latest_rel])
        resolved_rel = os.path.relpath(resolved_abs, project_root)
        if resolved_rel != checkpoint:
            print(f"[checkpoint] Fallback ({scale_name}): {checkpoint} -> {resolved_rel}")
        checkpoint = resolved_rel
    return {
        "checkpoint": checkpoint,
        "schema_cache_path": meta.get("schema_cache_path", ""),
        "goal_cache_path": meta.get("goal_cache_path", ""),
    }


def _collect_logits_targets(
    project_root: str,
    checkpoint: str,
    schema_cache_path: str,
    goal_cache_path: str,
    data_path: str,
    device: str,
    samples: int,
    batch_size: int,
    seed: int,
    split: str,
    val_ratio: float,
    min_window_size: int,
    max_window_size: int,
    max_edges_per_state: int,
    max_logits: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    model, _ = load_plangfm_model(
        checkpoint_path=checkpoint,
        device=device,
        schema_cache_path_override=schema_cache_path,
        no_text_encoder=True,
    )

    if not goal_cache_path:
        raise RuntimeError("goal_cache_path is required for cache-only evaluation")
    goal_cache_abs = goal_cache_path
    if not os.path.isabs(goal_cache_abs):
        goal_cache_abs = os.path.join(project_root, goal_cache_abs)
    goal_cache = torch.load(goal_cache_abs, map_location="cpu")

    dataset = CurriculumTransitionDataset(
        data_path=data_path,
        total_steps=100000,
        mask_ratio=0.0,
        curriculum_warmup=0.0,
        split=split,
        val_ratio=val_ratio,
        min_window_size=min_window_size,
        max_window_size=max_window_size,
        max_edges_per_state=max_edges_per_state,
        seed=seed,
    )
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=0,
        collate_fn=trajectory_collate_fn,
    )

    logits_chunks: List[torch.Tensor] = []
    targets_chunks: List[torch.Tensor] = []

    processed_samples = 0
    total_logits = 0
    data_iter = iter(dataloader)

    model.eval()
    with torch.no_grad():
        while processed_samples < samples and total_logits < max_logits:
            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(dataloader)
                batch = next(data_iter)

            if batch is None:
                continue

            trajectory_data = [g.to(device) for g in batch["trajectory_data"]]
            goal_texts = batch["goal_texts"]
            step_ids = batch["step_ids"].to(device)

            goal_emb = torch.stack([
                goal_cache.get(gt, torch.zeros(1024, dtype=torch.float32)) for gt in goal_texts
            ]).to(device)

            _ = model(
                trajectory_data=trajectory_data,
                goal_emb=goal_emb,
                step_ids=step_ids,
                collect_nsp_metrics=False,
                collect_nsp_logits=True,
            )

            nsp_logits = getattr(model, "_last_nsp_logits", None)
            if isinstance(nsp_logits, dict):
                logits = nsp_logits.get("logits")
                targets = nsp_logits.get("targets")
                if logits is not None and targets is not None and logits.numel() > 0:
                    remaining = max_logits - total_logits
                    if logits.numel() > remaining:
                        logits = logits[:remaining]
                        targets = targets[:remaining]
                    logits_chunks.append(logits.to(torch.float32).cpu())
                    targets_chunks.append(targets.to(torch.float32).cpu())
                    total_logits += int(logits.numel())

            processed_samples += len(goal_texts)

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if not logits_chunks:
        raise RuntimeError("No NSP logits were collected")

    logits_all = torch.cat(logits_chunks, dim=0)
    targets_all = torch.cat(targets_chunks, dim=0)
    return logits_all, targets_all


def _scan_thresholds(logits: torch.Tensor, targets: torch.Tensor, thresholds: List[float]) -> List[Dict[str, float]]:
    probs = torch.sigmoid(logits).numpy()
    y_true = targets.numpy().astype(np.int32)
    out: List[Dict[str, float]] = []

    for th in thresholds:
        pred = (probs >= th).astype(np.int32)
        tp = int(np.sum((pred == 1) & (y_true == 1)))
        fp = int(np.sum((pred == 1) & (y_true == 0)))
        tn = int(np.sum((pred == 0) & (y_true == 0)))
        fn = int(np.sum((pred == 0) & (y_true == 1)))

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        accuracy = (tp + tn) / max(1, tp + fp + tn + fn)
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

        out.append(
            {
                "threshold": float(th),
                "tp": tp,
                "fp": fp,
                "tn": tn,
                "fn": fn,
                "precision": float(precision),
                "recall": float(recall),
                "accuracy": float(accuracy),
                "f1": float(f1),
            }
        )

    return out


def _compute_pr_curve(logits: torch.Tensor, targets: torch.Tensor) -> Dict[str, List[float]]:
    probs = torch.sigmoid(logits).numpy()
    y_true = targets.numpy().astype(np.int32)

    try:
        from sklearn.metrics import average_precision_score, precision_recall_curve

        precision, recall, thresholds = precision_recall_curve(y_true, probs)
        ap = float(average_precision_score(y_true, probs))
        thresholds_list = thresholds.tolist() if thresholds is not None else []
    except Exception:
        # Fallback: simple approximation with fixed thresholds.
        scan_thresholds = np.linspace(0.0, 1.0, 201)
        precision_vals = []
        recall_vals = []
        thresholds_list = []
        for th in scan_thresholds:
            pred = (probs >= th).astype(np.int32)
            tp = np.sum((pred == 1) & (y_true == 1))
            fp = np.sum((pred == 1) & (y_true == 0))
            fn = np.sum((pred == 0) & (y_true == 1))
            p = tp / (tp + fp) if (tp + fp) > 0 else 1.0
            r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            precision_vals.append(float(p))
            recall_vals.append(float(r))
            thresholds_list.append(float(th))
        precision = np.array(precision_vals)
        recall = np.array(recall_vals)
        # Approximate AP by trapezoidal integration over recall-sorted points.
        order = np.argsort(recall)
        ap = float(np.trapz(precision[order], recall[order]))

    return {
        "precision": [float(x) for x in precision.tolist()],
        "recall": [float(x) for x in recall.tolist()],
        "thresholds": [float(x) for x in thresholds_list],
        "ap": ap,
    }


def _resolve_project_path(project_root: str, path: str) -> str:
    return path if os.path.isabs(path) else os.path.join(project_root, path)


def _load_eval_overall_metrics(project_root: str, eval_name: str) -> Dict[str, float]:
    path = eval_name
    if not path.endswith(".json"):
        path = os.path.join("results", "eval", f"{eval_name}.json")
    abs_path = _resolve_project_path(project_root, path)
    with open(abs_path) as handle:
        payload = json.load(handle)
    overall = payload["model"]["overall"]
    return {
        "precision": float(overall["precision"]),
        "recall": float(overall["recall"]),
        "f1": float(overall["f1"]),
    }


def _extract_operating_point(model_data: Dict, threshold: float = 0.5) -> Dict[str, float]:
    scan = model_data.get("threshold_scan", [])
    if scan:
        best = min(scan, key=lambda row: abs(float(row.get("threshold", 0.0)) - threshold))
        return {
            "precision": float(best["precision"]),
            "recall": float(best["recall"]),
            "f1": float(best["f1"]),
        }

    curve = model_data.get("pr_curve", {})
    return {
        "precision": float(curve.get("precision", [0.0])[0] if curve.get("precision") else 0.0),
        "recall": float(curve.get("recall", [0.0])[0] if curve.get("recall") else 0.0),
        "f1": 0.0,
    }


def _collect_baseline_logits(
    project_root: str,
    baseline_name: str,
    checkpoint_path: str,
    data_path: str,
    device: str,
    samples: int,
    batch_size: int,
    seed: int,
    split: str,
    val_ratio: float,
    min_window_size: int,
    max_window_size: int,
    max_edges_per_state: int,
    max_logits: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Collect logits/targets from a baseline model using aligned sampler."""
    from pretrain.datasets.curriculum_dataset import CurriculumTransitionDataset

    abs_ckpt = checkpoint_path
    if not os.path.isabs(abs_ckpt):
        abs_ckpt = os.path.join(project_root, abs_ckpt)

    # Load model based on type
    freq_baseline = None
    if baseline_name == "gnn":
        from pretrain.baselines.fair_baselines import GNNBaseline
        from scripts.unified_eval import _infer_gnn_config_from_state, _filter_state_dict_by_shape
        ckpt = torch.load(abs_ckpt, map_location=device)
        config = ckpt.get('config', {})
        state = ckpt.get('model_state_dict', ckpt)
        h, l = _infer_gnn_config_from_state(
            state,
            fallback_hidden_dim=config.get('hidden_dim', 128),
            fallback_layers=config.get('num_layers', 3),
        )
        model = GNNBaseline(hidden_dim=h, num_layers=l).to(device)
        for key in state.keys():
            if key.startswith('node_embeddings.'):
                parts = key.split('.')
                if len(parts) >= 3:
                    model._ensure_embedding(parts[1], torch.device(device))
        filtered, _, _ = _filter_state_dict_by_shape(state, model.state_dict())
        model.load_state_dict(filtered, strict=False)
        model.eval()
    elif baseline_name == "strips_hgn":
        from pretrain.baselines.strips_hgn_nsp import STRIPSHGNforNSP
        ckpt = torch.load(abs_ckpt, map_location=device)
        config = ckpt.get('config', {})
        model = STRIPSHGNforNSP(
            hidden_dim=config.get('hidden_dim', 128),
            num_message_passing_steps=config.get('num_message_passing_steps', 5),
        ).to(device)
        model.load_state_dict(ckpt['model_state_dict'])
        model.eval()
    elif baseline_name == "gpt2":
        from pretrain.baselines.gpt2_planner import GPT2PlannerSimple
        model = GPT2PlannerSimple(
            model_name='gpt2', hidden_dim=256, freeze_backbone=True,
        ).to(device)
        ckpt = torch.load(abs_ckpt, map_location=device)
        model.load_state_dict(ckpt['model_state_dict'])
        model.eval()
    elif baseline_name == "unigraph_style":
        from pretrain.baselines.unigraph_style_nsp import load_unigraph_style_nsp_model
        model = load_unigraph_style_nsp_model(abs_ckpt, device=device)
    elif baseline_name == "frequency":
        from pretrain.baselines.fair_baselines import FrequencyBaseline

        model = None
        freq_baseline = FrequencyBaseline()
        freq_baseline.fit(data_path, max_traces=min(500, samples))
    else:
        raise ValueError(f"Unknown baseline: {baseline_name}")

    dataset = CurriculumTransitionDataset(
        data_path=data_path,
        total_steps=100000,
        mask_ratio=0.0,
        curriculum_warmup=0.0,
        split=split,
        val_ratio=val_ratio,
        min_window_size=min_window_size,
        max_window_size=max_window_size,
        max_edges_per_state=max_edges_per_state,
        seed=seed,
    )
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=0,
        collate_fn=trajectory_collate_fn,
    )

    logits_chunks: List[torch.Tensor] = []
    targets_chunks: List[torch.Tensor] = []
    total_logits = 0
    processed_samples = 0
    data_iter = iter(dataloader)

    with torch.no_grad():
        while processed_samples < samples and total_logits < max_logits:
            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(dataloader)
                batch = next(data_iter)

            if batch is None:
                continue

            trajectory_data = [g.to(device) for g in batch["trajectory_data"]]

            for state_data in trajectory_data:
                outputs = {}
                if model is not None:
                    try:
                        outputs = model(state_data)
                    except KeyError as exc:
                        if baseline_name == "unigraph_style":
                            raise RuntimeError(
                                "UniGraph-style PR evaluation failed because text cache is incomplete. "
                                "Rebuild pretrain/cache/unigraph_style_text_cache.pt with full eval vocabulary."
                            ) from exc
                        raise

                for ntype in state_data.node_types:
                    if not ntype.endswith('_cand'):
                        continue
                    if 'y_exist' not in state_data[ntype]:
                        continue

                    tgt = state_data[ntype]['y_exist'].float().cpu()
                    if tgt.numel() == 0:
                        continue

                    if baseline_name == "frequency":
                        pred_name = ntype.replace('_cand', '')
                        probs = freq_baseline.predict([pred_name] * tgt.numel()).to(torch.float32)
                        probs = probs.clamp(1e-6, 1.0 - 1e-6)
                        logit = torch.log(probs / (1.0 - probs)).cpu()
                    else:
                        if ntype not in outputs:
                            continue
                        logit = outputs[ntype].view(-1).detach().cpu().float()

                    remaining = max_logits - total_logits
                    if logit.numel() > remaining:
                        logit = logit[:remaining]
                        tgt = tgt[:remaining]
                    if logit.numel() == 0:
                        continue

                    logits_chunks.append(logit)
                    targets_chunks.append(tgt.float())
                    total_logits += int(logit.numel())
                    if total_logits >= max_logits:
                        break

                if total_logits >= max_logits:
                    break

            processed_samples += len(batch["goal_texts"])

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if not logits_chunks:
        raise RuntimeError(f"No logits collected for baseline {baseline_name}")

    return torch.cat(logits_chunks), torch.cat(targets_chunks)


def _plot_pr(
    operating_points: Dict[str, Dict[str, float]],
    output_pdf: str,
    positive_rate: float = 0.0,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from plots.config import apply_plot_style

    apply_plot_style()

    points = dict(operating_points)

    fig, ax = plt.subplots(figsize=(7.6, 6.1))

    if positive_rate > 0:
        ax.axhline(
            y=positive_rate,
            color="gray",
            linestyle=":",
            linewidth=1.2,
            alpha=0.7,
            label="Random Guess",
        )

    for f1_value in [0.5, 0.6, 0.7, 0.8]:
        recall_vals = np.linspace(max(f1_value / 2 + 1e-3, 0.01), 1.0, 300)
        denom = 2 * recall_vals - f1_value
        precision_vals = np.divide(
            f1_value * recall_vals,
            denom,
            out=np.full_like(recall_vals, np.nan),
            where=np.abs(denom) > 1e-12,
        )
        mask = np.isfinite(precision_vals) & (precision_vals > 0) & (precision_vals <= 1.0)
        if not np.any(mask):
            continue
        ax.plot(
            recall_vals[mask],
            precision_vals[mask],
            color="#dddddd",
            linewidth=0.8,
            linestyle="--",
            zorder=1,
        )
        last_idx = np.where(mask)[0][-1]
        ax.text(
            recall_vals[last_idx] + 0.01,
            precision_vals[last_idx],
            f"F1={f1_value:.1f}",
            fontsize=9,
            color="#b5b5b5",
            va="center",
        )

    ordered_names = [name for name in _PREFERRED_OPERATING_POINT_ORDER if name in points]
    ordered_names.extend(sorted(name for name in points if name not in ordered_names))

    for name in ordered_names:
        point = points[name]
        style = _OPERATING_POINT_STYLES.get(
            name,
            {"label": name, "color": "gray", "marker": "o", "s": 120, "zorder": 5},
        )
        ax.scatter(
            [point["recall"]],
            [point["precision"]],
            c=style["color"],
            marker=style["marker"],
            s=style["s"],
            edgecolors="white",
            linewidths=1.0,
            zorder=style["zorder"],
            label=f"{style['label']} (F1={point['f1']:.3f})",
        )

    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Operating Points")
    ax.set_xlim(0.35, 1.02)
    ax.set_ylim(0.40, 0.86)
    ax.grid(True, alpha=0.25)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.10),
        fontsize=9,
        framealpha=0.92,
        ncol=3,
        columnspacing=1.1,
    )

    os.makedirs(os.path.dirname(output_pdf), exist_ok=True)
    plt.tight_layout()
    plt.savefig(output_pdf, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Threshold scan + PR curve evaluation")
    parser.add_argument("--data", type=str, default="data/trace_pretrain")
    parser.add_argument("--device", type=str, default="cuda:0",
                        help="Comma-separated devices for parallel eval, e.g. cuda:0,cuda:1,cuda:2")
    parser.add_argument("--samples", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--split", type=str, default="val", choices=["train", "val"])
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--min-window-size", type=int, default=2)
    parser.add_argument("--max-window-size", type=int, default=12)
    parser.add_argument("--max-edges-per-state", type=int, default=2000)
    parser.add_argument("--max-logits", type=int, default=2000000)
    parser.add_argument(
        "--thresholds",
        type=str,
        default="0.20,0.30,0.40,0.50,0.60,0.70",
        help="Comma-separated threshold list",
    )
    parser.add_argument(
        "--models",
        type=str,
        default="scale_base,scale_large",
        help="Comma-separated model names resolved from results/eval/<name>.json metadata",
    )
    parser.add_argument(
        "--baselines",
        type=str,
        default="",
        help="Comma-separated baseline names: gnn,strips_hgn,gpt2,unigraph_style,frequency",
    )
    parser.add_argument("--gnn-checkpoint", type=str, default=_DEFAULT_GNN_CKPT)
    parser.add_argument("--strips-checkpoint", type=str, default=_DEFAULT_STRIPS_CKPT)
    parser.add_argument("--gpt2-checkpoint", type=str, default=_DEFAULT_GPT2_CKPT)
    parser.add_argument("--unigraph-style-checkpoint", type=str, default=_DEFAULT_UNIGRAPH_STYLE_CKPT)
    parser.add_argument("--output-json", type=str, default="results/eval/threshold_scan_pr.json")
    parser.add_argument("--output-figure", type=str, default="manuscript/pdf/figures/pr_curve_base_vs_large.pdf")
    parser.add_argument(
        "--scatter-extra-models",
        type=str,
        default="scale_large,ablation_no_richtext,ablation_no_temporal,ablation_base_bge",
        help="Comma-separated results/eval/<name>.json entries shown as operating-point markers only",
    )
    args = parser.parse_args()

    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    devices = [d.strip() for d in args.device.split(",") if d.strip()]
    num_devices = len(devices)
    print(f"Using {num_devices} device(s): {devices}")

    set_seed(args.seed)

    thresholds = [float(x.strip()) for x in args.thresholds.split(",") if x.strip()]
    model_names = [x.strip() for x in args.models.split(",") if x.strip()]
    baseline_names = [x.strip() for x in args.baselines.split(",") if x.strip()]
    _ckpt_map = {
        "gnn": args.gnn_checkpoint,
        "strips_hgn": args.strips_checkpoint,
        "gpt2": args.gpt2_checkpoint,
        "unigraph_style": args.unigraph_style_checkpoint,
        "frequency": "",
    }
    _ckpt_legacy_map = {
        "gnn": _DEFAULT_GNN_CKPT_LEGACY,
        "strips_hgn": _DEFAULT_STRIPS_CKPT_LEGACY,
        "gpt2": _DEFAULT_GPT2_CKPT_LEGACY,
        "unigraph_style": _DEFAULT_UNIGRAPH_STYLE_CKPT_LEGACY,
        "frequency": [],
    }

    # ── Build task list ──
    tasks = []  # list of (name, kind, device, extra_kwargs)
    dev_idx = 0

    for name in model_names:
        meta = _load_scale_metadata(project_root, name)
        tasks.append((name, "model", devices[dev_idx % num_devices], meta))
        dev_idx += 1

    for internal_name in baseline_names:
        ckpt_path = _ckpt_map.get(internal_name)
        if ckpt_path is None:
            print(f"[WARN] Unsupported baseline {internal_name}, skipping")
            continue
        if internal_name != "frequency":
            legacy = _ckpt_legacy_map.get(internal_name, [])
            resolved_rel = resolve_checkpoint(ckpt_path, legacy)
            if resolved_rel != ckpt_path:
                print(f"[checkpoint] Fallback: {ckpt_path} -> {resolved_rel}")
            ckpt_path = resolved_rel
            abs_ckpt = ckpt_path if os.path.isabs(ckpt_path) else os.path.join(project_root, ckpt_path)
            if not os.path.exists(abs_ckpt):
                print(f"[WARN] Checkpoint not found: {abs_ckpt}, skipping {internal_name}")
                continue
        plot_key = next((k for k, v in _BASELINE_PLOT_TO_INTERNAL.items() if v == internal_name), internal_name)
        tasks.append(
            (
                plot_key,
                "baseline",
                devices[dev_idx % num_devices],
                {"checkpoint_path": ckpt_path, "internal_name": internal_name},
            )
        )
        dev_idx += 1

    # ── Worker function ──
    def _eval_one(task_tuple):
        name, kind, device, extra = task_tuple
        set_seed(args.seed)
        print(f"\n[PR] Evaluating {kind}: {name} on {device}")

        if kind == "model":
            logits, targets = _collect_logits_targets(
                project_root=project_root,
                checkpoint=extra["checkpoint"],
                schema_cache_path=extra["schema_cache_path"],
                goal_cache_path=extra["goal_cache_path"],
                data_path=args.data,
                device=device,
                samples=args.samples,
                batch_size=args.batch_size,
                seed=args.seed,
                split=args.split,
                val_ratio=args.val_ratio,
                min_window_size=args.min_window_size,
                max_window_size=args.max_window_size,
                max_edges_per_state=args.max_edges_per_state,
                max_logits=args.max_logits,
            )
            ckpt_str = extra["checkpoint"]
        else:
            logits, targets = _collect_baseline_logits(
                project_root=project_root,
                baseline_name=extra["internal_name"],
                checkpoint_path=extra["checkpoint_path"],
                data_path=args.data,
                device=device,
                samples=args.samples,
                batch_size=args.batch_size,
                seed=args.seed,
                split=args.split,
                val_ratio=args.val_ratio,
                min_window_size=args.min_window_size,
                max_window_size=args.max_window_size,
                max_edges_per_state=args.max_edges_per_state,
                max_logits=args.max_logits,
            )
            ckpt_str = str(extra["checkpoint_path"] or extra["internal_name"])

        threshold_scan = _scan_thresholds(logits, targets, thresholds)
        best_f1 = max(threshold_scan, key=lambda x: x["f1"]) if threshold_scan else {}
        pr_curve = _compute_pr_curve(logits, targets)
        positive_rate = float((targets > 0.5).to(torch.float32).mean().item()) if targets.numel() else 0.0

        print(
            f"  [{name}] logits={logits.numel()} pos_rate={positive_rate:.4f} "
            f"best_f1={best_f1.get('f1', 0.0):.4f}@{best_f1.get('threshold', 0.0):.2f}"
        )
        return kind, name, {
            "checkpoint": ckpt_str,
            "num_logits": int(logits.numel()),
            "positive_rate": positive_rate,
            "threshold_scan": threshold_scan,
            "best_f1": best_f1,
            "pr_curve": pr_curve,
            "operating_point": _extract_operating_point({"threshold_scan": threshold_scan}, threshold=0.5),
        }

    # ── Dispatch tasks in parallel across GPUs ──
    model_outputs: Dict[str, Dict] = {}
    baseline_outputs: Dict[str, Dict] = {}
    max_workers = min(num_devices, len(tasks)) if tasks else 1

    if max_workers <= 1:
        for t in tasks:
            kind, name, result = _eval_one(t)
            if kind == "model":
                model_outputs[name] = result
            else:
                baseline_outputs[name] = result
    else:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = {pool.submit(_eval_one, t): t[0] for t in tasks}
            for future in as_completed(futures):
                kind, name, result = future.result()
                if kind == "model":
                    model_outputs[name] = result
                else:
                    baseline_outputs[name] = result

    extra_scatter_points = {}
    for eval_name in [x.strip() for x in args.scatter_extra_models.split(",") if x.strip()]:
        extra_scatter_points[eval_name] = _load_eval_overall_metrics(project_root, eval_name)

    operating_points = {}
    for name, result in model_outputs.items():
        operating_points[name] = result["operating_point"]
    for name, result in baseline_outputs.items():
        operating_points[name] = result["operating_point"]
    operating_points.update(extra_scatter_points)

    out_json = args.output_json
    if not os.path.isabs(out_json):
        out_json = os.path.join(project_root, out_json)

    payload = {
        "config": {
            "data": args.data,
            "samples": args.samples,
            "batch_size": args.batch_size,
            "seed": args.seed,
            "thresholds": thresholds,
            "max_logits": args.max_logits,
            "split": args.split,
            "val_ratio": args.val_ratio,
            "min_window_size": args.min_window_size,
            "max_window_size": args.max_window_size,
            "max_edges_per_state": args.max_edges_per_state,
        },
        "models": model_outputs,
        "baselines": baseline_outputs,
        "scatter_extra_points": extra_scatter_points,
        "operating_points": operating_points,
    }

    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"\nSaved: {out_json}")

    out_fig = args.output_figure
    if not os.path.isabs(out_fig):
        out_fig = os.path.join(project_root, out_fig)
    # Compute global positive rate for random baseline line
    all_pos_rates = [m["positive_rate"] for m in model_outputs.values() if "positive_rate" in m]
    avg_pos_rate = sum(all_pos_rates) / len(all_pos_rates) if all_pos_rates else 0.5
    _plot_pr(operating_points, out_fig, positive_rate=avg_pos_rate)
    print(f"Saved: {out_fig}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
