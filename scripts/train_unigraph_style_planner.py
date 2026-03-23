#!/usr/bin/env python3
"""Stage B NSP task adaptation for the UniGraph-style baseline."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from typing import Dict

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm.auto import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pretrain.baselines.unigraph_style_nsp import (
    DEFAULT_UNIGRAPH_STYLE_TEXT_CACHE,
    UniGraphStyleNSPModel,
    compute_unigraph_style_nsp_loss,
)
from pretrain.datasets.curriculum_dataset import CurriculumTransitionDataset


logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
_log = logging.getLogger(__name__)


def evaluate_model(
    model,
    data_path: str,
    device: str,
    max_samples: int = 100,
    graph_cache_dir: str = "",
    graph_cache_max_entries: int = 32,
    show_progress: bool = False,
    desc: str = "Eval",
) -> Dict[str, float]:
    model.eval()
    criterion = nn.BCEWithLogitsLoss()
    losses = []
    correct = 0
    total = 0
    dataset = CurriculumTransitionDataset(
        data_path=data_path,
        total_steps=max_samples,
        mask_ratio=0.0,
        curriculum_warmup=0.0,
        split="val",
        val_ratio=0.2,
        min_window_size=2,
        max_window_size=2,
        graph_cache_dir=graph_cache_dir or None,
        graph_cache_max_entries=graph_cache_max_entries,
    )
    progress = tqdm(
        total=max_samples,
        desc=desc,
        unit="sample",
        dynamic_ncols=True,
        disable=not show_progress,
    )
    with torch.no_grad():
        for idx, sample in enumerate(dataset):
            if idx >= max_samples:
                break
            for graph in sample.get("graphs", []):
                graph = graph.to(device)
                loss, count = compute_unigraph_style_nsp_loss(model, graph, criterion)
                if count > 0:
                    losses.append(float(loss.item()))
                outputs = model(graph)
                for ntype, logits in outputs.items():
                    if "y_exist" not in graph[ntype]:
                        continue
                    targets = graph[ntype]["y_exist"].float().to(device)
                    preds = (torch.sigmoid(logits) > 0.5).float()
                    correct += int((preds == targets).sum().item())
                    total += int(targets.numel())
            progress.update(1)
            if losses:
                progress.set_postfix(
                    loss=f"{np.mean(losses):.4f}",
                    acc=f"{(correct / total if total > 0 else 0.0):.4f}",
                    refresh=False,
                )
    progress.close()
    return {
        "loss": float(np.mean(losses)) if losses else 0.693,
        "accuracy": float(correct / total) if total > 0 else 0.5,
    }


def train_unigraph_style_planner(
    data_path: str,
    output_dir: str,
    text_cache_path: str = DEFAULT_UNIGRAPH_STYLE_TEXT_CACHE,
    pretrain_checkpoint: str = "",
    graph_cache_dir: str = "",
    total_steps: int = 2000,
    lr: float = 2e-4,
    log_interval: int = 20,
    eval_interval: int = 200,
    device: str = "cuda:0",
    seed: int = 42,
    graph_cache_max_entries: int = 32,
    show_progress: bool = True,
) -> Dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    os.makedirs(output_dir, exist_ok=True)

    model = UniGraphStyleNSPModel(text_cache_path=text_cache_path).to(device)
    if pretrain_checkpoint:
        payload = torch.load(pretrain_checkpoint, map_location="cpu", weights_only=False)
        state_dict = payload.get("model_state_dict", payload)
        incompatible = model.load_state_dict(state_dict, strict=False)
        if incompatible.missing_keys or incompatible.unexpected_keys:
            _log.warning(
                "Pretrain checkpoint mismatch: missing=%d unexpected=%d",
                len(incompatible.missing_keys),
                len(incompatible.unexpected_keys),
            )

    trainable = [param for param in model.parameters() if param.requires_grad]
    optimizer = AdamW(trainable, lr=lr, weight_decay=1e-5)
    scheduler = CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=lr * 0.01)
    criterion = nn.BCEWithLogitsLoss()

    dataset = CurriculumTransitionDataset(
        data_path=data_path,
        total_steps=total_steps,
        mask_ratio=0.0,
        curriculum_warmup=0.0,
        split="train",
        val_ratio=0.2,
        min_window_size=2,
        max_window_size=4,
        graph_cache_dir=graph_cache_dir or None,
        graph_cache_max_entries=graph_cache_max_entries,
    )

    results = {"train_losses": [], "eval_results": []}
    running_loss = 0.0
    running_count = 0
    step = 0
    progress = tqdm(
        total=total_steps,
        desc="Stage B NSP adapt",
        unit="step",
        dynamic_ncols=True,
        disable=not show_progress,
    )

    model.train()
    for sample in dataset:
        if step >= total_steps:
            break
        graphs = sample.get("graphs", [])
        if not graphs:
            continue

        batch_loss = None
        graph_count = 0
        for graph in graphs:
            graph = graph.to(device)
            loss, count = compute_unigraph_style_nsp_loss(model, graph, criterion)
            if count <= 0:
                continue
            batch_loss = loss if batch_loss is None else batch_loss + loss
            graph_count += 1

        if batch_loss is None or graph_count == 0:
            continue

        batch_loss = batch_loss / graph_count
        optimizer.zero_grad()
        batch_loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, max_norm=1.0)
        optimizer.step()
        scheduler.step()

        running_loss += float(batch_loss.item())
        running_count += 1
        step += 1
        progress.update(1)
        progress.set_postfix(
            loss=f"{batch_loss.item():.4f}",
            avg=f"{(running_loss / max(running_count, 1)):.4f}",
            lr=f"{scheduler.get_last_lr()[0]:.2e}",
            refresh=False,
        )

        if step % log_interval == 0:
            avg_loss = running_loss / max(running_count, 1)
            _log.info("Step %d/%d | NSP Loss %.4f", step, total_steps, avg_loss)
            results["train_losses"].append({"step": step, "loss": avg_loss})
            running_loss = 0.0
            running_count = 0

        if step % eval_interval == 0:
            eval_result = evaluate_model(
                model,
                data_path,
                device,
                max_samples=20,
                graph_cache_dir=graph_cache_dir,
                graph_cache_max_entries=graph_cache_max_entries,
                show_progress=show_progress,
                desc=f"Stage B eval@{step}",
            )
            results["eval_results"].append({"step": step, **eval_result})
            _log.info("Eval | Loss %.4f | Acc %.4f", eval_result["loss"], eval_result["accuracy"])
            model.train()

    progress.close()

    checkpoint_path = os.path.join(output_dir, "final.pt")
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": {
                "text_cache_path": text_cache_path,
                "hidden_dim": model.hidden_dim,
                "num_layers": model.num_layers,
                "num_heads": model.num_heads,
                "dropout": model.dropout_p,
                "node_type_buckets": model.node_type_buckets,
                "edge_role_buckets": model.edge_role_buckets,
                "max_local_ids": model.max_local_ids,
                "pretrain_checkpoint": pretrain_checkpoint,
                "graph_cache_dir": graph_cache_dir,
                "graph_cache_max_entries": graph_cache_max_entries,
            },
            "step": step,
        },
        checkpoint_path,
    )
    _log.info("Saved UniGraph-style NSP checkpoint to %s", checkpoint_path)

    results["final_eval"] = evaluate_model(
        model,
        data_path,
        device,
        max_samples=50,
        graph_cache_dir=graph_cache_dir,
        graph_cache_max_entries=graph_cache_max_entries,
        show_progress=show_progress,
        desc="Stage B final eval",
    )
    with open(os.path.join(output_dir, "results.json"), "w") as handle:
        json.dump(results, handle, indent=2)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Train UniGraph-style NSP baseline")
    parser.add_argument("--data", type=str, default="data/trace_pretrain")
    parser.add_argument("--output", type=str, default="results/unigraph_style_nsp")
    parser.add_argument("--text-cache", type=str, default=DEFAULT_UNIGRAPH_STYLE_TEXT_CACHE)
    parser.add_argument("--pretrain-checkpoint", type=str, default="")
    parser.add_argument("--graph-cache-dir", type=str, default="")
    parser.add_argument("--graph-cache-max-entries", type=int, default=32)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--no-progress", action="store_true", help="Disable tqdm progress bars")
    args = parser.parse_args()

    train_unigraph_style_planner(
        data_path=args.data,
        output_dir=args.output,
        text_cache_path=args.text_cache,
        pretrain_checkpoint=args.pretrain_checkpoint,
        graph_cache_dir=args.graph_cache_dir,
        total_steps=args.steps,
        lr=args.lr,
        device=args.device,
        graph_cache_max_entries=args.graph_cache_max_entries,
        show_progress=not args.no_progress,
    )


if __name__ == "__main__":
    main()
