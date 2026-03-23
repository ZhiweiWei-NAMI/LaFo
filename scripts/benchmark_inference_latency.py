#!/usr/bin/env python3
"""Measure cache-only LaFo inference latency with an explicit build breakdown."""

import argparse
import json
import os
import random
import sys
import time
from typing import Dict, List, Tuple

import torch
from torch_geometric.data import Batch, HeteroData

# Add project root to path for direct script execution.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pretrain.datasets.curriculum_dataset import literals_to_state_graph
from pretrain.graph_build.pyg_builder import PygGraphBuilder
from pretrain.graph_build.hetero_graph import merge_objects
from scripts.unified_eval import load_plangfm_model, trajectory_collate_fn


def _load_val_samples(data_path: str, val_ratio: float, seed: int) -> List[Dict[str, object]]:
    if os.path.isdir(data_path):
        data_path = os.path.join(data_path, "all_samples.jsonl")
    with open(data_path, "r") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    rng = random.Random(seed)
    rng.shuffle(rows)
    val_size = int(len(rows) * val_ratio)
    return rows[:val_size]


def _build_graph_with_breakdown(
    builder: PygGraphBuilder,
    state_literals: List[str],
    next_state_literals: List[str],
    goal_literals: List[str],
) -> Tuple[HeteroData, float, float]:
    s = literals_to_state_graph(state_literals)
    s_next = literals_to_state_graph(next_state_literals) if next_state_literals else None
    goal_graph = literals_to_state_graph(goal_literals)

    graph_time = 0.0
    candidate_time = 0.0

    t0 = time.perf_counter()
    data = HeteroData()
    by_type = merge_objects(s, s_next) if s_next is not None else s.objects.by_type
    name2idx = builder._add_objects(data, by_type)
    builder._add_relations(data, s.relations, name2idx, suffix="s")
    builder._ensure_node_store(data, "global")
    data["global"].x = torch.zeros((1, 1), dtype=torch.float32)
    data["global"].name.append("<global>")
    builder._ensure_node_store(data, "goal")
    data["goal"].x = torch.zeros((1, 1), dtype=torch.float32)
    data["goal"].name.append("<goal>")
    data["goal"].text = [builder._goal_to_text(goal_graph)]
    t1 = time.perf_counter()
    graph_time += t1 - t0

    if s_next is not None:
        t2 = time.perf_counter()
        candidates, labels = builder._generate_nsp_candidates(
            s_next,
            name2idx,
            neg_ratio=builder.neg_sample_ratio,
        )
        builder._add_relations(
            data,
            candidates,
            name2idx,
            suffix="cand",
            add_label_name="y_exist",
            add_labels=labels,
        )
        t3 = time.perf_counter()
        candidate_time += t3 - t2

    return data, graph_time, candidate_time


def _trace_to_window(sample: Dict[str, object], max_window_size: int) -> Dict[str, object]:
    transitions = sample.get("transitions", [])
    if not transitions:
        raise RuntimeError("Sample has no transitions")
    limit = min(len(transitions), max_window_size)
    graphs = []
    graph_time = 0.0
    candidate_time = 0.0
    step_ids = []
    builder = PygGraphBuilder(mask_ratio=0.0, neg_sample_ratio=1.0, seed=123)

    for idx in range(limit):
        transition = transitions[idx]
        next_literals = transition.get("next_state_literals", []) if idx + 1 < limit else []
        graph, g_t, c_t = _build_graph_with_breakdown(
            builder,
            transition.get("state_literals", []),
            next_literals,
            transition.get("goal_literals", sample.get("goal_literals", [])),
        )
        graphs.append(graph)
        graph_time += g_t
        candidate_time += c_t
        step_ids.append(int(transition.get("step_idx", idx)))

    goal_graph = literals_to_state_graph(sample.get("goal_literals", []))
    return {
        "graphs": graphs,
        "goal_text": builder._goal_to_text(goal_graph),
        "step_ids": step_ids,
        "domain": sample.get("domain", "unknown"),
        "graph_build_seconds": graph_time,
        "candidate_build_seconds": candidate_time,
    }


def benchmark_one_scale(
    project_root: str,
    scale: str,
    device: str,
    warmup_batches: int,
    measure_batches: int,
    seed: int,
    data_path: str,
    val_ratio: float,
    max_window_size: int,
) -> Dict[str, float]:
    meta_path = os.path.join(project_root, "results", "eval", f"{scale}.json")
    with open(meta_path) as f:
        meta = json.load(f)["_metadata"]

    checkpoint = meta["checkpoint"]
    schema_cache = meta.get("schema_cache_path")
    goal_cache_path = meta.get("goal_cache_path")

    model, _ = load_plangfm_model(
        checkpoint,
        device,
        schema_cache_path_override=schema_cache,
        no_text_encoder=True,
    )

    if not goal_cache_path:
        raise RuntimeError(f"goal_cache_path missing in {meta_path}")
    goal_cache_abs = os.path.join(project_root, goal_cache_path)
    goal_cache = torch.load(goal_cache_abs, map_location="cpu")

    val_samples = _load_val_samples(os.path.join(project_root, data_path), val_ratio=val_ratio, seed=seed)
    sample_iter = iter(val_samples)

    def _next_window() -> Dict[str, object]:
        nonlocal sample_iter
        while True:
            try:
                sample = next(sample_iter)
            except StopIteration:
                sample_iter = iter(val_samples)
                sample = next(sample_iter)
            if sample.get("transitions"):
                return _trace_to_window(sample, max_window_size=max_window_size)

    model.eval()

    # Warm-up
    with torch.no_grad():
        for _ in range(warmup_batches):
            window = _next_window()
            batch = trajectory_collate_fn([window])
            if batch is None:
                continue
            traj = [g.to(device) for g in batch["trajectory_data"]]
            goal_texts = batch["goal_texts"]
            step_ids = batch["step_ids"].to(device)
            goal_emb = torch.stack([goal_cache.get(gt, torch.zeros(1024)) for gt in goal_texts]).to(device)
            _ = model(trajectory_data=traj, goal_emb=goal_emb, step_ids=step_ids, collect_nsp_metrics=False)

    total_graph = 0.0
    total_candidate = 0.0
    total_forward = 0.0
    total_steps = 0
    total_batches = 0

    with torch.no_grad():
        while total_batches < measure_batches:
            window = _next_window()
            batch = trajectory_collate_fn([window])
            if batch is None:
                continue
            traj = [g.to(device) for g in batch["trajectory_data"]]
            goal_texts = batch["goal_texts"]
            step_ids = batch["step_ids"].to(device)
            goal_emb = torch.stack([goal_cache.get(gt, torch.zeros(1024)) for gt in goal_texts]).to(device)

            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            _ = model(trajectory_data=traj, goal_emb=goal_emb, step_ids=step_ids, collect_nsp_metrics=False)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t1 = time.perf_counter()

            total_graph += float(window["graph_build_seconds"])
            total_candidate += float(window["candidate_build_seconds"])
            total_forward += (t1 - t0)
            total_steps += len(traj)
            total_batches += 1

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    graph_ms = (total_graph / max(1, total_steps)) * 1000.0
    candidate_ms = (total_candidate / max(1, total_steps)) * 1000.0
    forward_ms = (total_forward / max(1, total_steps)) * 1000.0
    return {
        "device": device,
        "batches": total_batches,
        "steps": total_steps,
        "seconds": total_forward,
        "ms_per_step": forward_ms,
        "graph_build_ms": graph_ms,
        "candidate_build_ms": candidate_ms,
        "model_forward_ms": forward_ms,
        "total_end_to_end_ms": graph_ms + candidate_ms + forward_ms,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark LaFo inference latency by scale")
    parser.add_argument("--device", type=str, default="cuda:0", help="CUDA device, e.g., cuda:0")
    parser.add_argument("--seed", type=int, default=123, help="Dataset seed")
    parser.add_argument("--warmup-batches", type=int, default=3, help="Warmup batches per scale")
    parser.add_argument("--measure-batches", type=int, default=8, help="Measured batches per scale")
    parser.add_argument("--data-path", type=str, default="data/trace_pretrain")
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--max-window-size", type=int, default=12)
    parser.add_argument(
        "--output",
        type=str,
        default="results/eval/inference_latency_by_scale_cuda0.json",
        help="Output JSON path",
    )
    args = parser.parse_args()

    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    scales = ["scale_tiny", "scale_little", "scale_small", "scale_base", "scale_large"]

    results = {}
    for scale in scales:
        print(f"\n[Latency] {scale}")
        result = benchmark_one_scale(
            project_root=project_root,
            scale=scale,
            device=args.device,
            warmup_batches=args.warmup_batches,
            measure_batches=args.measure_batches,
            seed=args.seed,
            data_path=args.data_path,
            val_ratio=args.val_ratio,
            max_window_size=args.max_window_size,
        )
        results[scale] = result
        print(
            "  "
            f"forward={result['model_forward_ms']:.3f}ms/step "
            f"graph={result['graph_build_ms']:.3f}ms "
            f"cand={result['candidate_build_ms']:.3f}ms "
            f"total={result['total_end_to_end_ms']:.3f}ms"
        )

    output_path = args.output
    if not os.path.isabs(output_path):
        output_path = os.path.join(project_root, output_path)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved latency report: {output_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
