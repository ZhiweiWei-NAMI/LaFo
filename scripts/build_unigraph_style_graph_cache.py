#!/usr/bin/env python3
"""Build a per-trace RRSG graph cache for UniGraph-style training.

This cache pre-materializes the expensive RRSG ``HeteroData`` graphs used by
Stage A and Stage B, while keeping text cache construction separate and much
lighter. We store two graph variants per transition position:

- ``graphs_with_next``: current state with NSP candidates from the next state
- ``graphs_no_next``: current state only, used when the sampled window ends here

Graph materialization is CPU-bound Python work. The intended acceleration path
is multiprocessing across traces, not GPU offload.

Important: NSP negatives are fixed at cache-build time under the provided seed.
This makes cached runs reproducible and much faster, but it is not identical to
online re-sampling negatives every time a trace is revisited.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import random
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Dict, List, Optional, Sequence

import torch
from tqdm.auto import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pretrain.datasets.curriculum_dataset import literals_to_state_graph
from pretrain.graph_build.pyg_builder import PygGraphBuilder


def _resolve_trace_file(path: str) -> str:
    if os.path.isdir(path):
        candidate = os.path.join(path, "all_samples.jsonl")
        if os.path.exists(candidate):
            return candidate
    return path


def _load_trace_splits(
    path: str,
    seed: int,
    val_ratio: float,
    show_progress: bool = True,
) -> Dict[str, List[Dict]]:
    trace_file = _resolve_trace_file(path)
    if not os.path.exists(trace_file):
        raise FileNotFoundError(trace_file)

    total_lines = 0
    with open(trace_file, "r") as handle:
        for total_lines, _ in enumerate(handle, start=1):
            pass

    traces: List[Dict] = []
    with open(trace_file, "r") as handle:
        iterator = tqdm(
            handle,
            total=total_lines,
            desc="Load traces",
            unit="line",
            dynamic_ncols=True,
            disable=not show_progress,
        )
        for line in iterator:
            if not line.strip():
                continue
            traces.append(json.loads(line))

    rng = random.Random(seed)
    rng.shuffle(traces)

    val_size = int(len(traces) * val_ratio)
    return {
        "train": traces[val_size:],
        "val": traces[:val_size],
    }


def _materialize_trace_cache(task: Dict) -> Optional[Dict]:
    trace = task["trace"]
    split = task["split"]
    trace_idx = int(task["trace_idx"])
    output_dir = task["output_dir"]
    neg_sample_ratio = float(task["neg_sample_ratio"])
    seed = int(task["seed"])
    force = bool(task["force"])

    transitions = trace.get("transitions", [])
    if not transitions:
        return None

    rel_path = os.path.join(split, f"{trace_idx:07d}.pt")
    abs_path = os.path.join(output_dir, rel_path)
    metadata = {
        "cache_file": rel_path,
        "trace_id": trace_idx,
        "trace_length": len(transitions),
        "domain": trace.get("domain"),
        "search_volume": trace.get("search_volume"),
        "num_graphs": len(transitions),
    }
    if os.path.exists(abs_path) and not force:
        return metadata

    builder = PygGraphBuilder(
        mask_ratio=0.0,
        neg_sample_ratio=neg_sample_ratio,
        seed=seed + trace_idx * 1009 + (0 if split == "train" else 1_000_003),
    )
    goal_graph = literals_to_state_graph(transitions[0].get("goal_literals", []))
    goal_text = builder._goal_to_text(goal_graph)

    graphs_with_next = []
    graphs_no_next = []
    for trans in transitions:
        state_graph = literals_to_state_graph(trans["state_literals"])
        next_graph = literals_to_state_graph(trans["next_state_literals"])
        graphs_with_next.append(
            builder.build_state(
                s=state_graph,
                s_next=next_graph,
                goal_graph=goal_graph,
                domain_name=trace.get("domain"),
            )
        )
        graphs_no_next.append(
            builder.build_state(
                s=state_graph,
                s_next=None,
                goal_graph=goal_graph,
                domain_name=trace.get("domain"),
            )
        )

    payload = {
        "domain": trace.get("domain"),
        "trace_length": len(transitions),
        "search_volume": trace.get("search_volume"),
        "goal_text": goal_text,
        "graphs_with_next": graphs_with_next,
        "graphs_no_next": graphs_no_next,
    }
    os.makedirs(os.path.dirname(abs_path), exist_ok=True)
    torch.save(payload, abs_path)
    return metadata


def _build_split_cache(
    traces: Sequence[Dict],
    split: str,
    output_dir: str,
    neg_sample_ratio: float,
    seed: int,
    workers: int,
    force: bool,
    show_progress: bool = True,
) -> List[Dict]:
    tasks = [
        {
            "trace": trace,
            "split": split,
            "trace_idx": idx,
            "output_dir": output_dir,
            "neg_sample_ratio": neg_sample_ratio,
            "seed": seed,
            "force": force,
        }
        for idx, trace in enumerate(traces)
    ]
    if not tasks:
        return []

    results: List[Dict] = []
    progress = tqdm(
        total=len(tasks),
        desc=f"Build {split} RRSG cache",
        unit="trace",
        dynamic_ncols=True,
        disable=not show_progress,
    )
    workers = max(1, int(workers))
    if workers == 1:
        for task in tasks:
            item = _materialize_trace_cache(task)
            if item is not None:
                results.append(item)
            progress.update(1)
        progress.close()
        return results

    mp_ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp_ctx) as executor:
        futures = [executor.submit(_materialize_trace_cache, task) for task in tasks]
        for future in as_completed(futures):
            item = future.result()
            if item is not None:
                results.append(item)
            progress.update(1)
    progress.close()
    results.sort(key=lambda item: item["trace_id"])
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Build UniGraph-style RRSG graph cache")
    parser.add_argument("--data", type=str, default="data/trace_pretrain")
    parser.add_argument("--output", type=str, default="pretrain/cache/unigraph_style_graph_cache")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--splits", type=str, default="train,val")
    parser.add_argument("--neg-sample-ratio", type=float, default=1.0)
    parser.add_argument("--workers", type=int, default=max(1, min(8, os.cpu_count() or 1)))
    parser.add_argument("--force", action="store_true", help="Overwrite existing cached trace files")
    parser.add_argument("--no-progress", action="store_true", help="Disable tqdm progress bars")
    args = parser.parse_args()

    show_progress = not args.no_progress
    requested_splits = [item.strip() for item in args.splits.split(",") if item.strip()]
    trace_splits = _load_trace_splits(args.data, args.seed, args.val_ratio, show_progress=show_progress)

    os.makedirs(args.output, exist_ok=True)
    metadata = {
        "source_data": os.path.abspath(args.data),
        "seed": int(args.seed),
        "val_ratio": float(args.val_ratio),
        "neg_sample_ratio": float(args.neg_sample_ratio),
        "format": "unigraph_style_rrsg_cache_v1",
        "note": (
            "graphs_with_next include NSP candidates; graphs_no_next are terminal-window variants; "
            "NSP negatives are fixed at cache-build time"
        ),
    }

    for split in requested_splits:
        if split not in trace_splits:
            raise ValueError(f"Unsupported split: {split}")
        split_results = _build_split_cache(
            trace_splits[split],
            split=split,
            output_dir=args.output,
            neg_sample_ratio=args.neg_sample_ratio,
            seed=args.seed,
            workers=args.workers,
            force=args.force,
            show_progress=show_progress,
        )
        index_path = os.path.join(args.output, f"{split}_index.json")
        with open(index_path, "w") as handle:
            json.dump(split_results, handle, indent=2)
        metadata[f"{split}_traces"] = len(split_results)
        print(f"[UniGraph-style] Wrote {len(split_results)} cached traces for split={split} -> {index_path}")

    metadata_path = os.path.join(args.output, "metadata.json")
    with open(metadata_path, "w") as handle:
        json.dump(metadata, handle, indent=2)
    print(f"[UniGraph-style] Saved RRSG cache metadata to {metadata_path}")


if __name__ == "__main__":
    main()
