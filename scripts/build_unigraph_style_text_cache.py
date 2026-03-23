#!/usr/bin/env python3
"""Build the strict text cache used by the UniGraph-style baseline.

This cache is intentionally limited to the static text inventory consumed by the
UniGraph-style adapter:
- object texts (current implementation resolves them to type-level strings)
- relation schema texts
- normalized goal texts
- edge role labels
- special tokens ``<global>`` and ``<goal>``

To keep this stage fast and scientifically clean, we collect these texts
directly from raw traces instead of materializing full RRSG graphs. Full RRSG
materialization is handled separately by the graph cache builder.
"""

from __future__ import annotations

import argparse
import json
import os
import multiprocessing as mp
import random
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Dict, Iterable, List, Sequence, Set, Tuple

import torch
from tqdm.auto import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pretrain.baselines.unigraph_style_nsp import DEFAULT_UNIGRAPH_STYLE_TEXT_CACHE
from pretrain.datasets.curriculum_dataset import literals_to_state_graph
from pretrain.semantics.text_encoder import TextEncoder


SPECIAL_TEXTS = ("<global>", "<goal>")


def _chunked(items: Sequence[Dict], chunk_size: int) -> List[List[Dict]]:
    if chunk_size <= 0:
        chunk_size = len(items) or 1
    return [list(items[idx : idx + chunk_size]) for idx in range(0, len(items), chunk_size)]


def _resolve_trace_file(path: str) -> str:
    if os.path.isdir(path):
        candidate = os.path.join(path, "all_samples.jsonl")
        if os.path.exists(candidate):
            return candidate
    return path


def _load_traces(
    path: str,
    seed: int,
    splits: Sequence[str],
    val_ratio: float,
    show_progress: bool = True,
) -> List[Dict]:
    trace_file = _resolve_trace_file(path)
    if not os.path.exists(trace_file):
        raise FileNotFoundError(trace_file)

    total_lines = 0
    with open(trace_file, "r") as handle:
        for total_lines, _ in enumerate(handle, start=1):
            pass

    traces = []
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
    train_traces = traces[val_size:]
    val_traces = traces[:val_size]

    out: List[Dict] = []
    for split in splits:
        if split == "train":
            out.extend(train_traces)
        elif split == "val":
            out.extend(val_traces)
        else:
            raise ValueError(f"Unsupported split: {split}")
    return out


def _goal_to_text_from_literals(goal_literals: Sequence[str]) -> str:
    goal_graph = literals_to_state_graph(list(goal_literals))
    schemas = [rel.get_schema_text() for rel in goal_graph.relations]
    return " & ".join(sorted(schemas))


def _collect_trace_text_inventory(trace: Dict) -> Set[str]:
    texts: Set[str] = set(SPECIAL_TEXTS)
    transitions = trace.get("transitions", [])
    if not transitions:
        return texts

    goal_literals = transitions[0].get("goal_literals", [])
    texts.add(_goal_to_text_from_literals(goal_literals))

    for trans in transitions:
        for state_key, add_reverse in (
            ("state_literals", True),
            ("next_state_literals", False),
        ):
            state_graph = literals_to_state_graph(trans.get(state_key, []))
            for obj_type in state_graph.objects.by_type.keys():
                # Match the current adapter semantics exactly:
                # object text = f"{ntype} {name}", while object store names are type names.
                texts.add(f"{obj_type} {obj_type}")
            for rel in state_graph.relations:
                texts.add(rel.get_schema_text())
                for arg_idx in range(len(rel.params)):
                    texts.add(f"arg{arg_idx}")
                    if add_reverse:
                        texts.add(f"rev_arg{arg_idx}")
    return texts


def _collect_texts_from_trace_chunk(chunk: Sequence[Dict]) -> Tuple[Set[str], int]:
    texts: Set[str] = set()
    for trace in chunk:
        texts.update(_collect_trace_text_inventory(trace))
    return texts, len(chunk)


def _collect_texts_from_traces(
    traces: Iterable[Dict],
    workers: int,
    chunk_size: int,
    show_progress: bool = True,
) -> List[str]:
    texts = set()
    trace_list = list(traces)
    if not trace_list:
        return []

    workers = max(1, int(workers))
    chunk_size = max(1, int(chunk_size))
    progress = tqdm(
        total=len(trace_list),
        desc="Collect raw-trace texts",
        unit="trace",
        dynamic_ncols=True,
        disable=not show_progress,
    )
    if workers == 1:
        for chunk in _chunked(trace_list, chunk_size):
            chunk_texts, processed = _collect_texts_from_trace_chunk(chunk)
            texts.update(chunk_texts)
            progress.update(processed)
            progress.set_postfix(unique_texts=len(texts), refresh=False)
        progress.close()
        return sorted(texts)

    mp_ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp_ctx) as executor:
        futures = [
            executor.submit(_collect_texts_from_trace_chunk, chunk)
            for chunk in _chunked(trace_list, chunk_size)
        ]
        for future in as_completed(futures):
            chunk_texts, processed = future.result()
            texts.update(chunk_texts)
            progress.update(processed)
            progress.set_postfix(unique_texts=len(texts), refresh=False)
    progress.close()
    return sorted(texts)


def _encode_all_texts(
    texts: Sequence[str],
    model_name: str,
    device: str,
    batch_size: int,
    show_progress: bool = True,
) -> torch.Tensor:
    encoder = TextEncoder(
        model_name=model_name,
        trainable=False,
        device=device,
        disable_geometric_head=True,
    )
    chunks = []
    total_batches = max(1, (len(texts) + batch_size - 1) // batch_size)
    batch_bar = tqdm(
        range(0, len(texts), batch_size),
        total=total_batches,
        desc="Encode text cache",
        unit="batch",
        dynamic_ncols=True,
        disable=not show_progress,
    )
    for start in batch_bar:
        batch = list(texts[start : start + batch_size])
        chunks.append(encoder.encode(batch).detach().cpu())
        encoded = min(start + batch_size, len(texts))
        batch_bar.set_postfix(encoded=f"{encoded}/{len(texts)}", refresh=False)
    if not chunks:
        raise RuntimeError("No texts were collected for the UniGraph-style cache")
    return torch.cat(chunks, dim=0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build UniGraph-style text cache")
    parser.add_argument("--data", type=str, default="data/trace_pretrain")
    parser.add_argument("--output", type=str, default=DEFAULT_UNIGRAPH_STYLE_TEXT_CACHE)
    parser.add_argument("--model", type=str, default="BAAI/bge-m3")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--splits", type=str, default="train,val")
    parser.add_argument("--workers", type=int, default=max(1, min(8, os.cpu_count() or 1)))
    parser.add_argument("--chunk-size", type=int, default=64)
    parser.add_argument("--no-progress", action="store_true", help="Disable tqdm progress bars")
    args = parser.parse_args()

    splits = [item.strip() for item in args.splits.split(",") if item.strip()]
    show_progress = not args.no_progress
    traces = _load_traces(args.data, args.seed, splits, args.val_ratio, show_progress=show_progress)
    print(f"[UniGraph-style] Loaded {len(traces)} traces across splits={splits}")
    texts = _collect_texts_from_traces(
        traces,
        workers=args.workers,
        chunk_size=args.chunk_size,
        show_progress=show_progress,
    )
    print(f"[UniGraph-style] Collected {len(texts)} unique node/edge/goal texts")
    embeddings = _encode_all_texts(
        texts,
        args.model,
        args.device,
        args.batch_size,
        show_progress=show_progress,
    )

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    payload = {
        "texts": texts,
        "embeddings": embeddings,
        "metadata": {
            "model_name": args.model,
            "num_texts": len(texts),
            "embedding_dim": int(embeddings.size(1)),
            "source_data": os.path.abspath(args.data),
            "splits": splits,
            "val_ratio": float(args.val_ratio),
            "collection_mode": "raw_trace_static_text_inventory",
            "workers": int(args.workers),
            "chunk_size": int(args.chunk_size),
        },
    }
    torch.save(payload, args.output)
    print(f"Saved UniGraph-style cache with {len(texts)} texts to {args.output}")


if __name__ == "__main__":
    main()
