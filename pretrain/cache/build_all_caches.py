#!/usr/bin/env python
"""Build ALL embedding caches to eliminate runtime BGE usage.

Generates:
1. goal_embeddings_BAAI_bge-m3+output_lora.pt - Goal texts with LoRA
2. goal_embeddings_BAAI_bge-m3_base.pt - Goal texts with base BGE
3. raw_embeddings_BAAI_bge-m3+output_lora.pt - Raw node/edge/goal for no_richtext (LoRA)
4. raw_embeddings_BAAI_bge-m3_base.pt - Raw node/edge/goal for no_richtext (base)

Usage:
    python pretrain/cache/build_all_caches.py
"""
import argparse
import os
import sys
import json
import re
import torch
import torch.multiprocessing as mp
from typing import Set, Dict, List, Tuple
from collections import defaultdict
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from pretrain.semantics.text_encoder import TextEncoder
from pretrain.datasets.curriculum_dataset import literals_to_state_graph
from pretrain.graph_build.pyg_builder import PygGraphBuilder


def encode_chunk_batch_on_gpu(args):
    """Worker function: encode a batch of chunks on a specific GPU."""
    gpu_id, chunk_texts, model_name, lora_path, chunk_size = args
    
    # Create encoder on this GPU
    try:
        encoder = TextEncoder(
            model_name=model_name,
            trainable=False,
            device=f"cuda:{gpu_id}",
            lora_path=lora_path,
            max_length=chunk_size + 16
        )
    except Exception as e:
        print(f"[GPU {gpu_id}] Error loading model: {e}")
        return None
    
    # Encode all chunks assigned to this GPU
    embeddings = []
    batch_size = 4
    total = len(chunk_texts)
    
    print(f"[GPU {gpu_id}] Started processing {total} chunks...")
    
    for i in range(0, total, batch_size):
        batch = chunk_texts[i:i+batch_size]
        try:
            embs = encoder.encode(batch)
            embeddings.append(embs.cpu())
        except RuntimeError as e:
            if "out of memory" in str(e):
                print(f"[GPU {gpu_id}] OOM at batch {i}. Retrying with batch_size=1...")
                torch.cuda.empty_cache()
                # Fallback to batch_size=1 for this batch
                for text in batch:
                    try:
                        emb = encoder.encode([text])
                        embeddings.append(emb.cpu())
                    except RuntimeError as e2:
                        print(f"[GPU {gpu_id}] Failed single item: {e2}")
                        # Zero vector fallback
                        dim = encoder.model.config.hidden_size
                        embeddings.append(torch.zeros(1, dim))
            else:
                print(f"[GPU {gpu_id}] Error at batch {i}: {e}")
                # Zero vector fallback for batch
                dim = encoder.model.config.hidden_size
                embeddings.append(torch.zeros(len(batch), dim))

        if (i + batch_size) % 100 < batch_size:
            print(f"[GPU {gpu_id}] Progress: {min(i+batch_size, total)}/{total}")
    
    del encoder
    torch.cuda.empty_cache()
    print(f"[GPU {gpu_id}] Finished.")
    
    if embeddings:
        return torch.cat(embeddings, dim=0)
    return None


def extract_type_from_name(name: str) -> str:
    """Extract type from instance name: person0 -> person"""
    match = re.match(r'^([a-zA-Z_]+)', name)
    return match.group(1).lower() if match else "object"


def parse_literal(lit: str) -> tuple:
    """Parse literal like 'at(person0,city1)' -> (pred, [types])"""
    lit = lit.strip()
    if "(" not in lit:
        return (lit, [])
    
    pred, rest = lit.split("(", 1)
    rest = rest.rstrip(")")
    
    if not rest:
        return (pred, [])
    
    args = [a.strip() for a in rest.split(",")]
    types = [extract_type_from_name(arg) for arg in args]
    return (pred, types)


def scan_training_data(data_path: str) -> Dict[str, Set[str]]:
    """Scan training data using CurriculumDataset to ensure 100% consistency with training.
    
    Returns dict with keys:
    - 'goals': Set of goal text strings (from PygGraphBuilder._goal_to_text)
    - 'types': Set of type names
    - 'predicates': Set of predicate schemas
    - 'raw_names': Set of raw instance names
    - 'edge_types': Set of edge relation types
    - 'all_schemas': Set of ALL schemas for schema_cache
    """
    from pretrain.datasets.curriculum_dataset import CurriculumTransitionDataset
    from pretrain.graph_build.pyg_builder import PygGraphBuilder
    
    print(f"Scanning data from {data_path} using CurriculumTransitionDataset...")
    
    result = {
        'goals': set(),
        'types': set(),
        'predicates': set(),
        'raw_names': set(),
        'edge_types': set(),
        'all_schemas': set(),
    }
    
    # Add special tokens
    result['all_schemas'].update(['<global>', '<goal>', '<mask>', '<pad>'])
    
    # Use dataset in scanning mode (no curriculum filtering)
    # We iterate a sufficient number of steps to cover all data or scan files directly if dataset exposes them
    # CurriculumTransitionDataset iterates over files. We can use it to parse all traces.
    
    dataset = CurriculumTransitionDataset(
        data_path=data_path,
        total_steps=1, # Dummy
        split='train',
        # Scan mode settings
        min_window_size=2,
        max_window_size=2
    )
    
    # We need to access the underlying data loading logic to scan EVERYTHING
    # Dataset loads files lazily. We will manually iterate through all files using dataset's parsing logic
    # or iterate the dataset itself if it guarantees coverage. 
    # CurriculumTransitionDataset is infinite iterable.
    # Better to manually use the parsing logic from dataset on all files.
    
    from glob import glob
    import json
    from pretrain.datasets.curriculum_dataset import parse_literal, literals_to_state_graph
    
    jsonl_files = glob(os.path.join(data_path, "*.jsonl")) + glob(os.path.join(data_path, "*/*.jsonl"))
    builder = PygGraphBuilder()
    
    total_traces = 0
    for jsonl_file in jsonl_files:
        print(f"Scanning {jsonl_file}...")
        try:
            with open(jsonl_file, "r") as f:
                for line in f:
                    if not line.strip(): continue
                    try:
                        trace = json.loads(line)
                    except: continue
                    
                    total_traces += 1
                    
                    # 1. Goal Text (EXACTLY as in training)
                    goal_lits = trace.get('goal_literals', [])
                    if goal_lits:
                        # Use dataset's logic: literals -> StateGraph -> text
                        goal_graph = literals_to_state_graph(goal_lits)
                        goal_text = builder._goal_to_text(goal_graph)
                        result['goals'].add(goal_text)
                    
                    # 2. Schemas (Types, Predicates, Raw Names)
                    # From initial + goal + transitions
                    literals_to_scan = list(trace.get('initial_literals', [])) + list(goal_lits)
                    
                    # Also scan transitions for edge types and intermediate states
                    for trans in trace.get('transitions', []):
                        literals_to_scan.extend(trans.get('state_literals', []))
                        literals_to_scan.extend(trans.get('next_state_literals', []))
                    
                    for lit in literals_to_scan:
                        # Use dataset's parse_literal to ensure consistency
                        rel = parse_literal(lit)
                        
                        # Types
                        for t, name in rel.params:
                            result['types'].add(t)
                            result['all_schemas'].add(t)
                            result['raw_names'].add(name)
                        
                        # Predicate Schema
                        # Use Relation.get_schema_text() logic manually to match exactly
                        # hetero_graph.py: get_schema_text() -> pred(type1,type2)
                        if rel.params:
                            param_types = ",".join([t for t, _ in rel.params])
                            schema = f"{rel.pred}({param_types})"
                        else:
                            schema = f"{rel.pred}()"
                        
                        result['predicates'].add(schema)
                        result['all_schemas'].add(schema)
                        
                        # Edge types (argN, rev_argN) based on arity
                        arity = len(rel.params)
                        for i in range(arity):
                            result['edge_types'].add(f"arg{i}")
                            result['edge_types'].add(f"rev_arg{i}")
                            
        except Exception as e:
            print(f"Error reading {jsonl_file}: {e}")

    # Add edge types to all_schemas
    result['all_schemas'].update(result['edge_types'])

    print(f"Scan complete. Processed {total_traces} traces.")
    print(f"  Goals: {len(result['goals'])}")
    print(f"  Types: {len(result['types'])}")
    print(f"  Predicates: {len(result['predicates'])}")
    print(f"  Edge Types: {len(result['edge_types'])}")
    print(f"  Total Schemas: {len(result['all_schemas'])}")
    
    return result


def build_goal_cache_parallel(goals: Set[str], model_name: str, lora_path: str, output_path: str, 
                               chunk_size: int = 1024, gpu_ids: List[int] = [1, 2, 3, 4, 5]):
    """Build goal embedding cache with multi-GPU parallel encoding.
    
    Strategy:
    1. Preprocess: tokenize all goals, split long ones into chunks
    2. Split chunks across GPUs and encode in parallel
    3. Aggregate: average chunk embeddings back to goal embeddings
    """
    from transformers import AutoTokenizer
    
    print(f"\nBuilding goal cache: {output_path}")
    print(f"  {len(goals)} unique goals")
    print(f"  chunk_size={chunk_size}, using GPUs: {gpu_ids}")
    
    goals_list = sorted(goals)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    # Step 1: Preprocess - split goals into chunks
    print("  Step 1: Preprocessing (tokenizing and chunking)...")
    all_chunks = []  # List of (goal_idx, chunk_text)
    goal_to_chunk_range = {}  # goal_idx -> (start, end) in all_chunks
    
    for goal_idx, goal in enumerate(goals_list):
        tokens = tokenizer.encode(goal, add_special_tokens=False)
        
        if len(tokens) <= chunk_size:
            start = len(all_chunks)
            all_chunks.append((goal_idx, goal))
            goal_to_chunk_range[goal_idx] = (start, start + 1)
        else:
            start = len(all_chunks)
            for i in range(0, len(tokens), chunk_size):
                chunk_tokens = tokens[i:i + chunk_size]
                chunk_text = tokenizer.decode(chunk_tokens, skip_special_tokens=True)
                all_chunks.append((goal_idx, chunk_text))
            goal_to_chunk_range[goal_idx] = (start, len(all_chunks))
    
    print(f"  Total chunks: {len(all_chunks)} (from {len(goals_list)} goals)")
    
    # Step 2: Split chunks across GPUs and encode in parallel
    print(f"  Step 2: Parallel encoding on {len(gpu_ids)} GPUs...")
    num_gpus = len(gpu_ids)
    chunk_texts = [c[1] for c in all_chunks]
    
    # Split into equal parts for each GPU
    chunks_per_gpu = len(chunk_texts) // num_gpus + 1
    gpu_work = []
    for i, gpu_id in enumerate(gpu_ids):
        start = i * chunks_per_gpu
        end = min((i + 1) * chunks_per_gpu, len(chunk_texts))
        if start < len(chunk_texts):
            gpu_work.append((gpu_id, chunk_texts[start:end], model_name, lora_path, chunk_size))
    
    print(f"  Work distribution: {[len(w[1]) for w in gpu_work]} chunks per GPU")
    
    # Use multiprocessing to encode in parallel
    mp.set_start_method('spawn', force=True)
    with mp.Pool(processes=len(gpu_work)) as pool:
        results = pool.map(encode_chunk_batch_on_gpu, gpu_work)
    
    # Concatenate results in order
    chunk_embeddings = torch.cat([r for r in results if r is not None], dim=0)
    print(f"  Chunk embeddings shape: {chunk_embeddings.shape}")
    
    # Step 3: Aggregate chunks back to goals
    print("  Step 3: Aggregating...")
    cache = {}
    for goal_idx, goal in enumerate(goals_list):
        start, end = goal_to_chunk_range[goal_idx]
        goal_chunks = chunk_embeddings[start:end]
        goal_emb = goal_chunks.mean(dim=0)
        cache[goal] = goal_emb
    
    torch.save(cache, output_path)
    print(f"  Saved {len(cache)} goal embeddings")


def build_schema_cache(schemas: Set[str], encoder: TextEncoder, output_path: str):
    """Build schema embedding cache (types, predicates, edge types, special tokens).
    
    This is the UNIFIED schema cache used by HeteroGraphEncoder._encode_names.
    """
    print(f"\nBuilding schema cache: {output_path}")
    print(f"  Total schemas: {len(schemas)}")
    
    schemas_list = sorted(schemas)
    embeddings_list = []
    
    batch_size = 64
    for i in range(0, len(schemas_list), batch_size):
        batch = schemas_list[i:i+batch_size]
        embs = encoder.encode(batch)
        embeddings_list.append(embs.cpu())
        
        if (i + batch_size) % 500 < batch_size:
            print(f"  Encoded {min(i+batch_size, len(schemas_list))}/{len(schemas_list)}")
    
    embeddings = torch.cat(embeddings_list, dim=0)
    
    # Save in the format expected by SchemaEmbeddingCache
    cache_data = {
        'schemas': schemas_list,
        'embeddings': embeddings,
        'metadata': {
            'model_name': 'BAAI/bge-m3',
            'num_schemas': len(schemas_list),
            'source': 'build_all_caches.py (complete training data scan)'
        }
    }
    
    torch.save(cache_data, output_path)
    print(f"  Saved {len(schemas_list)} schemas")


def build_raw_cache(data: Dict, encoder: TextEncoder, output_path: str):
    """Build raw embedding cache for no_richtext ablation.
    
    Includes: types, predicates, raw instance names, goals
    """
    print(f"\nBuilding raw cache: {output_path}")
    
    # Combine all unique texts
    all_texts = set()
    all_texts.update(data['types'])
    all_texts.update(data['predicates'])
    all_texts.update(data['raw_names'])
    all_texts.update(data['goals'])
    
    # Add special tokens
    special = ["<global>", "<goal>", "<mask>", "<pad>"]
    all_texts.update(special)
    
    print(f"  Total unique texts: {len(all_texts)}")
    
    cache = {}
    texts_list = sorted(all_texts)
    
    batch_size = 64
    for i in range(0, len(texts_list), batch_size):
        batch = texts_list[i:i+batch_size]
        embs = encoder.encode(batch)
        for j, text in enumerate(batch):
            cache[text] = embs[j].cpu()
        
        if (i + batch_size) % 1000 < batch_size:
            print(f"  Encoded {min(i+batch_size, len(texts_list))}/{len(texts_list)}")
    
    torch.save(cache, output_path)
    print(f"  Saved {len(cache)} raw embeddings")


def _make_text_encoder(
    model_name: str,
    device: str,
    lora_path: str | None,
    max_length: int,
    disable_geometric_head: bool,
) -> TextEncoder:
    return TextEncoder(
        model_name=model_name,
        trainable=False,
        device=device,
        lora_path=lora_path,
        max_length=max_length,
        disable_geometric_head=disable_geometric_head,
    )


def _parse_args():
    parser = argparse.ArgumentParser(description="Build embedding caches for cache-only training/evaluation")
    parser.add_argument("--data", default="data/trace_pretrain", help="Training trace directory")
    parser.add_argument("--cache-dir", default="pretrain/cache", help="Output cache directory")
    parser.add_argument("--model-name", default="BAAI/bge-m3", help="Text encoder backbone")
    parser.add_argument("--lora-path", default="models/output_lora", help="LoRA adapter path")
    parser.add_argument("--disable-geometric-head", action="store_true",
                        help="Do not load hyper_head.pt; generate Euclidean-only caches")
    parser.add_argument("--suffix", default="", help="Optional cache filename suffix, e.g. '_euclidean'")
    parser.add_argument("--skip-base", action="store_true", help="Skip base BGE cache generation")
    parser.add_argument("--gpu-device", default="cuda:5", help="Primary GPU device for single-GPU encoding")
    parser.add_argument("--goal-gpus", default="1,2,3,4,5", help="Comma-separated GPU ids for goal cache encoding")
    return parser.parse_args()


def main():
    args = _parse_args()
    data_path = args.data
    cache_dir = args.cache_dir
    os.makedirs(cache_dir, exist_ok=True)
    
    # Step 1: Scan training data
    print("=" * 60)
    print("Step 1: Scanning training data")
    print("=" * 60)
    data = scan_training_data(data_path)
    
    if not data['goals']:
        print("ERROR: No goals found!")
        return
    
    # GPUs to use for parallel encoding (avoiding GPU:0)
    gpu_ids = [int(x.strip()) for x in args.goal_gpus.split(",") if x.strip()]
    suffix = args.suffix or ""
    if suffix and not suffix.startswith("_"):
        suffix = "_" + suffix
    
    # Step 2: Build LoRA schema cache (types, predicates, edges, special tokens)
    print("\n" + "=" * 60)
    print("Step 2: Building LoRA schema cache")
    print("=" * 60)
    
    lora_encoder = _make_text_encoder(
        model_name=args.model_name,
        device=args.gpu_device,
        lora_path=args.lora_path,
        max_length=512,
        disable_geometric_head=args.disable_geometric_head,
    )
    build_schema_cache(
        data['all_schemas'],
        lora_encoder,
        os.path.join(cache_dir, f"schema_embeddings_BAAI_bge-m3+output_lora{suffix}.pt")
    )
    del lora_encoder
    torch.cuda.empty_cache()
    
    # Step 3: Build LoRA goal cache (parallel on multiple GPUs)
    print("\n" + "=" * 60)
    print("Step 3: Building LoRA goal cache (parallel)")
    print("=" * 60)
    
    build_goal_cache_parallel(
        data['goals'],
        model_name=args.model_name,
        lora_path=args.lora_path,
        output_path=os.path.join(cache_dir, f"goal_embeddings_BAAI_bge-m3+output_lora{suffix}.pt"),
        chunk_size=1024,
        gpu_ids=gpu_ids
    )
    
    # Step 4: Build LoRA raw cache (single GPU, short texts)
    print("\n" + "=" * 60)
    print("Step 4: Building LoRA raw cache")
    print("=" * 60)
    
    lora_encoder = _make_text_encoder(
        model_name=args.model_name,
        device=args.gpu_device,
        lora_path=args.lora_path,
        max_length=512,
        disable_geometric_head=args.disable_geometric_head,
    )
    build_raw_cache(
        data,
        lora_encoder,
        os.path.join(cache_dir, f"raw_embeddings_BAAI_bge-m3+output_lora{suffix}.pt")
    )
    del lora_encoder
    torch.cuda.empty_cache()

    if not args.skip_base:
        # Step 5: Build Base schema cache
        print("\n" + "=" * 60)
        print("Step 5: Building Base schema cache")
        print("=" * 60)

        base_encoder = _make_text_encoder(
            model_name=args.model_name,
            device=args.gpu_device,
            lora_path=None,
            max_length=512,
            disable_geometric_head=True,
        )
        build_schema_cache(
            data['all_schemas'],
            base_encoder,
            os.path.join(cache_dir, "schema_embeddings_BAAI_bge-m3_base.pt")
        )
        del base_encoder
        torch.cuda.empty_cache()

        # Step 6: Build Base goal cache (parallel)
        print("\n" + "=" * 60)
        print("Step 6: Building Base BGE goal cache (parallel)")
        print("=" * 60)

        build_goal_cache_parallel(
            data['goals'],
            model_name=args.model_name,
            lora_path=None,
            output_path=os.path.join(cache_dir, "goal_embeddings_BAAI_bge-m3_base.pt"),
            chunk_size=1024,
            gpu_ids=gpu_ids
        )

        # Step 7: Build Base raw cache (single GPU)
        print("\n" + "=" * 60)
        print("Step 7: Building Base raw cache")
        print("=" * 60)

        base_encoder = _make_text_encoder(
            model_name=args.model_name,
            device=args.gpu_device,
            lora_path=None,
            max_length=512,
            disable_geometric_head=True,
        )
        build_raw_cache(
            data,
            base_encoder,
            os.path.join(cache_dir, "raw_embeddings_BAAI_bge-m3_base.pt")
        )
        del base_encoder
        torch.cuda.empty_cache()
    
    print("\n" + "=" * 60)
    print("COMPLETE!")
    print("=" * 60)
    print("\nGenerated caches:")
    for f in os.listdir(cache_dir):
        if f.endswith('.pt'):
            path = os.path.join(cache_dir, f)
            size = os.path.getsize(path) / 1e6
            print(f"  {f}: {size:.1f} MB")


if __name__ == "__main__":
    main()
