#!/usr/bin/env python3
"""Augment schema embedding caches with UAV planning predicates/types.

Parses one or more UAV PDDL domain files, extracts all types/predicates/actions,
encodes missing schema keys with both LoRA-adapted BGE and base BGE, then saves
augmented caches for planning experiments. By default this covers both the base
and shared-resource UAV domains and writes planning-specific cache files so the
original evaluation caches remain untouched.

Usage:
    python scripts/augment_schema_cache_uav.py --gpu 0
"""
import os
import sys
import re
import argparse

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pretrain.semantics.text_encoder import TextEncoder
from pretrain.semantics.schema_embeddings import SchemaEmbeddingCache


# ---------------------------------------------------------------------------
# 1. Parse PDDL domain
# ---------------------------------------------------------------------------

def parse_pddl_domain(domain_path: str):
    """Extract types, predicates (with typed args), and action names from PDDL."""
    with open(domain_path, "r") as f:
        text = f.read()

    # Types
    types_match = re.search(r"\(:types\s+(.*?)\)", text, re.DOTALL)
    types = set()
    if types_match:
        body = types_match.group(1)
        # e.g. "uav package location altitude weather - object"
        for token in body.split():
            if token == "-":
                continue
            types.add(token.strip())

    # Predicates
    pred_block = re.search(r"\(:predicates\s+(.*?)\)\s*\(:action", text, re.DOTALL)
    predicates = []  # list of (name, [(type, var), ...])
    if pred_block:
        body = pred_block.group(1)
        for m in re.finditer(r"\((\w+)(.*?)\)", body, re.DOTALL):
            pred_name = m.group(1)
            args_str = m.group(2).strip()
            typed_args = []
            if args_str:
                # parse "?u - uav ?l - location" style
                parts = args_str.split("?")
                for part in parts:
                    part = part.strip()
                    if not part:
                        continue
                    tokens = part.split()
                    # tokens: ['u', '-', 'uav'] or ['u']
                    if len(tokens) >= 3 and tokens[1] == "-":
                        typed_args.append(tokens[2])
                    elif len(tokens) >= 1:
                        typed_args.append("object")
            predicates.append((pred_name, typed_args))

    # Action names
    actions = re.findall(r"\(:action\s+(\w+)", text)

    return types, predicates, actions


# ---------------------------------------------------------------------------
# 2. Generate all schema keys the model might look up
# ---------------------------------------------------------------------------

def generate_schema_keys(types, predicates, actions):
    """Generate all possible schema lookup keys for the UAV domain."""
    keys = set()

    # Type names
    for t in types:
        keys.add(t)

    # Predicate bare names and parenthesized forms
    for pred_name, typed_args in predicates:
        keys.add(pred_name)
        keys.add(f"({pred_name})")
        # Full schema: pred(type1,type2)
        if typed_args:
            schema = f"{pred_name}({','.join(typed_args)})"
            keys.add(schema)
        else:
            keys.add(f"{pred_name}()")

    # Action names
    for action in actions:
        keys.add(action)
        keys.add(f"({action})")

    return sorted(keys)


# ---------------------------------------------------------------------------
# 3. Augment a schema cache file
# ---------------------------------------------------------------------------

def augment_cache(
    input_cache_path: str,
    output_cache_path: str,
    new_keys,
    encoder: TextEncoder,
    label: str,
):
    """Load a schema cache, encode missing keys, and save to *output_cache_path*."""
    cache_source = output_cache_path if os.path.exists(output_cache_path) else input_cache_path
    cache = SchemaEmbeddingCache.load(cache_source)
    existing = set(cache.schemas)

    missing = [k for k in new_keys if k not in existing]
    if not missing:
        print(f"  [{label}] No missing keys — cache already complete.")
        return

    print(f"  [{label}] {len(missing)} new keys to encode: {missing[:8]}{'...' if len(missing) > 8 else ''}")

    # Encode in one batch (small set)
    with torch.no_grad():
        new_embs = encoder.encode(missing)  # [M, dim]

    # Append to cache
    new_embs_cpu = new_embs.cpu()
    updated_schemas = cache.schemas + missing
    updated_embeddings = torch.cat([cache.embeddings, new_embs_cpu], dim=0)

    # Save
    cache_data = {
        "schemas": updated_schemas,
        "embeddings": updated_embeddings,
        "metadata": {
            **cache.metadata,
            "augmented_with": "uav_lowalt_domain",
            "augmented_keys": len(missing),
        },
    }
    os.makedirs(os.path.dirname(output_cache_path), exist_ok=True)
    torch.save(cache_data, output_cache_path)
    print(
        f"  [{label}] Saved {len(updated_schemas)} schemas to {output_cache_path} "
        f"(was {len(cache.schemas)}, +{len(missing)})"
    )


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=int, default=5, help="GPU id")
    parser.add_argument(
        "--domains",
        type=str,
        default="data_gen/domains/uav_lowalt/domain.pddl,data_gen/domains/uav_lowalt/domain_shared.pddl",
        help="Comma-separated PDDL domain files to cover",
    )
    parser.add_argument("--lora-path", default="models/output_lora")
    parser.add_argument("--model-name", default="BAAI/bge-m3")
    parser.add_argument(
        "--lora-cache-in",
        default="pretrain/cache/schema_embeddings_BAAI_bge-m3+output_lora.pt",
        help="Existing LoRA schema cache to augment from",
    )
    parser.add_argument(
        "--lora-cache-out",
        default="pretrain/cache/schema_embeddings_BAAI_bge-m3+output_lora_planning_shared.pt",
        help="Output path for augmented LoRA schema cache",
    )
    parser.add_argument(
        "--base-cache-in",
        default="pretrain/cache/schema_embeddings_BAAI_bge-m3_base.pt",
        help="Existing base schema cache to augment from",
    )
    parser.add_argument(
        "--base-cache-out",
        default="pretrain/cache/schema_embeddings_BAAI_bge-m3_base_planning_shared.pt",
        help="Output path for augmented base schema cache",
    )
    args = parser.parse_args()

    device = f"cuda:{args.gpu}"

    domain_paths = [item.strip() for item in args.domains.split(",") if item.strip()]
    if not domain_paths:
        raise ValueError("No domain files supplied")

    # 1. Parse PDDL
    all_types = set()
    all_predicates = []
    all_actions = set()
    seen_predicates = set()
    for domain_path in domain_paths:
        print(f"Parsing {domain_path} ...")
        types, predicates, actions = parse_pddl_domain(domain_path)
        all_types.update(types)
        for pred_name, typed_args in predicates:
            key = (pred_name, tuple(typed_args))
            if key not in seen_predicates:
                all_predicates.append((pred_name, typed_args))
                seen_predicates.add(key)
        all_actions.update(actions)

    print(f"  Types ({len(all_types)}): {sorted(all_types)}")
    print(f"  Predicates ({len(all_predicates)}): {[p[0] for p in all_predicates]}")
    print(f"  Actions ({len(all_actions)}): {sorted(all_actions)}")

    new_keys = generate_schema_keys(all_types, all_predicates, sorted(all_actions))
    print(f"  Total schema keys to ensure: {len(new_keys)}")

    # 2. LoRA-adapted BGE
    lora_cache = args.lora_cache_in
    lora_output = args.lora_cache_out
    print(f"\n=== LoRA BGE ({lora_output}) ===")
    lora_encoder = TextEncoder(
        model_name=args.model_name,
        trainable=False,
        device=device,
        lora_path=args.lora_path,
    )
    augment_cache(lora_cache, lora_output, new_keys, lora_encoder, "LoRA")
    del lora_encoder
    torch.cuda.empty_cache()

    # 3. Base BGE
    base_cache = args.base_cache_in
    base_output = args.base_cache_out
    print(f"\n=== Base BGE ({base_output}) ===")
    base_encoder = TextEncoder(
        model_name=args.model_name,
        trainable=False,
        device=device,
        lora_path=None,
    )
    augment_cache(base_cache, base_output, new_keys, base_encoder, "Base")
    del base_encoder
    torch.cuda.empty_cache()

    print("\nDone. Re-run planning eval to verify no more schema misses.")


if __name__ == "__main__":
    main()
