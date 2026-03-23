#!/usr/bin/env python3
"""Build ALL embedding caches for disentangle LoRA model (schema + goal)."""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.multiprocessing as mp

# Reuse functions from build_all_caches
from pretrain.cache.build_all_caches import (
    scan_training_data, 
    build_goal_cache_parallel,
    build_schema_cache
)
from pretrain.semantics.text_encoder import TextEncoder

def main():
    data_path = "data/trace_pretrain"
    cache_dir = "pretrain/cache"
    lora_path = "models/output_lora_disentangle"
    
    schema_output = os.path.join(cache_dir, "schema_embeddings_BAAI_bge-m3+output_lora_disentangle.pt")
    goal_output = os.path.join(cache_dir, "goal_embeddings_BAAI_bge-m3+output_lora_disentangle.pt")
    
    # Step 1: Scan training data
    print("=" * 60)
    print("Step 1: Scanning training data")
    print("=" * 60)
    data = scan_training_data(data_path)
    
    if not data['goals']:
        print("ERROR: No goals found!")
        return
    
    # GPUs to use (avoid GPU 1 which is busy)
    gpu_ids = [0, 2, 3, 4, 5]
    
    # Step 2: Build schema cache with disentangle LoRA
    print("\n" + "=" * 60)
    print("Step 2: Building disentangle SCHEMA cache")
    print("=" * 60)
    
    encoder = TextEncoder(
        model_name="BAAI/bge-m3",
        trainable=False,
        device="cuda:0",
        lora_path=lora_path,
        max_length=512
    )
    build_schema_cache(data['all_schemas'], encoder, schema_output)
    del encoder
    torch.cuda.empty_cache()
    
    # Step 3: Build goal cache with disentangle LoRA
    print("\n" + "=" * 60)
    print(f"Step 3: Building disentangle GOAL cache with GPUs {gpu_ids}")
    print("=" * 60)
    
    build_goal_cache_parallel(
        data['goals'],
        model_name="BAAI/bge-m3",
        lora_path=lora_path,
        output_path=goal_output,
        chunk_size=1024,
        gpu_ids=gpu_ids
    )
    
    print("\n" + "=" * 60)
    print("COMPLETE!")
    print("=" * 60)
    for f in [schema_output, goal_output]:
        if os.path.exists(f):
            size = os.path.getsize(f) / 1e6
            print(f"  {os.path.basename(f)}: {size:.1f} MB")

if __name__ == "__main__":
    main()
