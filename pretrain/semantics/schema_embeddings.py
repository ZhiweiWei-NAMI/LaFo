#!/usr/bin/env python3
"""Schema Embedding Cache - Load Only.

All cache building is done by pretrain/cache/build_all_caches.py.
This module only provides the SchemaEmbeddingCache class for loading and using cached embeddings.

Usage:
    cache = SchemaEmbeddingCache.load("pretrain/cache/schema_embeddings.pt")
    emb = cache.get("at(person,city)")
"""
from __future__ import annotations

import os
from typing import Dict, List, Optional

import torch


class SchemaEmbeddingCache:
    """Precomputed schema embedding cache (load-only).
    
    Storage format (.pt):
    {
        "schemas": ["at(person,city)", "connected(city,city)", ...],
        "embeddings": Tensor[N, 1024],
        "metadata": {...}
    }
    """
    
    def __init__(
        self,
        schemas: List[str],
        embeddings: torch.Tensor,
        metadata: Dict = None,
    ):
        """Construct from data (called by load)."""
        self.schemas = schemas
        self.embeddings = embeddings  # [N, dim]
        self.metadata = metadata or {}
        
        self._schema_to_idx: Dict[str, int] = {s: i for i, s in enumerate(schemas)}
        self._dim = embeddings.size(1) if embeddings.numel() > 0 else 1024
    
    @property
    def dim(self) -> int:
        return self._dim
    
    def __len__(self) -> int:
        return len(self.schemas)
    
    def __contains__(self, schema: str) -> bool:
        return schema in self._schema_to_idx
    
    def get(self, schema: str, default: Optional[torch.Tensor] = None) -> Optional[torch.Tensor]:
        """Get embedding for a single schema."""
        if schema in self._schema_to_idx:
            idx = self._schema_to_idx[schema]
            return self.embeddings[idx]
        return default
    
    def get_batch(self, schemas: List[str], device: torch.device = None) -> torch.Tensor:
        """Get embeddings for a batch of schemas.
        
        Returns zero vectors for unknown schemas with a warning.
        """
        result = []
        missing = []
        
        for s in schemas:
            if s in self._schema_to_idx:
                result.append(self.embeddings[self._schema_to_idx[s]])
            else:
                missing.append(s)
                result.append(torch.zeros(self._dim))
        
        if missing:
            print(f"[SchemaCache] Warning: {len(missing)} unknown schemas, using zero vectors")
            for s in missing[:3]:
                print(f"  - '{s}'")
        
        stacked = torch.stack(result, dim=0)
        if device is not None:
            stacked = stacked.to(device)
        return stacked
    
    def to(self, device: torch.device) -> "SchemaEmbeddingCache":
        """Move to specified device."""
        self.embeddings = self.embeddings.to(device)
        return self
    
    @classmethod
    def load(cls, path: str, device: torch.device = None) -> "SchemaEmbeddingCache":
        """Load from file. Supports both structured format and flat dict format."""
        data = torch.load(path, map_location="cpu", weights_only=False)
        
        # Check if structured format (has 'schemas' key) or flat dict format
        if "schemas" in data:
            # Structured format: {schemas: [...], embeddings: tensor, metadata: {...}}
            cache = cls(
                schemas=data["schemas"],
                embeddings=data["embeddings"],
                metadata=data.get("metadata", {}),
            )
        else:
            # Flat dict format: {name: embedding_tensor, ...}
            # Convert to structured format
            schemas = list(data.keys())
            embeddings = torch.stack([data[s] for s in schemas])
            cache = cls(
                schemas=schemas,
                embeddings=embeddings,
                metadata={"format": "converted_from_flat"},
            )
        
        if device is not None:
            cache.to(device)
        print(f"[SchemaCache] Loaded {len(cache)} schemas from {path}")
        return cache
