"""Thread-safe LRU cache for text embeddings.

Caches embeddings computed by TextEncoder to avoid redundant computation.
"""
from collections import OrderedDict
from typing import Optional
import torch


class EmbeddingCache:
    """LRU cache for text embeddings.
    
    Used to cache TextEncoder outputs for frequently seen text inputs
    (e.g., type names, predicate schemas).
    """
    
    def __init__(self, max_size: int = 10000):
        """
        Args:
            max_size: Maximum number of embeddings to cache
        """
        self.max_size = max_size
        self._cache: OrderedDict[str, torch.Tensor] = OrderedDict()
    
    def get(self, key: str) -> Optional[torch.Tensor]:
        """Get cached embedding if exists, moving to end (most recent).
        
        Args:
            key: Text string to look up
        
        Returns:
            Cached embedding tensor or None if not found
        """
        if key in self._cache:
            # Move to end (most recently used)
            self._cache.move_to_end(key)
            return self._cache[key]
        return None
    
    def get_batch(self, keys: list) -> tuple:
        """Get cached embeddings for a batch of keys.
        
        Args:
            keys: List of text strings to look up
        
        Returns:
            Tuple of:
            - cached: List of (key, embedding) for found keys
            - uncached: List of keys not found in cache
        """
        cached = []
        uncached = []
        seen = set()  # Avoid duplicate uncached lookups
        
        for key in keys:
            emb = self.get(key)
            if emb is not None:
                cached.append((key, emb))
            elif key not in seen:
                uncached.append(key)
                seen.add(key)
        
        return cached, uncached
    
    def put(self, key: str, value: torch.Tensor):
        """Cache an embedding.
        
        Args:
            key: Text string
            value: Embedding tensor (will be detached and cloned)
        """
        if key in self._cache:
            self._cache.move_to_end(key)
            return
        
        # Evict oldest if at capacity
        while len(self._cache) >= self.max_size:
            self._cache.popitem(last=False)
        
        # Store detached copy to avoid memory leaks
        self._cache[key] = value.detach().clone()
    
    def get_or_compute(
        self,
        key: str,
        compute_fn,
        device: Optional[torch.device] = None,
    ) -> torch.Tensor:
        """Get cached embedding or compute and cache it.
        
        Args:
            key: Text string
            compute_fn: Function that takes key and returns embedding
            device: Optional device to move result to
        
        Returns:
            Embedding tensor
        """
        cached = self.get(key)
        if cached is not None:
            if device is not None:
                return cached.to(device)
            return cached
        
        # Compute and cache
        value = compute_fn(key)
        self.put(key, value)
        
        if device is not None:
            return value.to(device)
        return value
    
    def clear(self):
        """Clear all cached embeddings."""
        self._cache.clear()
    
    def __len__(self) -> int:
        return len(self._cache)
    
    def __contains__(self, key: str) -> bool:
        return key in self._cache
