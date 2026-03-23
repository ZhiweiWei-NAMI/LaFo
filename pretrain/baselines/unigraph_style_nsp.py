#!/usr/bin/env python3
"""UniGraph-style NSP baseline under the matched symbolic interface.

This implementation ports the core UniGraph idea into the existing runtime:
- LM-grounded text-attributed graph inputs
- transfer-oriented graph pretraining
- task adaptation as candidate-relation NSP

It does not depend on the official UniGraph runtime or DGL. The public model
contract remains unchanged:
- input: RRSG ``HeteroData`` with ``_cand`` nodes and ``y_exist`` labels
- output: ``{candidate_node_type: logits}``
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.nn import TransformerConv, global_mean_pool


DEFAULT_UNIGRAPH_STYLE_TEXT_CACHE = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "cache",
    "unigraph_style_text_cache.pt",
)


def _flatten_attr(value: Any) -> List[Any]:
    if value is None:
        return []
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, (list, tuple)):
        flat: List[Any] = []
        for item in value:
            if isinstance(item, (list, tuple, np.ndarray, torch.Tensor)):
                flat.extend(_flatten_attr(item))
            else:
                flat.append(item)
        return flat
    return [value]


def _num_nodes_from_store(store: Any) -> int:
    if hasattr(store, "x") and isinstance(store.x, torch.Tensor):
        return int(store.x.size(0))
    for attr_name in ("text", "name", "id_idx"):
        values = _flatten_attr(getattr(store, attr_name, None))
        if values:
            return len(values)
    return 0


def _stable_bucket_id(text: str, num_buckets: int) -> int:
    digest = hashlib.sha1(text.encode("utf-8")).hexdigest()
    return int(digest[:8], 16) % max(1, int(num_buckets))


@dataclass
class UniGraphStyleAdapterSnapshot:
    node_text: List[str]
    edge_text: List[str]
    candidate_node_types: List[str]
    candidate_counts: Dict[str, int]


@dataclass
class AdaptedUniGraphBatch:
    node_text_emb: torch.Tensor
    edge_text_emb: torch.Tensor
    edge_index: torch.Tensor
    node_type_ids: torch.Tensor
    edge_role_ids: torch.Tensor
    local_id_idx: torch.Tensor
    candidate_flags: torch.Tensor
    batch: torch.Tensor
    candidate_indices: Dict[str, torch.Tensor]
    snapshot: UniGraphStyleAdapterSnapshot


class UniGraphStyleTextCache:
    """Strict text embedding cache for cache-only UniGraph-style runs."""

    def __init__(self, texts: Sequence[str], embeddings: torch.Tensor, metadata: Optional[Dict[str, Any]] = None):
        self.texts = list(texts)
        self.embeddings = embeddings
        self.metadata = metadata or {}
        self._text_to_idx = {text: idx for idx, text in enumerate(self.texts)}
        self._dim = int(self.embeddings.size(1)) if self.embeddings.ndim == 2 else 0

    @property
    def dim(self) -> int:
        return self._dim

    def __len__(self) -> int:
        return len(self.texts)

    def get_batch(
        self,
        texts: Sequence[str],
        device: Optional[torch.device] = None,
        strict: bool = True,
    ) -> torch.Tensor:
        rows = []
        missing = []
        for text in texts:
            idx = self._text_to_idx.get(text)
            if idx is None:
                missing.append(text)
            else:
                rows.append(self.embeddings[idx])
        if missing:
            sample = ", ".join(repr(item) for item in missing[:5])
            message = (
                f"UniGraph-style text cache miss: {len(missing)} texts missing. "
                f"Examples: {sample}"
            )
            if strict:
                raise KeyError(message)
            zeros = torch.zeros((len(missing), self.dim), dtype=self.embeddings.dtype)
            rows.extend(list(zeros))
        if not rows:
            stacked = torch.empty((0, self.dim), dtype=self.embeddings.dtype)
        else:
            stacked = torch.stack(rows, dim=0)
        if device is not None:
            stacked = stacked.to(device)
        return stacked

    @classmethod
    def load(
        cls,
        path: str,
        device: Optional[torch.device] = None,
    ) -> "UniGraphStyleTextCache":
        if not os.path.exists(path):
            raise FileNotFoundError(f"UniGraph-style text cache not found: {path}")
        payload = torch.load(path, map_location="cpu", weights_only=False)
        cache = cls(
            texts=payload["texts"],
            embeddings=payload["embeddings"],
            metadata=payload.get("metadata", {}),
        )
        if device is not None:
            cache.embeddings = cache.embeddings.to(device)
        return cache


class UniGraphStyleAdapter:
    """Convert RRSG ``HeteroData`` into a homogeneous UniGraph-style view."""

    def __init__(
        self,
        text_cache: UniGraphStyleTextCache,
        node_type_buckets: int = 256,
        edge_role_buckets: int = 64,
        max_local_ids: int = 512,
    ):
        self.text_cache = text_cache
        self.node_type_buckets = int(node_type_buckets)
        self.edge_role_buckets = int(edge_role_buckets)
        self.max_local_ids = int(max_local_ids)

    @staticmethod
    def _texts_for_store(ntype: str, store: Any, n_nodes: int) -> List[str]:
        raw_text = [str(item) for item in _flatten_attr(getattr(store, "text", None))]
        raw_name = [str(item) for item in _flatten_attr(getattr(store, "name", None))]
        local_ids = _flatten_attr(getattr(store, "id_idx", None))
        if len(local_ids) != n_nodes:
            local_ids = list(range(n_nodes))

        if ntype.startswith("rel_"):
            if len(raw_name) == n_nodes:
                return raw_name
            if len(raw_text) == n_nodes:
                return raw_text
            return [ntype for _ in range(n_nodes)]

        if ntype in {"goal", "global"}:
            if len(raw_text) == n_nodes:
                return raw_text
            if len(raw_name) == n_nodes:
                return raw_name
            return [ntype for _ in range(n_nodes)]

        if len(raw_name) == n_nodes:
            return [f"{ntype} {raw_name[idx]}" for idx in range(n_nodes)]
        if len(raw_text) == n_nodes:
            return [f"{ntype} {raw_text[idx]}" for idx in range(n_nodes)]
        return [f"{ntype} {ntype}" for _ in range(n_nodes)]

    @staticmethod
    def collect_text_inventory(graph: Any) -> Dict[str, List[str]]:
        node_texts: List[str] = []
        edge_texts: List[str] = []
        for ntype in graph.node_types:
            store = graph[ntype]
            n_nodes = _num_nodes_from_store(store)
            if n_nodes <= 0:
                continue
            node_texts.extend(UniGraphStyleAdapter._texts_for_store(ntype, store, n_nodes))
        for src_type, role_label, dst_type in graph.edge_types:
            edge_store = graph[(src_type, role_label, dst_type)]
            if not hasattr(edge_store, "edge_index"):
                continue
            n_edges = int(edge_store.edge_index.size(1))
            if n_edges <= 0:
                continue
            edge_texts.extend([str(role_label)] * n_edges)
        return {
            "node_texts": node_texts,
            "edge_texts": edge_texts,
        }

    def adapt(self, graph: Any, device: torch.device) -> AdaptedUniGraphBatch:
        node_lookup: Dict[Tuple[str, int], int] = {}
        node_texts: List[str] = []
        node_type_ids: List[int] = []
        local_id_idx: List[int] = []
        candidate_flags: List[int] = []
        batch_ids: List[int] = []
        candidate_indices: Dict[str, List[int]] = {}

        next_global = 0
        for ntype in graph.node_types:
            store = graph[ntype]
            n_nodes = _num_nodes_from_store(store)
            if n_nodes <= 0:
                continue

            texts = self._texts_for_store(ntype, store, n_nodes)
            ids = _flatten_attr(getattr(store, "id_idx", None))
            if len(ids) != n_nodes:
                ids = list(range(n_nodes))

            store_batch = getattr(store, "batch", None)
            if isinstance(store_batch, torch.Tensor) and store_batch.numel() == n_nodes:
                store_batch_list = store_batch.detach().cpu().tolist()
            else:
                store_batch_list = [0] * n_nodes

            bucket_id = _stable_bucket_id(ntype, self.node_type_buckets)
            is_candidate = int(ntype.endswith("_cand"))

            for local_idx in range(n_nodes):
                node_lookup[(ntype, local_idx)] = next_global
                node_texts.append(texts[local_idx])
                node_type_ids.append(bucket_id)
                local_id_idx.append(int(ids[local_idx]) % self.max_local_ids)
                candidate_flags.append(is_candidate)
                batch_ids.append(int(store_batch_list[local_idx]))
                if is_candidate:
                    candidate_indices.setdefault(ntype, []).append(next_global)
                next_global += 1

        edge_src: List[int] = []
        edge_dst: List[int] = []
        edge_texts: List[str] = []
        edge_role_ids: List[int] = []

        for src_type, role_label, dst_type in graph.edge_types:
            edge_store = graph[(src_type, role_label, dst_type)]
            if not hasattr(edge_store, "edge_index"):
                continue
            edge_index = edge_store.edge_index.detach().cpu()
            n_edges = int(edge_index.size(1))
            if n_edges <= 0:
                continue
            role_text = str(role_label)
            role_bucket = _stable_bucket_id(role_text, self.edge_role_buckets)
            for edge_idx in range(n_edges):
                src_local = int(edge_index[0, edge_idx].item())
                dst_local = int(edge_index[1, edge_idx].item())
                src_global = node_lookup.get((src_type, src_local))
                dst_global = node_lookup.get((dst_type, dst_local))
                if src_global is None or dst_global is None:
                    continue
                edge_src.append(src_global)
                edge_dst.append(dst_global)
                edge_texts.append(role_text)
                edge_role_ids.append(role_bucket)

        node_text_emb = self.text_cache.get_batch(node_texts, device=device, strict=True)
        if edge_texts:
            edge_text_emb = self.text_cache.get_batch(edge_texts, device=device, strict=True)
            edge_index = torch.tensor([edge_src, edge_dst], dtype=torch.long, device=device)
            edge_role_tensor = torch.tensor(edge_role_ids, dtype=torch.long, device=device)
        else:
            edge_text_emb = torch.empty((0, self.text_cache.dim), dtype=node_text_emb.dtype, device=device)
            edge_index = torch.empty((2, 0), dtype=torch.long, device=device)
            edge_role_tensor = torch.empty((0,), dtype=torch.long, device=device)

        snapshot = UniGraphStyleAdapterSnapshot(
            node_text=node_texts,
            edge_text=edge_texts,
            candidate_node_types=sorted(candidate_indices.keys()),
            candidate_counts={key: len(value) for key, value in candidate_indices.items()},
        )

        return AdaptedUniGraphBatch(
            node_text_emb=node_text_emb,
            edge_text_emb=edge_text_emb,
            edge_index=edge_index,
            node_type_ids=torch.tensor(node_type_ids, dtype=torch.long, device=device),
            edge_role_ids=edge_role_tensor,
            local_id_idx=torch.tensor(local_id_idx, dtype=torch.long, device=device),
            candidate_flags=torch.tensor(candidate_flags, dtype=torch.long, device=device),
            batch=torch.tensor(batch_ids, dtype=torch.long, device=device),
            candidate_indices={
                ntype: torch.tensor(indices, dtype=torch.long, device=device)
                for ntype, indices in candidate_indices.items()
            },
            snapshot=snapshot,
        )


class UniGraphStyleNSPModel(nn.Module):
    """PyG implementation of a UniGraph-style NSP backbone."""

    def __init__(
        self,
        text_cache_path: str = DEFAULT_UNIGRAPH_STYLE_TEXT_CACHE,
        hidden_dim: int = 512,
        num_layers: int = 2,
        num_heads: int = 8,
        dropout: float = 0.1,
        node_type_buckets: int = 256,
        edge_role_buckets: int = 64,
        max_local_ids: int = 512,
    ):
        super().__init__()
        self.text_cache_path = text_cache_path
        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)
        self.num_heads = int(num_heads)
        self.dropout_p = float(dropout)
        self.node_type_buckets = int(node_type_buckets)
        self.edge_role_buckets = int(edge_role_buckets)
        self.max_local_ids = int(max_local_ids)

        self.text_cache = UniGraphStyleTextCache.load(text_cache_path)
        self.adapter = UniGraphStyleAdapter(
            text_cache=self.text_cache,
            node_type_buckets=node_type_buckets,
            edge_role_buckets=edge_role_buckets,
            max_local_ids=max_local_ids,
        )

        text_dim = self.text_cache.dim
        if text_dim <= 0:
            raise RuntimeError("UniGraph-style text cache has invalid embedding dimension")
        if self.hidden_dim % self.num_heads != 0:
            raise ValueError("hidden_dim must be divisible by num_heads")

        self.node_text_proj = nn.Linear(text_dim, self.hidden_dim)
        self.edge_text_proj = nn.Linear(text_dim, self.hidden_dim)
        self.node_type_emb = nn.Embedding(self.node_type_buckets, self.hidden_dim)
        self.edge_role_emb = nn.Embedding(self.edge_role_buckets, self.hidden_dim)
        self.local_id_emb = nn.Embedding(self.max_local_ids, self.hidden_dim)
        self.candidate_flag_emb = nn.Embedding(2, self.hidden_dim)

        out_channels = self.hidden_dim // self.num_heads
        self.layers = nn.ModuleList(
            [
                TransformerConv(
                    in_channels=self.hidden_dim,
                    out_channels=out_channels,
                    heads=self.num_heads,
                    concat=True,
                    dropout=self.dropout_p,
                    edge_dim=self.hidden_dim,
                )
                for _ in range(self.num_layers)
            ]
        )
        self.norms = nn.ModuleList([nn.LayerNorm(self.hidden_dim) for _ in range(self.num_layers)])
        self.dropout = nn.Dropout(self.dropout_p)

        self.candidate_head = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.GELU(),
            nn.Dropout(self.dropout_p),
            nn.Linear(self.hidden_dim, 1),
        )
        self.reconstruction_head = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, text_dim),
        )
        self.projector = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
        )

        self._adapter_debug: Optional[UniGraphStyleAdapterSnapshot] = None

    def get_adapter_debug(self) -> Optional[UniGraphStyleAdapterSnapshot]:
        return self._adapter_debug

    def _encode(
        self,
        adapted: AdaptedUniGraphBatch,
        node_text_emb_override: Optional[torch.Tensor] = None,
        edge_keep_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        node_text_emb = node_text_emb_override if node_text_emb_override is not None else adapted.node_text_emb
        x = self.node_text_proj(node_text_emb)
        x = x + self.node_type_emb(adapted.node_type_ids)
        x = x + self.local_id_emb(adapted.local_id_idx)
        x = x + self.candidate_flag_emb(adapted.candidate_flags)

        if adapted.edge_index.numel() == 0:
            return x

        edge_index = adapted.edge_index
        edge_attr = self.edge_text_proj(adapted.edge_text_emb) + self.edge_role_emb(adapted.edge_role_ids)

        if edge_keep_mask is not None:
            edge_index = edge_index[:, edge_keep_mask]
            edge_attr = edge_attr[edge_keep_mask]
            if edge_index.numel() == 0:
                return x

        for layer, norm in zip(self.layers, self.norms):
            residual = x
            x = layer(x, edge_index, edge_attr=edge_attr)
            x = norm(residual + self.dropout(F.gelu(x)))
        return x

    def adapt_graph(self, graph: Any, device: Optional[torch.device] = None) -> AdaptedUniGraphBatch:
        if device is None:
            device = next(self.parameters()).device
        adapted = self.adapter.adapt(graph, device=device)
        self._adapter_debug = adapted.snapshot
        return adapted

    def forward(self, graph: Any) -> Dict[str, torch.Tensor]:
        device = next(self.parameters()).device
        adapted = self.adapt_graph(graph, device=device)
        x = self._encode(adapted)
        logits_all = self.candidate_head(x).squeeze(-1)
        return {
            ntype: logits_all.index_select(0, indices)
            for ntype, indices in adapted.candidate_indices.items()
        }


def compute_unigraph_style_nsp_loss(
    model: UniGraphStyleNSPModel,
    graph: Any,
    criterion: nn.Module,
) -> Tuple[torch.Tensor, int]:
    outputs = model(graph)
    losses: List[torch.Tensor] = []
    total = 0
    device = next(model.parameters()).device

    for ntype, logits in outputs.items():
        if "y_exist" not in graph[ntype]:
            continue
        targets = graph[ntype]["y_exist"].float().to(device)
        if targets.numel() == 0:
            continue
        losses.append(criterion(logits, targets))
        total += int(targets.numel())

    if not losses:
        zero = torch.zeros((), device=device)
        return zero, 0
    return torch.stack(losses).mean(), total


def compute_unigraph_style_pretrain_loss(
    model: UniGraphStyleNSPModel,
    graph: Any,
    mask_ratio: float = 0.15,
    edge_dropout: float = 0.1,
    recon_weight: float = 1.0,
    consistency_weight: float = 0.2,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    device = next(model.parameters()).device
    adapted = model.adapt_graph(graph, device=device)
    num_nodes = int(adapted.node_text_emb.size(0))
    if num_nodes <= 0:
        zero = torch.zeros((), device=device)
        return zero, {"reconstruction": 0.0, "consistency": 0.0}

    mask_count = max(1, int(round(mask_ratio * num_nodes)))
    perm1 = torch.randperm(num_nodes, device=device)
    perm2 = torch.randperm(num_nodes, device=device)
    mask1 = perm1[:mask_count]
    mask2 = perm2[:mask_count]

    view1_node_text = adapted.node_text_emb.clone()
    view2_node_text = adapted.node_text_emb.clone()
    view1_node_text[mask1] = 0.0
    view2_node_text[mask2] = 0.0

    edge_keep_mask1 = None
    edge_keep_mask2 = None
    if adapted.edge_index.numel() > 0 and edge_dropout > 0.0:
        edge_keep_mask1 = torch.rand(adapted.edge_index.size(1), device=device) >= edge_dropout
        edge_keep_mask2 = torch.rand(adapted.edge_index.size(1), device=device) >= edge_dropout

    x1 = model._encode(adapted, node_text_emb_override=view1_node_text, edge_keep_mask=edge_keep_mask1)
    x2 = model._encode(adapted, node_text_emb_override=view2_node_text, edge_keep_mask=edge_keep_mask2)

    recon_pred = model.reconstruction_head(x1.index_select(0, mask1))
    recon_target = adapted.node_text_emb.index_select(0, mask1)
    recon_loss = F.mse_loss(recon_pred, recon_target)

    graph_emb1 = global_mean_pool(x1, adapted.batch)
    graph_emb2 = global_mean_pool(x2, adapted.batch)
    proj1 = F.normalize(model.projector(graph_emb1), dim=-1)
    proj2 = F.normalize(model.projector(graph_emb2), dim=-1)
    consistency_loss = 1.0 - (proj1 * proj2).sum(dim=-1).mean()

    total_loss = recon_weight * recon_loss + consistency_weight * consistency_loss
    return total_loss, {
        "reconstruction": float(recon_loss.detach().cpu()),
        "consistency": float(consistency_loss.detach().cpu()),
    }


def load_unigraph_style_nsp_model(
    checkpoint_path: str,
    device: str = "cpu",
    text_cache_path: Optional[str] = None,
) -> UniGraphStyleNSPModel:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = checkpoint.get("config", {})
    model = UniGraphStyleNSPModel(
        text_cache_path=text_cache_path or config.get("text_cache_path", DEFAULT_UNIGRAPH_STYLE_TEXT_CACHE),
        hidden_dim=config.get("hidden_dim", 512),
        num_layers=config.get("num_layers", 2),
        num_heads=config.get("num_heads", 8),
        dropout=config.get("dropout", 0.1),
        node_type_buckets=config.get("node_type_buckets", 256),
        edge_role_buckets=config.get("edge_role_buckets", 64),
        max_local_ids=config.get("max_local_ids", 512),
    ).to(device)

    state_dict = checkpoint.get("model_state_dict", checkpoint)
    incompatible = model.load_state_dict(state_dict, strict=False)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        print(
            "[Warning] UniGraph-style checkpoint mismatch: "
            f"missing={len(incompatible.missing_keys)}, "
            f"unexpected={len(incompatible.unexpected_keys)}"
        )
    model.eval()
    return model


def export_unigraph_style_debug(graph: Any, device: str = "cpu") -> UniGraphStyleAdapterSnapshot:
    cache = UniGraphStyleTextCache.load(DEFAULT_UNIGRAPH_STYLE_TEXT_CACHE)
    adapter = UniGraphStyleAdapter(cache)
    adapted = adapter.adapt(graph, device=torch.device(device))
    return adapted.snapshot
