#!/usr/bin/env python3
"""
STRIPS-HGN Adapted for Next State Prediction (NSP) Task.

Original STRIPS-HGN (Shen et al., NeurIPS 2019/2020):
- Task: Predict heuristic values (distance to goal)
- Output: Single scalar per graph (global feature)

Our Adaptation for NSP:
- Task: Predict whether each candidate relation exists in next state
- Output: Per-node binary classification for _cand nodes

Key Architecture:
- HypergraphsTuple: Batched hypergraph representation
- EncodeProcessDecode: Message passing with iterative refinement
- NodeBlock/EdgeBlock/GlobalBlock: Update functions

Reference: https://github.com/williamshen-nz/STRIPS-HGN
"""

import logging
from collections import namedtuple
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import HeteroData

_log = logging.getLogger(__name__)


# =============================================================================
# Hypergraph Data Structure (Simplified from STRIPS-HGN)
# =============================================================================

class HypergraphsTuple(
    namedtuple(
        "HypergraphsTuple",
        ["nodes", "edges", "receivers", "senders", "globals", "n_node", "n_edge"],
    )
):
    """
    Hypergraph data structure for batched processing.
    
    Attributes:
        nodes: [total_nodes, node_dim] - Node features
        edges: [total_edges, edge_dim] - Edge (hyperedge) features
        receivers: [total_edges, receiver_k] - Receiver node indices per edge
        senders: [total_edges, sender_k] - Sender node indices per edge
        globals: [batch_size, global_dim] - Global features per graph
        n_node: [batch_size] - Number of nodes per graph
        n_edge: [batch_size] - Number of edges per graph
    """
    
    def replace(self, **kwargs):
        """Replace specified fields."""
        return self._replace(**kwargs)
    
    @property
    def total_n_node(self):
        return self.n_node.sum()
    
    @property
    def total_n_edge(self):
        return self.n_edge.sum()
    
    @property
    def batch_size(self):
        return self.n_node.shape[0]
    
    def to(self, device):
        """Move all tensors to device."""
        return HypergraphsTuple(
            nodes=self.nodes.to(device) if self.nodes is not None else None,
            edges=self.edges.to(device) if self.edges is not None else None,
            receivers=self.receivers.to(device) if self.receivers is not None else None,
            senders=self.senders.to(device) if self.senders is not None else None,
            globals=self.globals.to(device) if self.globals is not None else None,
            n_node=self.n_node.to(device),
            n_edge=self.n_edge.to(device),
        )


# =============================================================================
# Aggregators and Broadcast Functions
# =============================================================================

def unsorted_segment_sum(data: torch.Tensor, segment_ids: torch.Tensor, num_segments: int) -> torch.Tensor:
    """Sum data elements by segment."""
    result = torch.zeros(num_segments, data.shape[-1], dtype=data.dtype, device=data.device)
    segment_ids = segment_ids.view(-1, 1).expand(-1, data.shape[-1])
    result.scatter_add_(0, segment_ids, data)
    return result


def broadcast_globals_to_nodes(hypergraph: HypergraphsTuple) -> torch.Tensor:
    """Broadcast global features to all nodes."""
    # Create node-to-graph mapping
    node_graph_idx = torch.repeat_interleave(
        torch.arange(hypergraph.batch_size, device=hypergraph.n_node.device),
        hypergraph.n_node
    )
    return hypergraph.globals[node_graph_idx]


def broadcast_globals_to_edges(hypergraph: HypergraphsTuple) -> torch.Tensor:
    """Broadcast global features to all edges."""
    edge_graph_idx = torch.repeat_interleave(
        torch.arange(hypergraph.batch_size, device=hypergraph.n_edge.device),
        hypergraph.n_edge
    )
    return hypergraph.globals[edge_graph_idx]


def broadcast_sender_nodes_to_edges(hypergraph: HypergraphsTuple) -> torch.Tensor:
    """Gather sender node features for each edge."""
    # senders: [n_edges, sender_k], flatten and gather
    flat_senders = hypergraph.senders.view(-1)  # [n_edges * sender_k]
    # Handle padding (-1 indices) by clamping
    valid_mask = flat_senders >= 0
    safe_senders = flat_senders.clamp(min=0)
    gathered = hypergraph.nodes[safe_senders]  # [n_edges * sender_k, dim]
    gathered = gathered * valid_mask.unsqueeze(-1).float()
    # Reshape and aggregate (mean over sender_k)
    sender_k = hypergraph.senders.shape[1]
    gathered = gathered.view(-1, sender_k, hypergraph.nodes.shape[-1])
    return gathered.mean(dim=1)  # [n_edges, dim]


def broadcast_receiver_nodes_to_edges(hypergraph: HypergraphsTuple) -> torch.Tensor:
    """Gather receiver node features for each edge."""
    flat_receivers = hypergraph.receivers.view(-1)
    valid_mask = flat_receivers >= 0
    safe_receivers = flat_receivers.clamp(min=0)
    gathered = hypergraph.nodes[safe_receivers]
    gathered = gathered * valid_mask.unsqueeze(-1).float()
    receiver_k = hypergraph.receivers.shape[1]
    gathered = gathered.view(-1, receiver_k, hypergraph.nodes.shape[-1])
    return gathered.mean(dim=1)


def aggregate_edges_to_nodes(hypergraph: HypergraphsTuple, use_receivers: bool = True) -> torch.Tensor:
    """Aggregate edge features to nodes (via receivers or senders)."""
    indices = hypergraph.receivers if use_receivers else hypergraph.senders
    flat_indices = indices.view(-1)  # [n_edges * k]
    valid_mask = flat_indices >= 0
    
    # Repeat edge features for each connection
    k = indices.shape[1]
    edge_features_expanded = hypergraph.edges.unsqueeze(1).expand(-1, k, -1)
    edge_features_flat = edge_features_expanded.reshape(-1, hypergraph.edges.shape[-1])
    
    # Mask invalid connections
    edge_features_flat = edge_features_flat * valid_mask.unsqueeze(-1).float()
    safe_indices = flat_indices.clamp(min=0)
    
    # Aggregate
    return unsorted_segment_sum(edge_features_flat, safe_indices, hypergraph.total_n_node)


def aggregate_nodes_to_globals(hypergraph: HypergraphsTuple) -> torch.Tensor:
    """Aggregate node features to global features."""
    node_graph_idx = torch.repeat_interleave(
        torch.arange(hypergraph.batch_size, device=hypergraph.n_node.device),
        hypergraph.n_node
    )
    return unsorted_segment_sum(hypergraph.nodes, node_graph_idx, hypergraph.batch_size)


def aggregate_edges_to_globals(hypergraph: HypergraphsTuple) -> torch.Tensor:
    """Aggregate edge features to global features."""
    edge_graph_idx = torch.repeat_interleave(
        torch.arange(hypergraph.batch_size, device=hypergraph.n_edge.device),
        hypergraph.n_edge
    )
    return unsorted_segment_sum(hypergraph.edges, edge_graph_idx, hypergraph.batch_size)


# =============================================================================
# Building Blocks
# =============================================================================

def make_mlp(input_dim: int, hidden_dim: int, output_dim: int, num_layers: int = 2) -> nn.Module:
    """Create a simple MLP."""
    if num_layers == 1:
        return nn.Linear(input_dim, output_dim)
    
    layers = [nn.Linear(input_dim, hidden_dim), nn.ReLU()]
    for _ in range(num_layers - 2):
        layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.ReLU()])
    layers.append(nn.Linear(hidden_dim, output_dim))
    return nn.Sequential(*layers)


class EdgeBlock(nn.Module):
    """Update edge features based on connected nodes and global features."""
    
    def __init__(
        self,
        edge_model: nn.Module,
        use_edges: bool = True,
        use_receiver_nodes: bool = True,
        use_sender_nodes: bool = True,
        use_globals: bool = True,
    ):
        super().__init__()
        self.edge_model = edge_model
        self.use_edges = use_edges
        self.use_receiver_nodes = use_receiver_nodes
        self.use_sender_nodes = use_sender_nodes
        self.use_globals = use_globals
    
    def forward(self, hypergraph: HypergraphsTuple) -> HypergraphsTuple:
        features_to_collect = []
        
        if self.use_edges:
            features_to_collect.append(hypergraph.edges)
        if self.use_receiver_nodes:
            features_to_collect.append(broadcast_receiver_nodes_to_edges(hypergraph))
        if self.use_sender_nodes:
            features_to_collect.append(broadcast_sender_nodes_to_edges(hypergraph))
        if self.use_globals and hypergraph.globals is not None:
            features_to_collect.append(broadcast_globals_to_edges(hypergraph))
        
        collected = torch.cat(features_to_collect, dim=-1)
        updated_edges = self.edge_model(collected)
        return hypergraph.replace(edges=updated_edges)


class NodeBlock(nn.Module):
    """Update node features based on aggregated edges and global features."""
    
    def __init__(
        self,
        node_model: nn.Module,
        use_received_edges: bool = True,
        use_sent_edges: bool = False,
        use_nodes: bool = True,
        use_globals: bool = True,
    ):
        super().__init__()
        self.node_model = node_model
        self.use_received_edges = use_received_edges
        self.use_sent_edges = use_sent_edges
        self.use_nodes = use_nodes
        self.use_globals = use_globals
    
    def forward(self, hypergraph: HypergraphsTuple) -> HypergraphsTuple:
        features_to_collect = []
        
        if self.use_received_edges:
            features_to_collect.append(aggregate_edges_to_nodes(hypergraph, use_receivers=True))
        if self.use_sent_edges:
            features_to_collect.append(aggregate_edges_to_nodes(hypergraph, use_receivers=False))
        if self.use_nodes:
            features_to_collect.append(hypergraph.nodes)
        if self.use_globals and hypergraph.globals is not None:
            features_to_collect.append(broadcast_globals_to_nodes(hypergraph))
        
        collected = torch.cat(features_to_collect, dim=-1)
        updated_nodes = self.node_model(collected)
        return hypergraph.replace(nodes=updated_nodes)


class GlobalBlock(nn.Module):
    """Update global features based on aggregated nodes and edges."""
    
    def __init__(
        self,
        global_model: nn.Module,
        use_edges: bool = True,
        use_nodes: bool = True,
        use_globals: bool = True,
    ):
        super().__init__()
        self.global_model = global_model
        self.use_edges = use_edges
        self.use_nodes = use_nodes
        self.use_globals = use_globals
    
    def forward(self, hypergraph: HypergraphsTuple) -> HypergraphsTuple:
        features_to_collect = []
        
        if self.use_edges:
            features_to_collect.append(aggregate_edges_to_globals(hypergraph))
        if self.use_nodes:
            features_to_collect.append(aggregate_nodes_to_globals(hypergraph))
        if self.use_globals and hypergraph.globals is not None:
            features_to_collect.append(hypergraph.globals)
        
        collected = torch.cat(features_to_collect, dim=-1)
        updated_globals = self.global_model(collected)
        return hypergraph.replace(globals=updated_globals)


class GraphNetwork(nn.Module):
    """Full Graph Network block: Edge -> Node -> Global updates."""
    
    def __init__(
        self,
        edge_model: nn.Module,
        node_model: nn.Module,
        global_model: Optional[nn.Module] = None,
    ):
        super().__init__()
        self.edge_block = EdgeBlock(edge_model)
        self.node_block = NodeBlock(node_model)
        self.global_block = GlobalBlock(global_model) if global_model else None
    
    def forward(self, hypergraph: HypergraphsTuple) -> HypergraphsTuple:
        hypergraph = self.edge_block(hypergraph)
        hypergraph = self.node_block(hypergraph)
        if self.global_block:
            hypergraph = self.global_block(hypergraph)
        return hypergraph


# =============================================================================
# Encode-Process-Decode Architecture
# =============================================================================

class EncodeProcessDecodeNSP(nn.Module):
    """
    Encode-Process-Decode architecture adapted for NSP task.
    
    - Encoder: Independently encode node/edge/global features
    - Core: Message passing with iterative refinement
    - Decoder: Predict per-node existence probability
    """
    
    def __init__(
        self,
        node_input_dim: int,
        edge_input_dim: int,
        hidden_dim: int = 128,
        num_message_passing_steps: int = 5,
        receiver_k: int = 4,
        sender_k: int = 4,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_steps = num_message_passing_steps
        self.receiver_k = receiver_k
        self.sender_k = sender_k
        
        # Encoder: Project inputs to hidden dimension
        self.node_encoder = make_mlp(node_input_dim, hidden_dim, hidden_dim, num_layers=2)
        self.edge_encoder = make_mlp(edge_input_dim, hidden_dim, hidden_dim, num_layers=2)
        self.global_encoder = nn.Parameter(torch.randn(1, hidden_dim))  # Learned global init
        
        # Core: Message passing network
        # Edge model input: edge + receiver_nodes + sender_nodes + globals
        edge_core_input_dim = hidden_dim * 4
        # Node model input: received_edges + nodes + globals
        node_core_input_dim = hidden_dim * 3
        # Global model input: edges + nodes + globals
        global_core_input_dim = hidden_dim * 3
        
        self.core_edge_model = make_mlp(edge_core_input_dim, hidden_dim, hidden_dim, num_layers=2)
        self.core_node_model = make_mlp(node_core_input_dim, hidden_dim, hidden_dim, num_layers=2)
        self.core_global_model = make_mlp(global_core_input_dim, hidden_dim, hidden_dim, num_layers=2)
        
        # Decoder: Predict per-node y_exist
        self.node_decoder = make_mlp(hidden_dim, hidden_dim, 1, num_layers=2)
        
        # Layer normalization for stability
        self.node_norm = nn.LayerNorm(hidden_dim)
        self.edge_norm = nn.LayerNorm(hidden_dim)
        self.global_norm = nn.LayerNorm(hidden_dim)
    
    def forward(self, hypergraph: HypergraphsTuple) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            hypergraph: Input hypergraph with raw features
            
        Returns:
            node_logits: [total_nodes] - Per-node existence logits
        """
        batch_size = hypergraph.batch_size
        device = hypergraph.nodes.device
        
        # Encode
        nodes = self.node_encoder(hypergraph.nodes)
        edges = self.edge_encoder(hypergraph.edges)
        globals_ = self.global_encoder.expand(batch_size, -1)
        
        latent = HypergraphsTuple(
            nodes=nodes,
            edges=edges,
            receivers=hypergraph.receivers,
            senders=hypergraph.senders,
            globals=globals_,
            n_node=hypergraph.n_node,
            n_edge=hypergraph.n_edge,
        )
        
        # Message passing iterations
        for step in range(self.num_steps):
            # Edge update
            edge_inputs = torch.cat([
                latent.edges,
                broadcast_receiver_nodes_to_edges(latent),
                broadcast_sender_nodes_to_edges(latent),
                broadcast_globals_to_edges(latent),
            ], dim=-1)
            new_edges = self.edge_norm(self.core_edge_model(edge_inputs) + latent.edges)
            
            latent = latent.replace(edges=new_edges)
            
            # Node update
            node_inputs = torch.cat([
                aggregate_edges_to_nodes(latent, use_receivers=True),
                latent.nodes,
                broadcast_globals_to_nodes(latent),
            ], dim=-1)
            new_nodes = self.node_norm(self.core_node_model(node_inputs) + latent.nodes)
            
            latent = latent.replace(nodes=new_nodes)
            
            # Global update
            global_inputs = torch.cat([
                aggregate_edges_to_globals(latent),
                aggregate_nodes_to_globals(latent),
                latent.globals,
            ], dim=-1)
            new_globals = self.global_norm(self.core_global_model(global_inputs) + latent.globals)
            
            latent = latent.replace(globals=new_globals)
        
        # Decode: per-node prediction
        node_logits = self.node_decoder(latent.nodes).squeeze(-1)
        return node_logits


# =============================================================================
# STRIPS-HGN for NSP (Main Model Class)
# =============================================================================

class STRIPSHGNforNSP(nn.Module):
    """
    STRIPS-HGN adapted for Next State Prediction task.
    
    This model operates on HeteroData graphs from our pretrain pipeline,
    converting them to HypergraphsTuple format for processing.
    """
    
    def __init__(
        self,
        hidden_dim: int = 128,
        num_message_passing_steps: int = 5,
        node_feature_dim: int = 64,
        edge_feature_dim: int = 64,
        receiver_k: int = 4,
        sender_k: int = 4,
        max_node_types: int = 1024,
        max_edge_types: int = 1024,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.node_feature_dim = node_feature_dim
        self.edge_feature_dim = edge_feature_dim
        self.receiver_k = receiver_k
        self.sender_k = sender_k
        self.max_node_types = max_node_types
        self.max_edge_types = max_edge_types
        self._warned_node_types = False
        self._warned_edge_types = False
        
        # Node type embedding (for different node types in HeteroData)
        self.node_type_embedding = nn.Embedding(max_node_types, node_feature_dim)
        
        # Edge type embedding
        self.edge_type_embedding = nn.Embedding(max_edge_types, edge_feature_dim)
        
        # Core model
        self.encode_process_decode = EncodeProcessDecodeNSP(
            node_input_dim=node_feature_dim,
            edge_input_dim=edge_feature_dim,
            hidden_dim=hidden_dim,
            num_message_passing_steps=num_message_passing_steps,
            receiver_k=receiver_k,
            sender_k=sender_k,
        )
    
    def hetero_to_hypergraph(
        self,
        data: HeteroData,
        device: torch.device,
    ) -> Tuple[HypergraphsTuple, Dict[str, torch.Tensor], Dict[str, int]]:
        """
        Convert HeteroData to HypergraphsTuple.
        
        Returns:
            hypergraph: HypergraphsTuple
            node_masks: Dict mapping node type -> mask for candidate nodes
            node_offsets: Dict mapping node type -> offset in flattened nodes
        """
        # Collect all nodes and edges
        all_node_features = []
        node_type_to_offset = {}
        node_type_to_indices = {}
        current_offset = 0
        
        # Assign type indices
        node_type_names = list(data.node_types)
        if (len(node_type_names) > self.node_type_embedding.num_embeddings
                and not self._warned_node_types):
            _log.warning(
                "Node type count (%d) exceeds embedding size (%d); using modulo indexing.",
                len(node_type_names),
                self.node_type_embedding.num_embeddings,
            )
            self._warned_node_types = True
        node_type_to_idx = {nt: i for i, nt in enumerate(node_type_names)}
        
        for ntype in data.node_types:
            if hasattr(data[ntype], 'x') and data[ntype].x is not None:
                num_nodes = data[ntype].x.size(0)
            elif hasattr(data[ntype], 'name'):
                num_nodes = len(data[ntype].name)
            else:
                num_nodes = data[ntype].num_nodes if hasattr(data[ntype], 'num_nodes') else 0
            
            if num_nodes == 0:
                continue
            
            node_type_to_offset[ntype] = current_offset
            node_type_to_indices[ntype] = torch.arange(current_offset, current_offset + num_nodes, device=device)
            
            # Create node features from type embedding
            type_idx = node_type_to_idx.get(ntype, 0) % self.node_type_embedding.num_embeddings
            type_features = self.node_type_embedding(
                torch.full((num_nodes,), type_idx, dtype=torch.long, device=device)
            )
            all_node_features.append(type_features)
            current_offset += num_nodes
        
        if not all_node_features:
            # Empty graph
            return None, {}, {}
        
        nodes = torch.cat(all_node_features, dim=0)
        n_nodes = nodes.size(0)
        
        # Collect edges (hyperedges)
        all_edge_features = []
        all_receivers = []
        all_senders = []
        
        edge_type_names = list(data.edge_types)
        if (len(edge_type_names) > self.edge_type_embedding.num_embeddings
                and not self._warned_edge_types):
            _log.warning(
                "Edge type count (%d) exceeds embedding size (%d); using modulo indexing.",
                len(edge_type_names),
                self.edge_type_embedding.num_embeddings,
            )
            self._warned_edge_types = True
        edge_type_to_idx = {et: i for i, et in enumerate(edge_type_names)}
        
        for etype in data.edge_types:
            src_type, rel_type, dst_type = etype
            if src_type not in node_type_to_offset or dst_type not in node_type_to_offset:
                continue
            
            edge_index = data[etype].edge_index
            if edge_index is None or edge_index.size(1) == 0:
                continue
            
            num_edges = edge_index.size(1)
            src_offset = node_type_to_offset[src_type]
            dst_offset = node_type_to_offset[dst_type]
            
            # Translate to global node indices
            src_indices = edge_index[0] + src_offset
            dst_indices = edge_index[1] + dst_offset
            
            # For hypergraph: each edge has senders (src) and receivers (dst)
            # Pad to fixed k
            for i in range(num_edges):
                sender = src_indices[i].unsqueeze(0)
                receiver = dst_indices[i].unsqueeze(0)
                
                # Pad senders and receivers to fixed size
                sender_padded = F.pad(sender, (0, self.sender_k - 1), value=-1)
                receiver_padded = F.pad(receiver, (0, self.receiver_k - 1), value=-1)
                
                all_senders.append(sender_padded)
                all_receivers.append(receiver_padded)
            
            # Edge features from type embedding
            type_idx = edge_type_to_idx.get(etype, 0) % self.edge_type_embedding.num_embeddings
            edge_features = self.edge_type_embedding(
                torch.full((num_edges,), type_idx, dtype=torch.long, device=device)
            )
            all_edge_features.append(edge_features)
        
        if not all_edge_features:
            # No edges - create dummy
            edges = torch.zeros(1, self.edge_feature_dim, device=device)
            senders = torch.zeros(1, self.sender_k, dtype=torch.long, device=device)
            receivers = torch.zeros(1, self.receiver_k, dtype=torch.long, device=device)
            n_edges = 1
        else:
            edges = torch.cat(all_edge_features, dim=0)
            senders = torch.stack(all_senders, dim=0)
            receivers = torch.stack(all_receivers, dim=0)
            n_edges = edges.size(0)
        
        hypergraph = HypergraphsTuple(
            nodes=nodes,
            edges=edges,
            receivers=receivers,
            senders=senders,
            globals=None,
            n_node=torch.tensor([n_nodes], device=device),
            n_edge=torch.tensor([n_edges], device=device),
        )
        
        return hypergraph, node_type_to_indices, node_type_to_offset
    
    def forward(self, data: HeteroData) -> Dict[str, torch.Tensor]:
        """
        Forward pass on HeteroData.
        
        Args:
            data: HeteroData graph with _cand nodes and y_exist labels
            
        Returns:
            Dict mapping node_type -> logits for candidate nodes
        """
        device = next(self.parameters()).device
        data = data.to(device)
        
        # Convert to hypergraph
        hypergraph, node_indices, node_offsets = self.hetero_to_hypergraph(data, device)
        
        if hypergraph is None:
            return {}
        
        # Forward through encode-process-decode
        node_logits = self.encode_process_decode(hypergraph)
        
        # Extract logits for candidate nodes
        results = {}
        for ntype in data.node_types:
            if not ntype.endswith('_cand'):
                continue
            if 'y_exist' not in data[ntype]:
                continue
            if ntype not in node_indices:
                continue
            
            indices = node_indices[ntype]
            results[ntype] = node_logits[indices]
        
        return results


# =============================================================================
# Training and Evaluation Utilities
# =============================================================================

def compute_nsp_loss(
    model: STRIPSHGNforNSP,
    data: HeteroData,
    criterion: nn.Module = None,
) -> Tuple[torch.Tensor, int]:
    """
    Compute NSP loss for a single graph.
    
    Returns:
        loss: BCE loss
        num_candidates: Number of candidate nodes
    """
    if criterion is None:
        criterion = nn.BCEWithLogitsLoss()
    
    outputs = model(data)
    
    total_loss = 0.0
    num_candidates = 0
    
    for ntype, logits in outputs.items():
        if 'y_exist' not in data[ntype]:
            continue
        
        targets = data[ntype]['y_exist'].float().to(logits.device)
        if targets.numel() == 0:
            continue
        
        loss = criterion(logits, targets)
        total_loss = total_loss + loss * targets.numel()
        num_candidates += targets.numel()
    
    if num_candidates == 0:
        return torch.tensor(0.0, requires_grad=True), 0
    
    return total_loss / num_candidates, num_candidates


def compute_accuracy(
    model: STRIPSHGNforNSP,
    data: HeteroData,
) -> Tuple[int, int]:
    """
    Compute accuracy for a single graph.
    
    Returns:
        correct: Number of correct predictions
        total: Total number of candidates
    """
    outputs = model(data)
    
    correct = 0
    total = 0
    
    for ntype, logits in outputs.items():
        if 'y_exist' not in data[ntype]:
            continue
        
        targets = data[ntype]['y_exist'].float().to(logits.device)
        if targets.numel() == 0:
            continue
        
        preds = (torch.sigmoid(logits) > 0.5).float()
        correct += (preds == targets).sum().item()
        total += targets.numel()
    
    return correct, total


if __name__ == "__main__":
    # Quick test
    print("Testing STRIPS-HGN for NSP...")
    
    model = STRIPSHGNforNSP(
        hidden_dim=64,
        num_message_passing_steps=3,
    )
    print(f"Model created with {sum(p.numel() for p in model.parameters())} parameters")
    
    # Create dummy HeteroData
    data = HeteroData()
    data['obj'].x = torch.randn(5, 32)
    data['at_cand'].x = torch.randn(3, 32)
    data['at_cand'].y_exist = torch.tensor([1.0, 0.0, 1.0])
    data['obj', 'to', 'at_cand'].edge_index = torch.tensor([[0, 1, 2], [0, 1, 2]])
    
    outputs = model(data)
    print(f"Outputs: {outputs}")
    
    loss, n = compute_nsp_loss(model, data)
    print(f"Loss: {loss.item():.4f}, Candidates: {n}")
