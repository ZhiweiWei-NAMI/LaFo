from typing import Dict, List
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import HeteroData
from torch_geometric.utils import scatter
from torch_geometric.nn import Set2Set

from pretrain.semantics.text_encoder import TextEncoder
from pretrain.semantics.embedding_cache import EmbeddingCache
from pretrain.semantics.schema_embeddings import SchemaEmbeddingCache
from typing import Tuple
class EuclideanTransformerLayer(nn.Module):
    """Standard Transformer layer operating in Euclidean space."""
    def __init__(self, hidden: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(hidden, num_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(hidden)
        self.norm2 = nn.LayerNorm(hidden)
        self.ffn = nn.Sequential(
            nn.Linear(hidden, hidden * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden * 4, hidden),
            nn.Dropout(dropout),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: torch.Tensor = None,
        key_padding_mask: torch.Tensor = None,
    ) -> torch.Tensor:
        attn_out, _ = self.attn(
            x,
            x,
            x,
            attn_mask=attn_mask,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        x = self.norm1(x + self.dropout(attn_out))
        ffn_out = self.ffn(x)
        x = self.norm2(x + self.dropout(ffn_out))
        return x


class EuclideanTemporalTransformer(nn.Module):
    """Temporal Transformer operating fully in Euclidean space (tangent space)."""
    def __init__(
        self,
        hidden: int = 768,
        num_layers: int = 6,
        num_heads: int = 12,
        dropout: float = 0.1,
        max_seq_len: int = 64,
        hyperbolic_dim: int = 1024,
        project_text_to_tangent: bool = True,
    ):
        super().__init__()
        self.hidden = hidden
        self.aug_dim = hidden + 1
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.max_seq_len = max_seq_len
        self.hyperbolic_dim = hyperbolic_dim
        self.project_text_to_tangent = project_text_to_tangent

        self.time_embedding = nn.Embedding(max_seq_len, hidden)
        self.layers = nn.ModuleList([
            EuclideanTransformerLayer(hidden, num_heads, dropout)
            for _ in range(num_layers)
        ])
        self.goal_proj = nn.Linear(1024 + 1, hidden)
        self.out_norm = nn.LayerNorm(hidden)

    def _create_prefix_causal_mask(
        self,
        seq_len: int,
        prefix_len: int,
        device: torch.device,
    ) -> torch.Tensor:
        mask = torch.full((seq_len, seq_len), float('-inf'), device=device)
        mask[:prefix_len, :prefix_len] = 0.0
        mask[prefix_len:, :prefix_len] = 0.0
        target_len = seq_len - prefix_len
        if target_len > 0:
            causal_indices = torch.tril(torch.ones(target_len, target_len, device=device))
            mask[prefix_len:, prefix_len:] = torch.where(
                causal_indices == 1,
                torch.zeros_like(causal_indices),
                torch.full_like(causal_indices, float('-inf')),
            )
        return mask

    def forward(
        self,
        x: torch.Tensor,
        goal_emb: torch.Tensor = None,
        step_ids: torch.Tensor = None,
        padding_mask: torch.Tensor = None,
    ) -> torch.Tensor:
        B, L, _ = x.shape
        device = x.device

        if step_ids is None:
            step_ids = torch.arange(L, device=device).unsqueeze(0).expand(B, -1)
        step_ids = step_ids.clamp(0, self.max_seq_len - 1)
        time_emb = self.time_embedding(step_ids)
        x_feat = x[..., :-1] + time_emb
        x = torch.cat([x_feat, x[..., -1:]], dim=-1)

        prefix_len = 0
        if goal_emb is not None:
            R = 1.0
            goal_aug, goal_hierarchy = tangent_with_hierarchy(
                goal_emb,
                self.hyperbolic_dim,
                R=R,
                project_to_tangent=self.project_text_to_tangent,
            )
            goal_feat = self.goal_proj(goal_aug)
            goal_token = torch.cat([goal_feat, goal_hierarchy.unsqueeze(-1)], dim=-1)
            x = torch.cat([goal_token.unsqueeze(1), x], dim=1)
            prefix_len = 1
            if padding_mask is not None:
                goal_pad = torch.zeros(B, 1, dtype=torch.bool, device=device)
                padding_mask = torch.cat([goal_pad, padding_mask], dim=1)

        total_len = x.size(1)
        attn_mask = self._create_prefix_causal_mask(total_len, prefix_len, device)

        out_feat = x[..., :-1]
        hierarchy = x[..., -1:]
        for layer in self.layers:
            out_feat = layer(out_feat, attn_mask=attn_mask, key_padding_mask=padding_mask)

        out_feat = self.out_norm(out_feat)
        out = torch.cat([out_feat, hierarchy], dim=-1)
        if goal_emb is not None:
            out = out[:, prefix_len:, :]
        return out


@torch.jit.script
def poincare_distance_to_origin(x: torch.Tensor, c: float = 1.0, eps: float = 1e-5) -> torch.Tensor:
    """Compute distance from points to origin in Poincaré ball.
    
    d(0, x) = (2/sqrt(c)) * arctanh(sqrt(c) * ||x||)
    
    Args:
        x: [..., D] points in Poincaré ball
        c: Curvature (default 1.0)
        eps: Numerical stability epsilon
    
    Returns:
        distances: [...] distances to origin (represents hierarchy level)
    """
    sqrt_c = c ** 0.5
    x_norm = torch.linalg.norm(x, dim=-1).clamp(max=1-eps)
    return (2.0 / sqrt_c) * torch.atanh(sqrt_c * x_norm)


def tangent_with_hierarchy(
    x: torch.Tensor,
    hyperbolic_dim: int,
    R: float = 1.0,
    project_to_tangent: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Project to tangent space and append hierarchy level.

    Returns:
        x_aug: [..., D+1] tangent features with appended hierarchy scalar
        hierarchy: [...] hierarchy levels (distance to origin)
    """
    if not project_to_tangent:
        hierarchy = torch.zeros(x.shape[:-1], device=x.device, dtype=x.dtype)
        x_aug = torch.cat([x, hierarchy.unsqueeze(-1)], dim=-1)
        return x_aug, hierarchy

    def _project_to_tangent(x_hyp: torch.Tensor, radius: float) -> torch.Tensor:
        x_norm = torch.linalg.norm(x_hyp, dim=-1, keepdim=True).clamp(min=1e-15)
        r_norm = (x_norm / radius).clamp(max=0.90)
        scale_factor = (radius / x_norm) * torch.atanh(r_norm)
        return x_hyp * scale_factor

    if hyperbolic_dim <= 0:
        hierarchy = torch.zeros(x.shape[:-1], device=x.device, dtype=x.dtype)
        x_tangent = x
    else:
        if hyperbolic_dim >= x.size(-1):
            x_hyp = x
            x_euc = None
        else:
            x_hyp = x[..., :hyperbolic_dim]
            x_euc = x[..., hyperbolic_dim:]

        x_hyp_tangent = _project_to_tangent(x_hyp, R)
        x_tangent = x_hyp_tangent if x_euc is None or x_euc.numel() == 0 else torch.cat(
            [x_hyp_tangent, x_euc], dim=-1
        )
        hierarchy = poincare_distance_to_origin(x_hyp, c=1.0)

    x_aug = torch.cat([x_tangent, hierarchy.unsqueeze(-1)], dim=-1)
    return x_aug, hierarchy


class NodeTokenScorer(nn.Module):
    """Learned salience scorer for selecting which nodes become Transformer tokens.
    
    Completely semantic: only uses node embeddings (which already encode
    text semantics + numeric features + structural context from GINE).
    No type/schema/label heuristics.
    """
    def __init__(self, hidden: int):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute salience scores for all nodes.
        
        Args:
            x: [N_total, hidden] - node embeddings after GINE
        Returns:
            scores: [N_total] - per-node salience scores
        """
        return self.mlp(x).squeeze(-1)


class SemanticEdgeEncoder(nn.Module):
    """Encode edge features from text semantics + numeric slots.
    
    Completely semantic: no label/type-based logic.
    - edge_text_emb: [E, text_dim] from TextEncoder (predicate schema)
    - edge_numerics: [E, num_slots] normalized numeric values
    
    Output: [E, hidden+1] fused edge representation for GINE.
    """
    def __init__(
        self,
        text_dim: int = 1024,
        num_slots: int = 3,
        hidden: int = 256,
        hyperbolic_dim: int = 1024,
        project_text_to_tangent: bool = True,
    ):
        super().__init__()
        self.text_dim = text_dim
        self.num_slots = num_slots
        self.hidden = hidden
        self.hyperbolic_dim = hyperbolic_dim
        self.project_text_to_tangent = project_text_to_tangent
        self.text_in_dim = text_dim + 1
        
        # Project text embedding to hidden
        self.text_proj = nn.Sequential(
            nn.Linear(self.text_in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
        )
        
        # Project numeric slots to hidden
        self.num_proj = nn.Sequential(
            nn.Linear(num_slots, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
        )
        
        # Gated fusion: learn how to combine text and numeric
        self.gate = nn.Sequential(
            nn.Linear(hidden * 2, hidden),
            nn.Sigmoid(),
        )
    
    def forward(
        self,
        edge_text_emb: torch.Tensor,
        edge_numerics: torch.Tensor,
    ) -> torch.Tensor:
        """Fuse text and numeric edge features.
        
        Args:
            edge_text_emb: [E, text_dim] - semantic embedding of edge schema
            edge_numerics: [E, num_slots] - normalized numeric values
        
        Returns:
            edge_attr: [E, hidden+1] - fused edge representation
        """
        # Tangent-space augmentation with explicit hierarchy scalar.
        R = 1.0
        edge_text_aug, edge_hierarchy = tangent_with_hierarchy(
            edge_text_emb,
            self.hyperbolic_dim,
            R=R,
            project_to_tangent=self.project_text_to_tangent,
        )
        
        h_text = self.text_proj(edge_text_aug)  # [E, hidden]
        h_num = self.num_proj(edge_numerics)    # [E, hidden]
        
        # Gated fusion: g * h_text + (1-g) * h_num
        combined = torch.cat([h_text, h_num], dim=-1)  # [E, hidden*2]
        gate = self.gate(combined)  # [E, hidden]
        
        edge_attr_hidden = gate * h_text + (1 - gate) * h_num
        return torch.cat([edge_attr_hidden, edge_hierarchy.unsqueeze(-1)], dim=-1)


class HierarchyAwareAttention(nn.Module):
    """Multi-head attention with hierarchy-aware bias.
    
    Adds bias based on hyperbolic norm (hierarchy depth):
    - Nodes with larger norm (more specific) attend more to nodes with smaller norm (more abstract)
    - This implements teleological reasoning: specific states attend to abstract goals
    """
    def __init__(self, hidden: int, num_heads: int, dropout: float = 0.1, hierarchy_lambda: float = 0.5):
        super().__init__()
        self.hidden = hidden
        self.num_heads = num_heads
        self.head_dim = hidden // num_heads
        self.hierarchy_lambda = hierarchy_lambda
        
        self.q_proj = nn.Linear(hidden, hidden)
        self.k_proj = nn.Linear(hidden, hidden)
        self.v_proj = nn.Linear(hidden, hidden)
        self.out_proj = nn.Linear(hidden, hidden)
        self.dropout = nn.Dropout(dropout)
        
        self.scale = self.head_dim ** -0.5
    
    def forward(
        self, 
        x: torch.Tensor, 
        attn_mask: torch.Tensor = None,
        key_padding_mask: torch.Tensor = None,
        hierarchy_levels: torch.Tensor = None,
    ) -> torch.Tensor:
        """Forward with hierarchy bias.
        
        Args:
            x: [B, L, hidden+1] - input in tangent space with hierarchy scalar
            attn_mask: [L, L] additive mask
            key_padding_mask: [B, L] True for padded positions
            hierarchy_levels: [B, L] hierarchy level (distance to origin)
        """
        B, L, _ = x.shape
        x_feat = x[..., :-1]
        if hierarchy_levels is None:
            hierarchy_levels = x[..., -1]
        
        Q = self.q_proj(x_feat).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        K = self.k_proj(x_feat).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        V = self.v_proj(x_feat).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        
        # Scaled dot-product attention
        attn_scores = torch.matmul(Q, K.transpose(-2, -1)) * self.scale  # [B, H, L, L]
        
        # Add hierarchy bias: specific nodes (large norm) attend more to abstract nodes (small norm)
        if hierarchy_levels is not None and self.hierarchy_lambda > 0:
            # bias[i,j] = lambda * (level[i] - level[j])
            # Positive when query is more specific than key -> boost attention
            h_q = hierarchy_levels.unsqueeze(-1)  # [B, L, 1]
            h_k = hierarchy_levels.unsqueeze(-2)  # [B, 1, L]
            dist_diff = h_q - h_k
            hierarchy_bias = self.hierarchy_lambda * torch.tanh(dist_diff)  # [B, L, L]
            attn_scores = attn_scores + hierarchy_bias.unsqueeze(1)
        
        if attn_mask is not None:
            attn_scores = attn_scores + attn_mask.unsqueeze(0).unsqueeze(0)
        
        if key_padding_mask is not None:
            attn_scores = attn_scores.masked_fill(
                key_padding_mask.unsqueeze(1).unsqueeze(2), float('-inf')
            )
        
        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        
        out = torch.matmul(attn_weights, V)
        out = out.transpose(1, 2).contiguous().view(B, L, self.hidden)
        out = self.out_proj(out)
        
        return out


class HierarchyAwareTransformerLayer(nn.Module):
    """Transformer layer with hierarchy-aware attention."""
    def __init__(self, hidden: int, num_heads: int, dropout: float = 0.1, hierarchy_lambda: float = 0.5):
        super().__init__()
        self.attn = HierarchyAwareAttention(hidden, num_heads, dropout, hierarchy_lambda)
        self.norm1 = nn.LayerNorm(hidden)
        self.norm2 = nn.LayerNorm(hidden)
        self.ffn = nn.Sequential(
            nn.Linear(hidden, hidden * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden * 4, hidden),
            nn.Dropout(dropout),
        )
    
    def forward(
        self, 
        x: torch.Tensor, 
        attn_mask: torch.Tensor = None,
        key_padding_mask: torch.Tensor = None,
        hierarchy_levels: torch.Tensor = None,
    ) -> torch.Tensor:
        x_feat = x[..., :-1]
        hierarchy = x[..., -1:]
        
        attn_out = self.attn(x, attn_mask, key_padding_mask, hierarchy_levels)
        x_feat = self.norm1(x_feat + attn_out)
        ffn_out = self.ffn(x_feat)
        x_feat = self.norm2(x_feat + ffn_out)
        
        return torch.cat([x_feat, hierarchy], dim=-1)


class TemporalTransformer(nn.Module):
    """Temporal Transformer for processing sequences of graph states.
    
    Uses Prefix-Causal attention with hierarchy-aware bias:
    - Prefix (Goal): Fully visible to all positions (conditioning)
    - Target (Subsequent States): Causal attention (generation)
    - Hierarchy bias: Specific states (larger hyperbolic norm) attend more to abstract goals
    
    State embeddings are in tangent space with explicit hierarchy scalars.
    """
    def __init__(
        self,
        hidden: int = 768,
        num_layers: int = 6,
        num_heads: int = 12,
        dropout: float = 0.1,
        max_seq_len: int = 64,
        hyperbolic_dim: int = 1024,
        hierarchy_lambda: float = 0.5,
        project_text_to_tangent: bool = True,
    ):
        super().__init__()
        self.hidden = hidden
        self.aug_dim = hidden + 1
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.max_seq_len = max_seq_len
        self.hyperbolic_dim = hyperbolic_dim
        self.hierarchy_lambda = hierarchy_lambda
        self.project_text_to_tangent = project_text_to_tangent
        
        # Learnable time/position embeddings
        self.time_embedding = nn.Embedding(max_seq_len, hidden)
        
        # Hierarchy-aware transformer layers
        self.layers = nn.ModuleList([
            HierarchyAwareTransformerLayer(hidden, num_heads, dropout, hierarchy_lambda)
            for _ in range(num_layers)
        ])
        
        # Goal conditioning projection (goal -> prefix token)
        self.goal_proj = nn.Linear(1024 + 1, hidden)  # BGE-m3 dim + hierarchy -> hidden
        
        # Output layer norm
        self.out_norm = nn.LayerNorm(hidden)
    
    def _create_prefix_causal_mask(
        self, 
        seq_len: int, 
        prefix_len: int, 
        device: torch.device
    ) -> torch.Tensor:
        """Create Prefix-Causal attention mask.
        
        Structure: [Goal, S_0, S_1, S_2, ...]
        - Prefix (Goal): Can see itself (bidirectional within prefix)
        - Target (States): Can see prefix + past states (causal)
        
        Args:
            seq_len: Total sequence length (prefix + target)
            prefix_len: Length of prefix (goal tokens)
            device: Torch device
        
        Returns:
            mask: [seq_len, seq_len] where -inf means "do not attend", 0 means "attend"
        """
        # Initialize all masked (will selectively unmask)
        mask = torch.full((seq_len, seq_len), float('-inf'), device=device)
        
        # 1. Prefix tokens can see all prefix tokens (bidirectional)
        mask[:prefix_len, :prefix_len] = 0.0
        
        # 2. Target tokens can see prefix (conditioning)
        mask[prefix_len:, :prefix_len] = 0.0
        
        # 3. Target tokens can see themselves and past (causal)
        target_len = seq_len - prefix_len
        if target_len > 0:
            # Create lower triangular mask for target portion
            causal_indices = torch.tril(torch.ones(target_len, target_len, device=device))
            mask[prefix_len:, prefix_len:] = torch.where(
                causal_indices == 1, 
                torch.zeros_like(causal_indices), 
                torch.full_like(causal_indices, float('-inf'))
            )
        
        return mask
    
    def forward(
        self,
        x: torch.Tensor,
        goal_emb: torch.Tensor = None,
        step_ids: torch.Tensor = None,
        padding_mask: torch.Tensor = None,
    ) -> torch.Tensor:
        """Forward pass with Prefix-Causal attention.
        
        Args:
            x: [B, L, hidden+1] - sequence of state graph embeddings
            goal_emb: [B, 1024] - goal state embedding (required for planning)
            step_ids: [B, L] - time step indices for positional encoding
            padding_mask: [B, L] - True for padded positions
        
        Returns:
            out: [B, L, hidden+1] - refined state embeddings (goal token removed)
        """
        B, L, _ = x.shape
        device = x.device
        
        # Add time embeddings in tangent space
        if step_ids is None:
            step_ids = torch.arange(L, device=device).unsqueeze(0).expand(B, -1)
        step_ids = step_ids.clamp(0, self.max_seq_len - 1)
        time_emb = self.time_embedding(step_ids)  # [B, L, hidden]
        
        x_feat = x[..., :-1] + time_emb
        x = torch.cat([x_feat, x[..., -1:]], dim=-1)
        
        # Prepend goal token as prefix
        prefix_len = 0
        if goal_emb is not None:
            R = 1.0
            goal_aug, goal_hierarchy = tangent_with_hierarchy(
                goal_emb,
                self.hyperbolic_dim,
                R=R,
                project_to_tangent=self.project_text_to_tangent,
            )
            goal_feat = self.goal_proj(goal_aug)
            goal_token = torch.cat([goal_feat, goal_hierarchy.unsqueeze(-1)], dim=-1)
            x = torch.cat([goal_token.unsqueeze(1), x], dim=1)  # [B, 1+L, hidden+1]
            prefix_len = 1
            if padding_mask is not None:
                goal_pad = torch.zeros(B, 1, dtype=torch.bool, device=device)
                padding_mask = torch.cat([goal_pad, padding_mask], dim=1)
        
        total_len = x.size(1)
        
        # Create Prefix-Causal attention mask
        attn_mask = self._create_prefix_causal_mask(total_len, prefix_len, device)
        
        # Apply hierarchy-aware transformer layers
        if self.num_layers > 0:
            out = x
            for layer in self.layers:
                hierarchy_levels = out[..., -1]  # [B, 1+L]
                out = layer(out, attn_mask, padding_mask, hierarchy_levels)
            out_feat = self.out_norm(out[..., :-1])
            out = torch.cat([out_feat, out[..., -1:]], dim=-1)
        else:
            out = x
        
        # Remove goal token from output
        if goal_emb is not None:
            out = out[:, prefix_len:, :]  # [B, L, hidden]
        
        return out


class HyperbolicGINEConv(nn.Module):
    """Euclidean message passing with hierarchy-augmented features.
    
    Operates purely in tangent space with explicit hierarchy scalar appended to
    each node embedding. This removes exp/log cycles while preserving access to
    hierarchy information as an input feature.
    """
    def __init__(self, hidden: int, c: float = 1.0, train_eps: bool = True):
        super().__init__()
        self.hidden = hidden
        self.aug_dim = hidden + 1
        self.c = c
        self.train_eps = train_eps
        if train_eps:
            self.eps = nn.Parameter(torch.zeros(1))
        else:
            self.register_buffer("eps", torch.zeros(1))
        
        # Small init std to keep initial tangent updates small
        # For hidden=64, std ≈ 0.00125, so output norm ≈ 0.01 * input_norm
        init_std = 0.01 / (hidden ** 0.5)
        
        # MLP for neighbor aggregation (small init)
        # Note: Removed redundant self.lin + self.bias since neighbor_mlp[0] is also Linear
        # Two consecutive Linear layers without nonlinearity collapse into one
        self.neighbor_mlp = nn.Sequential(
            nn.Linear(self.aug_dim, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
        )
        # Initialize MLP with small weights
        for module in self.neighbor_mlp:
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, std=init_std)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        
        # Learnable scale for Möbius self-update (start at 1.0 = identity-like)
        self.self_weight = nn.Parameter(torch.ones(1))

    def forward(
        self,
        x_src: torch.Tensor,
        x_dst: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor | None = None,
        return_tangent: bool = False,
    ) -> torch.Tensor:
        """Euclidean message passing with hierarchy-augmented features.
        
        Args:
            x_src: [N_src, hidden+1] source node features (tangent + hierarchy)
            x_dst: [N_dst, hidden+1] destination (center) node features
            edge_index: [2, E] edge indices (row=src, col=dst)
            edge_attr: [E, hidden+1] optional semantic edge features
            return_tangent: Ignored; kept for compatibility
        
        Returns:
            Updated destination node features [N_dst, hidden+1]
        """
        if x_src.size(0) == 0 or x_dst.size(0) == 0 or edge_index.numel() == 0:
            return x_dst
        
        row, col = edge_index  # row=src indices, col=dst indices
        N_dst = x_dst.size(0)
        
        msg = x_src[row]
        if edge_attr is not None and edge_attr.numel() > 0:
            if edge_attr.dim() == 1:
                edge_attr = edge_attr.unsqueeze(-1)
            if edge_attr.size(-1) == self.hidden:
                edge_attr = torch.cat(
                    [edge_attr, torch.zeros(edge_attr.size(0), 1, device=edge_attr.device, dtype=edge_attr.dtype)],
                    dim=-1,
                )
            msg = msg + edge_attr
        
        agg = scatter(msg, col, dim=0, dim_size=N_dst, reduce="mean")  # [N_dst, hidden+1]
        combined = self.self_weight * (1.0 + self.eps) * x_dst + agg
        out_feat = self.neighbor_mlp(combined)  # [N_dst, hidden]
        out = torch.cat([out_feat, x_dst[..., -1:]], dim=-1)
        return out


# Alias for backward compatibility
HeteroGINEConv = HyperbolicGINEConv


class HeteroGraphEncoder(nn.Module):
    """Open-vocabulary graph encoder using semantic-routed prototype convolutions.
    
    Architecture:
    1. Text semantic encoding via frozen TextEncoder (BGE-m3)
    2. Per-node-type projection to hidden dimension (dynamic)
    3. SemanticEdgeEncoder for fusing edge text semantics + numeric slots
    4. K shared prototype convolutions with semantic routing (fixed params)
    5. Learned top-k token selection (no schema/type heuristics)
    6. Token Transformer for global context among selected nodes
    
    Key improvement: Uses K_edge prototype convolutions instead of per-edge-type convs.
    This enables fixed parameter count and zero-shot generalization to unseen edge types.
    """
    def __init__(
        self,
        text_encoder: TextEncoder,
        hidden: int = 256,
        layers: int = 2,
        heads: int = 4,
        id_embed_dim: int = 64,
        max_obj_per_type: int = 200,
        max_tokens: int = 64,
        transformer_layers: int = 2,
        num_numeric_slots: int = 3,
        schema_cache_path: str = None,
        num_edge_prototypes: int = 32,
        edge_routing_dim: int = 128,
        hyperbolic_dim: int = 1024,
        project_text_to_tangent: bool = True,
        disable_semantic_routing: bool = False,
        disable_moe: bool = False,
    ):
        super().__init__()
        self.text_encoder = None  # Removed - all encoding done via cache
        self.emb_cache = EmbeddingCache(max_size=10000)
        
        # Load pre-computed schema embeddings (REQUIRED for fast training)
        self.schema_cache = None
        if schema_cache_path and os.path.exists(schema_cache_path):
            self.schema_cache = SchemaEmbeddingCache.load(schema_cache_path)
            print(f"[HeteroGraphEncoder] Loaded schema cache: {len(self.schema_cache)} schemas")
        
        self.in_dim = 1024  # BGE-m3 output dim
        self.hidden = hidden
        self.aug_dim = hidden + 1
        self.layers = layers
        self.heads = heads
        self.id_embed_dim = id_embed_dim
        self.max_obj_per_type = max_obj_per_type
        self.max_tokens = max_tokens
        self.num_numeric_slots = num_numeric_slots
        self.num_edge_prototypes = num_edge_prototypes
        self.edge_routing_dim = edge_routing_dim
        self.hyperbolic_dim = hyperbolic_dim
        self.project_text_to_tangent = project_text_to_tangent
        self.disable_semantic_routing = disable_semantic_routing
        self.disable_moe = disable_moe
        
        self._built = False
        
        # Small init std to keep initial tangent vectors small
        # For hidden=256, std ≈ 0.000625, so output norm ≈ 0.01 * sqrt(in_dim/hidden) * input_norm
        init_std = 0.01 / (hidden ** 0.5)
        
        # Shared input projection (text_dim+hierarchy -> hidden) - small init for stability
        self.lin_in = nn.Linear(self.in_dim + 1, hidden)
        nn.init.normal_(self.lin_in.weight, std=init_std)
        nn.init.zeros_(self.lin_in.bias)
        
        # Shared ID projection (id_embed_dim -> hidden) - small init
        self.id_proj = nn.Linear(id_embed_dim, hidden, bias=False)
        nn.init.normal_(self.id_proj.weight, std=init_std)
        # Learnable ID embeddings based on position (not node type)
        self.id_embedding = nn.Embedding(max_obj_per_type, id_embed_dim)
        nn.init.normal_(self.id_embedding.weight, std=0.01)
        
        # Action conditioning projection (FIXED, not dynamic)
        self.action_cond_proj = nn.Linear(self.aug_dim + 1024, hidden)
        
        # Numeric-only edge projection (FIXED, not dynamic)
        self.num_only_proj = nn.Linear(num_numeric_slots, hidden)
        
        # Semantic edge encoder: fuses text semantics + numeric slots
        self.edge_encoder = SemanticEdgeEncoder(
            text_dim=self.in_dim,
            num_slots=num_numeric_slots,
            hidden=hidden,
            hyperbolic_dim=hyperbolic_dim,
            project_text_to_tangent=project_text_to_tangent,
        )
        
        # DeepSeek-MoE style: Shared + Routed prototype convolutions
        self.num_shared_convs = 1  # Always-activated shared experts
        self.num_routed_convs = 0 if disable_moe else max(num_edge_prototypes - self.num_shared_convs, 0)
        
        # Shared prototype convolutions (always activated) - capture universal graph patterns
        self.shared_convs = nn.ModuleList([
            nn.ModuleList([HeteroGINEConv(hidden) for _ in range(self.num_shared_convs)])
            for _ in range(layers)
        ])
        
        # Routed prototype convolutions (selected via Top-K) - capture specialized patterns
        self.routed_convs = nn.ModuleList([
            nn.ModuleList([HeteroGINEConv(hidden) for _ in range(self.num_routed_convs)])
            for _ in range(layers)
        ])
        
        # Semantic routing for edge types (attention-style)
        self.edge_query_proj = nn.Linear(self.in_dim + 1, edge_routing_dim)
        self.edge_key_proj = nn.Linear(self.in_dim + 1, edge_routing_dim)
        self.edge_routing_scale = edge_routing_dim ** -0.5
        
        # Learnable prototype anchors for routed edge convolutions
        self.edge_prototype_anchors = nn.Parameter(torch.empty(self.num_routed_convs, self.in_dim))
        if self.num_routed_convs > 0:
            nn.init.xavier_uniform_(self.edge_prototype_anchors)
        
        # Load balancing loss tracking
        self.register_buffer('edge_expert_counts', torch.zeros(self.num_routed_convs))
        self.register_buffer('edge_total_tokens', torch.tensor(0.0))
        self._edge_routing_probs_batch = []  # Accumulate within current batch only
        
        # GPU cache for edge type embeddings (LRU to prevent unbounded growth)
        self._edge_type_emb_cache = EmbeddingCache(max_size=2000)
        
        # Learned token selector: completely semantic, no type/schema heuristics
        self.token_scorer = NodeTokenScorer(hidden=self.aug_dim)

        # Latent tokens for global cross-attention (方案1)
        self.token_in_proj = nn.Linear(self.aug_dim, self.hidden)
        self.latent_tokens = nn.Parameter(torch.randn(max_tokens, self.hidden) * 0.02)
        self.latent_cross_attn = nn.MultiheadAttention(
            embed_dim=self.hidden,
            num_heads=self.heads,
            batch_first=False,
        )
        self.node_cross_attn = nn.MultiheadAttention(
            embed_dim=self.hidden,
            num_heads=self.heads,
            batch_first=False,
        )
        
        # Token Transformer for global context among selected nodes
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.hidden,
            nhead=self.heads,
            dim_feedforward=self.hidden * 4,
            batch_first=False,
        )
        self.token_transformer = nn.TransformerEncoder(encoder_layer, num_layers=transformer_layers)
        
        routing_mode = "uniform-routing" if self.disable_semantic_routing else "semantic-routing"
        moe_mode = "shared-only" if self.disable_moe else "shared+routed"
        print(
            f"[HeteroGraphEncoder] Using {num_edge_prototypes} edge prototypes × {layers} layers "
            f"({routing_mode}, {moe_mode})"
        )

    def _build(self, metadata: Tuple[List[str], List[Tuple[str, str, str]]]):
        """Initialize model. All parameters are fixed - no dynamic creation."""
        self._built = True

    def _bump_zero_fallback(self, key: str, n: int = 1) -> None:
        stats = getattr(self, "_zero_fallback_stats", None)
        if stats is not None:
            stats[key] = stats.get(key, 0) + n

    @torch.no_grad()
    def _encode_names(self, names: List[str], device: torch.device, expected_len: int | None = None) -> torch.Tensor:
        """Encode text names using schema cache (fast) or text encoder with runtime cache."""
        # Flatten nested lists
        def _flatten(x, out):
            if isinstance(x, str):
                out.append(x)
            elif isinstance(x, (list, tuple)):
                for y in x:
                    _flatten(y, out)
            else:
                out.append(str(x))
        
        flat_names: List[str] = []
        _flatten(names, flat_names)
        
        if len(flat_names) == 0:
            return torch.zeros((0, self.in_dim), device=device, dtype=torch.float32)
        
        # With schema cache: use cache only, zero vector for misses
        if self.schema_cache is not None:
            embs = []
            for i, name in enumerate(flat_names):
                emb = self.schema_cache.get(name)
                if emb is not None:
                    embs.append(emb.to(device))
                else:
                    # Cache miss: use zero vector and warn (only once per name)
                    if not hasattr(self, '_warned_names'):
                        self._warned_names = set()
                    if name not in self._warned_names:
                        print(f"  [WARN] Schema miss: '{name}' -> zero vector")
                        self._warned_names.add(name)
                    self._bump_zero_fallback("name_schema_miss")
                    embs.append(torch.zeros(self.in_dim, device=device, dtype=torch.float32))
            return torch.stack(embs, dim=0)
        
        # No schema cache: use zero vectors for uncached items
        cached_batch, uncached = self.emb_cache.get_batch(flat_names)
        cached_dict = {t: e for t, e in cached_batch}

        if uncached:
            self._bump_zero_fallback("name_no_schema_cache", len(uncached))
        
        # Cache miss: use zero vectors (all BGE encoding done in preprocessing)
        for name in uncached:
            zero_emb = torch.zeros(self.in_dim, dtype=torch.float32)
            self.emb_cache.put(name, zero_emb)
            cached_dict[name] = zero_emb
        
        return torch.stack([cached_dict[n].to(device) for n in flat_names], dim=0)


    @torch.no_grad()
    def _get_edge_type_embedding(self, et: Tuple[str, str, str], device: torch.device) -> torch.Tensor:
        """Get semantic embedding for an edge type."""
        cache_key = f"{et[0]}__{et[1]}__{et[2]}_{device}"
        
        cached = self._edge_type_emb_cache.get(cache_key)
        if cached is not None:
            return cached
        
        rel_name = et[1]
        emb = None
        
        # Try schema cache first
        if self.schema_cache is not None:
            emb = self.schema_cache.get(rel_name)
            if emb is None:
                # Cache miss with schema cache: use zero vector
                if not hasattr(self, '_warned_edge_types'):
                    self._warned_edge_types = set()
                if rel_name not in self._warned_edge_types:
                    print(f"  [WARN] Edge type miss: '{rel_name}' -> zero vector")
                    self._warned_edge_types.add(rel_name)
                self._bump_zero_fallback("edge_type_schema_miss")
                emb = torch.zeros(self.in_dim, dtype=torch.float32)
        else:
            # No schema cache: use zero vector (all BGE encoding done in preprocessing)
            self._bump_zero_fallback("edge_type_no_schema_cache")
            emb = torch.zeros(self.in_dim, dtype=torch.float32)
        
        emb_gpu = emb.to(device)
        self._edge_type_emb_cache.put(cache_key, emb_gpu)
        return emb_gpu
    
    def _get_edge_routing_weights(self, edge_type_emb: torch.Tensor, keys: torch.Tensor) -> torch.Tensor:
        """Compute routing weights for an edge type embedding using hyperbolic distance (方案1).
        
        Uses Poincaré distance instead of dot-product attention for hierarchy-aware routing.
        
        Args:
            edge_type_emb: [1024] or [1, 1024] edge type semantic embedding
            keys: [K, routing_dim] precomputed prototype keys (unused in hyperbolic mode)
        
        Returns:
            routing_weights: [K] softmax weights over prototype convolutions
        """
        if self.num_routed_convs == 0:
            return torch.zeros(0, device=edge_type_emb.device, dtype=edge_type_emb.dtype)

        # Ensure 2D: [1024] -> [1, 1024]
        if edge_type_emb.dim() == 1:
            edge_type_emb = edge_type_emb.unsqueeze(0)
        
        # Tangent-space similarity routing with explicit hierarchy augmentation
        R = 1.0
        edge_type_aug, _ = tangent_with_hierarchy(
            edge_type_emb,
            self.hyperbolic_dim,
            R=R,
            project_to_tangent=self.project_text_to_tangent,
        )
        if keys is None:
            proto_aug, _ = tangent_with_hierarchy(
                self.edge_prototype_anchors,
                self.hyperbolic_dim,
                R=R,
                project_to_tangent=self.project_text_to_tangent,
            )
            keys = self.edge_key_proj(proto_aug)  # [K, routing_dim]
        query = self.edge_query_proj(edge_type_aug)  # [1, routing_dim]
        attn_scores = torch.mm(query, keys.t()) * self.edge_routing_scale  # [1, K]
        routing_weights = F.softmax(attn_scores.squeeze(0), dim=0)  # [K]
        if self.disable_semantic_routing:
            routing_weights = torch.full_like(routing_weights, 1.0 / max(1, routing_weights.numel()))
        
        return routing_weights

    def _run_layer(
        self,
        li: int,
        x_dict: Dict[str, torch.Tensor],
        edge_attr_dict: Dict[Tuple[str, str, str], torch.Tensor],
        edge_routing_weights_dict: Dict[Tuple[str, str, str], torch.Tensor],
        data: HeteroData,
        dev: torch.device,
    ) -> Dict[str, torch.Tensor]:
        """Run a single layer of message passing and token transformer."""
        out_acc: Dict[str, torch.Tensor] = {}
        
        for et in data.edge_types:
            if et not in edge_routing_weights_dict:
                continue
                
            src, _, dst = et
            x_src = x_dict.get(src, torch.zeros((0, self.aug_dim), device=dev, dtype=torch.float32))
            x_dst = x_dict.get(dst, torch.zeros((0, self.aug_dim), device=dev, dtype=torch.float32))
            edge_index = data[et].edge_index.to(dev)
            if edge_index.numel() == 0 or x_src.size(0) == 0 or x_dst.size(0) == 0:
                continue
            
            edge_attr = edge_attr_dict.get(et, None)
            
            # Step 1: Shared convolutions (always activated)
            y_tangent_combined = torch.zeros((x_dst.size(0), self.hidden), device=dev, dtype=x_dst.dtype)
            for shared_conv in self.shared_convs[li]:
                y_shared = shared_conv(x_src, x_dst, edge_index, edge_attr=edge_attr, return_tangent=True)
                y_tangent_combined = y_tangent_combined + y_shared[..., :-1]
            
            # Step 2: Routed convolutions (Top-K selected)
            if self.num_routed_convs > 0:
                routing_weights = edge_routing_weights_dict[et]
                topk = min(2, self.num_routed_convs)
                if self.disable_semantic_routing:
                    topk_indices = torch.arange(topk, device=dev, dtype=torch.long)
                    topk_weights = torch.full((topk,), 1.0 / max(1, topk), device=dev, dtype=x_dst.dtype)
                else:
                    topk_weights, topk_indices = torch.topk(routing_weights, topk)
                    topk_weights = topk_weights / (topk_weights.sum() + 1e-8)
                
                # Update expert counts for monitoring
                with torch.no_grad():
                    for idx in topk_indices:
                        self.edge_expert_counts[idx] += 1
                    self.edge_total_tokens += 1
                
                for i in range(topk):
                    k_idx = topk_indices[i].item()
                    routed_conv = self.routed_convs[li][k_idx]
                    y_k = routed_conv(x_src, x_dst, edge_index, edge_attr=edge_attr, return_tangent=True)
                    y_tangent_combined = y_tangent_combined + topk_weights[i] * y_k[..., :-1]
            
            if dst in out_acc:
                out_acc[dst] = out_acc[dst] + y_tangent_combined
            else:
                out_acc[dst] = y_tangent_combined
        
        # Update x_dict with new states
        new_x_dict = x_dict.copy()
        for k, v in out_acc.items():
            # out_acc is already in tangent space; keep hierarchy from previous state
            feat = F.gelu(v)
            new_x_dict[k] = torch.cat([feat, x_dict[k][..., -1:]], dim=-1)

        # Apply Token Transformer
        new_x_dict = self._apply_token_transformer(new_x_dict, data, dev)
        
        return new_x_dict

    def forward(self, data: HeteroData, return_masked_info: bool = False, action_emb: torch.Tensor | None = None) -> Dict[str, torch.Tensor]:
        if not self._built:
            self._build(data.metadata())
        dev = next(self.parameters()).device
        
        # NO dynamic parameter creation - all projections are shared
        
        x_dict: Dict[str, torch.Tensor] = {}
        masked_info = {}  # Store original embeddings for reconstruction
        
        # encode node names on-the-fly for ALL node types in current batch
        for ntype in data.node_types:
            if 'name' in data[ntype]:
                names = data[ntype].name
                n_expected = data[ntype].x.size(0) if 'x' in data[ntype] else None
                xin = self._encode_names(names, dev, expected_len=n_expected)  # (N, 1024) text semantic
                
                # Apply masking for Task A on relation nodes ending with _s
                if ntype.endswith('_s') and 'y_mask' in data[ntype]:
                    mask = data[ntype]['y_mask'].to(dev)
                    # Save original embeddings before masking
                    masked_info[ntype] = {
                        'original_emb': xin[mask].clone(),
                        'mask': mask
                    }
                    # Replace masked embeddings with zeros
                    xin = xin.clone()
                    xin[mask] = 0.0
            elif 'x' in data[ntype]:
                xin = data[ntype].x.to(dev)
            else:
                # Node type exists in metadata but has no instances in this batch
                xin = torch.zeros((0, self.in_dim), device=dev, dtype=torch.float32)
            
            # Project text semantic to hidden dimension with hierarchy augmentation
            xin_aug, xin_hierarchy = tangent_with_hierarchy(
                xin,
                self.hyperbolic_dim,
                R=1.0,
                project_to_tangent=self.project_text_to_tangent,
            )
            x_hidden = self.lin_in(xin_aug)  # (N, hidden) in tangent space
            x_dict[ntype] = torch.cat([x_hidden, xin_hierarchy.unsqueeze(-1)], dim=-1)
            
            # For object nodes: add learnable ID embedding (SHARED embedding + projection)
            # Only for non-relation nodes that have id_idx
            if not ntype.startswith('rel_') and ntype not in ['global', 'goal'] and hasattr(data[ntype], 'id_idx'):
                id_idx_raw = data[ntype].id_idx
                if isinstance(id_idx_raw, list) and len(id_idx_raw) > 0 and isinstance(id_idx_raw[0], list):
                    id_idx_flat = [idx for sublist in id_idx_raw for idx in sublist]
                else:
                    id_idx_flat = id_idx_raw
                
                id_indices = torch.tensor(id_idx_flat, dtype=torch.long, device=dev)
                id_indices = torch.clamp(id_indices, 0, self.max_obj_per_type - 1)
                id_emb = self.id_embedding(id_indices)  # (N, id_embed_dim) - SHARED
                id_proj = self.id_proj(id_emb)  # (N, hidden) in tangent space
                # Add in tangent space while preserving hierarchy
                x_feat = x_dict[ntype][..., :-1] + id_proj
                x_dict[ntype] = torch.cat([x_feat, x_dict[ntype][..., -1:]], dim=-1)
            
            # Action conditioning: inject action embedding into relation nodes
            if action_emb is not None and ntype.startswith('rel_') and not ntype.endswith('_s'):
                n_nodes = x_dict[ntype].size(0)
                if n_nodes > 0:
                    if hasattr(data[ntype], 'batch'):
                        node_batch = data[ntype].batch
                        action_broadcast = action_emb[node_batch]  # (N, 1024)
                    else:
                        action_broadcast = action_emb[0:1].expand(n_nodes, -1)
                    
                    # Work in tangent space for action conditioning
                    combined = torch.cat([x_dict[ntype], action_broadcast], dim=-1)
                    x_cond = self.action_cond_proj(combined)
                    x_dict[ntype] = torch.cat([x_cond, x_dict[ntype][..., -1:]], dim=-1)
        
        # Encode semantic edge features (once, shared across layers)
        edge_attr_dict: Dict[Tuple[str, str, str], torch.Tensor] = {}
        edge_routing_weights_dict: Dict[Tuple[str, str, str], torch.Tensor] = {}
        
        # Routing keys computed per edge type in tangent space
        routing_keys = None
        
        for et in data.edge_types:
            if data[et].edge_index.numel() == 0:
                continue
            
            # 1. Precompute semantic routing weights
            edge_type_emb = self._get_edge_type_embedding(et, dev)
            routing_weights = self._get_edge_routing_weights(edge_type_emb, routing_keys)
            edge_routing_weights_dict[et] = routing_weights
            
            # Collect routing weights for load balancing
            if self.num_routed_convs > 0:
                self._edge_routing_probs_batch.append(routing_weights)
            
            # 2. Get edge features
            edge_text_list = getattr(data[et], "edge_text", None)
            edge_numerics = getattr(data[et], "edge_attr", None)
            
            if edge_text_list is not None and edge_numerics is not None:
                edge_text_emb = self._encode_names(edge_text_list, dev)
                edge_numerics = edge_numerics.to(dev)
                edge_attr_hidden = self.edge_encoder(edge_text_emb, edge_numerics)
                edge_attr_dict[et] = edge_attr_hidden
            elif edge_numerics is not None:
                edge_numerics = edge_numerics.to(dev)
                edge_attr_hidden = self.num_only_proj(edge_numerics)
                edge_attr_dict[et] = torch.cat(
                    [edge_attr_hidden, torch.zeros(edge_attr_hidden.size(0), 1, device=dev)],
                    dim=-1,
                )
        
        # Message passing loop
        for et in edge_routing_weights_dict.keys():
            if et not in edge_attr_dict:
                n_edges = data[et].edge_index.size(1) if data[et].edge_index.numel() > 0 else 0
                edge_attr_dict[et] = torch.zeros((n_edges, self.aug_dim), device=dev, dtype=torch.float32)

        for li in range(self.layers):
            x_dict = self._run_layer(
                li=li,
                x_dict=x_dict,
                edge_attr_dict=edge_attr_dict,
                edge_routing_weights_dict=edge_routing_weights_dict,
                data=data,
                dev=dev
            )
        
        # Output is already in tangent space with hierarchy augmentation
        # No additional projection needed

        if return_masked_info:
            return x_dict, masked_info
        return x_dict
    
    def get_load_balancing_loss(self) -> torch.Tensor:
        """Compute load balancing auxiliary loss (DeepSeek-MoE / Switch Transformer style).
        
        Computes loss immediately for current batch to avoid stale computation graph.
        Must be called BEFORE optimizer.step() to maintain valid gradients.
        
        Returns:
            Load balancing loss for current batch
        """
        if len(self._edge_routing_probs_batch) == 0 or self.num_routed_convs == 0:
            return torch.tensor(0.0, device=self.edge_prototype_anchors.device)
        
        # Stack all routing probs from current batch: [num_calls, K_routed]
        routing_probs = torch.stack(self._edge_routing_probs_batch, dim=0)
        
        # Mean routing probability per expert: [K_routed]
        mean_prob = routing_probs.mean(dim=0)
        
        # Switch Transformer style: sum(P_i^2) * K, minimized when uniform
        load_balance_loss = (mean_prob ** 2).sum() * self.num_routed_convs
        
        # Add coefficient of variation (CV) penalty to strengthen load balancing
        mean_val = mean_prob.mean()
        std_val = mean_prob.std()
        cv = std_val / (mean_val + 1e-8)
        load_balance_loss = load_balance_loss + cv
        
        # Clear batch accumulator
        self._edge_routing_probs_batch = []
        
        return load_balance_loss
    
    def reset_routing_stats(self):
        """Reset routing statistics for a new epoch."""
        if self.edge_expert_counts.numel() > 0:
            self.edge_expert_counts.zero_()
        self.edge_total_tokens.fill_(0.0)
        self._edge_routing_probs_batch = []
    
    def get_expert_diversity_metrics(self) -> Dict[str, float]:
        """Get expert usage diversity metrics for monitoring.
        
        Uses normalized frequencies (0-1) instead of raw counts for stable metrics.
        
        Returns:
            Dictionary with std, cv (coefficient of variation), and max/min ratios
        """
        total = self.edge_total_tokens.item()
        if total == 0:
            return {'std': 0.0, 'cv': 0.0, 'max_min_ratio': 1.0}
        if self.edge_expert_counts.numel() == 0:
            return {'std': 0.0, 'cv': 0.0, 'max_min_ratio': 1.0}
        
        # Normalize counts to frequencies (0-1 range)
        freq = self.edge_expert_counts.float() / total
        mean_freq = freq.mean().item()
        std_freq = freq.std().item()
        
        # Coefficient of Variation (normalized std)
        cv = std_freq / (mean_freq + 1e-8)
        
        # Max/min ratio (use frequencies, add small epsilon to avoid div by zero)
        max_freq = freq.max().item()
        min_freq = freq.min().item()
        max_min_ratio = (max_freq + 1e-8) / (min_freq + 1e-8)
        
        return {
            'std': std_freq,
            'cv': cv,
            'max_min_ratio': max_min_ratio,
        }

    def _apply_token_transformer(
        self,
        x_dict: Dict[str, torch.Tensor],
        data: HeteroData,
        device: torch.device,
    ) -> Dict[str, torch.Tensor]:
        """Apply Transformer using latent tokens with cross-attention.
        
        Latent tokens attend to all nodes (per-graph) to capture global context
        without increasing token count. Updated latent context is then broadcast
        back to nodes via a second cross-attention.
        """
        # Collect all nodes (except special types that shouldn't be tokens)
        # We exclude 'global' and 'goal' as they serve specific pooling/conditioning roles
        exclude_ntypes = {'global', 'goal'}
        
        # Gather all candidate nodes
        x_all_list: List[torch.Tensor] = []
        batch_all_list: List[torch.Tensor] = []
        slice_meta: List[Tuple[str, int, int]] = []  # (ntype, start, end)
        offset = 0
        
        for ntype, x in x_dict.items():
            if ntype in exclude_ntypes:
                continue
            if x.numel() == 0:
                continue
            if not hasattr(data[ntype], 'batch'):
                continue
            
            node_batch = data[ntype].batch.to(device)
            x_all_list.append(x)
            batch_all_list.append(node_batch)
            slice_meta.append((ntype, offset, offset + x.size(0)))
            offset += x.size(0)
        
        if not x_all_list:
            return x_dict
        
        x_all = torch.cat(x_all_list, dim=0)  # [N_total, hidden]
        batch_all = torch.cat(batch_all_list, dim=0)  # [N_total]
        
        batch_size = int(batch_all.max().item()) + 1
        x_all_new = x_all.clone()
        latent_tokens = self.latent_tokens.to(device)  # [K, hidden]

        for b in range(batch_size):
            idx_b = (batch_all == b).nonzero(as_tuple=False).view(-1)
            if idx_b.numel() == 0:
                continue
            x_b = x_all[idx_b]  # [N_b, hidden+1]
            x_b_proj = self.token_in_proj(x_b)
            # Latent queries attend to all nodes
            q_latent = latent_tokens.unsqueeze(1)  # [K, 1, hidden]
            k_nodes = x_b_proj.unsqueeze(1)  # [N_b, 1, hidden]
            latent_ctx, _ = self.latent_cross_attn(q_latent, k_nodes, k_nodes, need_weights=False)
            latent_ctx = self.token_transformer(latent_ctx)  # [K, 1, hidden]

            # Broadcast global context back to nodes
            node_q = x_b_proj.unsqueeze(1)  # [N_b, 1, hidden]
            node_ctx, _ = self.node_cross_attn(node_q, latent_ctx, latent_ctx, need_weights=False)
            x_b_new = x_b[..., :-1] + node_ctx.squeeze(1)
            x_all_new[idx_b] = torch.cat([x_b_new, x_b[..., -1:]], dim=-1)

        for ntype, start, end in slice_meta:
            x_dict[ntype] = x_all_new[start:end]
        
        return x_dict


class SemanticRoutedNSPHead(nn.Module):
    """Fixed-size NSP Head with semantic routing for zero-shot generalization.
    
    Instead of creating a separate head for each relation type, we use K prototype
    heads and route predictions based on semantic similarity between the relation
    type embedding and learned prototype anchors.
    
    This enables:
    1. Fixed parameter count regardless of vocabulary size
    2. Zero-shot generalization to unseen relation types
    3. Knowledge transfer between semantically similar relations
    """
    
    def __init__(
        self, 
        hidden: int, 
        num_prototypes: int = 32, 
        text_dim: int = 1024,
        routing_dim: int = 128,
        num_shared: int = 1,  # DeepSeek-MoE style: always-activated shared experts
        hyperbolic_dim: int = 1024,  # Dimension of hyperbolic subspace for routing
        project_text_to_tangent: bool = True,
        disable_semantic_routing: bool = False,
        disable_moe: bool = False,
    ):
        super().__init__()
        self.num_prototypes = num_prototypes
        self.num_shared = num_shared
        self.num_routed = 0 if disable_moe else max(num_prototypes - num_shared, 0)
        self.hidden = hidden
        self.text_dim = text_dim
        self.routing_dim = routing_dim
        self.hyperbolic_dim = hyperbolic_dim
        self.project_text_to_tangent = project_text_to_tangent
        self.text_in_dim = text_dim + 1
        self.disable_semantic_routing = disable_semantic_routing
        self.disable_moe = disable_moe
        
        # Shared expert heads (always activated) - DeepSeek-MoE style
        self.shared_heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden * 2, hidden),
                nn.ReLU(),
                nn.Linear(hidden, 1),
            ) for _ in range(num_shared)
        ])
        
        # Routed expert heads (selected via Top-K routing)
        self.routed_heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden * 2, hidden),
                nn.ReLU(),
                nn.Linear(hidden, 1),
            ) for _ in range(self.num_routed)
        ])
        
        # Attention-style routing: project to lower dim, use scaled dot-product
        self.query_proj = nn.Linear(self.text_in_dim, routing_dim)  # For schema embedding
        self.key_proj = nn.Linear(self.text_in_dim, routing_dim)    # For prototype anchors
        self.scale = routing_dim ** -0.5  # Attention scaling factor
        
        # Prototype semantic anchors for routed experts (learnable)
        self.prototype_anchors = nn.Parameter(torch.empty(self.num_routed, text_dim))
        if self.num_routed > 0:
            nn.init.xavier_uniform_(self.prototype_anchors)
        
        # Load balancing loss tracking (for auxiliary loss)
        self.register_buffer('expert_counts', torch.zeros(self.num_routed))
        self.register_buffer('total_tokens', torch.tensor(0.0))
        self._routing_probs_batch = []  # Accumulate within current batch only
    
    def forward(
        self, 
        x: torch.Tensor, 
        context: torch.Tensor, 
        schema_emb: torch.Tensor,
        keys: torch.Tensor = None,
    ) -> torch.Tensor:
        """Predict relation existence using semantic-routed prototype heads.
        
        DeepSeek-MoE style: Shared experts (always activated) + Routed experts (Top-K).
        
        Args:
            x: [N, hidden] candidate node embeddings (tangent space)
            context: [N, hidden] temporal context (tangent space)
            schema_emb: [1, text_dim] or [N, text_dim] relation type semantic embedding
            keys: [K, routing_dim] precomputed prototype keys (optional)
        Returns:
            logits: [N] existence prediction logits
        """
        combined = torch.cat([x, context], dim=-1)  # [N, hidden*2]
        
        # Step 1: Shared experts (always activated) - DeepSeek-MoE style: weight=1, additive
        logits = torch.zeros(combined.size(0), device=combined.device)
        for shared_head in self.shared_heads:
            logits = logits + shared_head(combined).squeeze(-1)
        
        # Step 2: Routed experts (Top-K selected) - additive, not competing with shared
        if self.num_routed > 0:
            # Ensure schema_emb is [1, text_dim] for routing
            if schema_emb.dim() == 1:
                schema_emb = schema_emb.unsqueeze(0)
            if schema_emb.size(0) > 1:
                schema_emb = schema_emb[:1]  # Use first for routing
            
            # Tangent-space similarity routing (consistent for all embeddings)
            R = 1.0
            schema_aug, _ = tangent_with_hierarchy(
                schema_emb,
                self.hyperbolic_dim,
                R=R,
                project_to_tangent=self.project_text_to_tangent,
            )
            query = self.query_proj(schema_aug)  # [1, routing_dim]
            if keys is None:
                proto_aug, _ = tangent_with_hierarchy(
                    self.prototype_anchors,
                    self.hyperbolic_dim,
                    R=R,
                    project_to_tangent=self.project_text_to_tangent,
                )
                keys = self.key_proj(proto_aug)  # [K_routed, routing_dim]
            attn_scores = torch.mm(query, keys.t()) * self.scale  # [1, K_routed]
            routing_weights = F.softmax(attn_scores.squeeze(0), dim=0)  # [K_routed]
            if self.disable_semantic_routing:
                routing_weights = torch.full_like(routing_weights, 1.0 / max(1, routing_weights.numel()))
            
            # Track routing probs for load balancing loss (NO detach - need gradients!)
            self._routing_probs_batch.append(routing_weights)
            
            # Top-K sparse routing
            topk = min(2, self.num_routed)  # Use 2 routed experts
            if self.disable_semantic_routing:
                topk_indices = torch.arange(topk, device=combined.device, dtype=torch.long)
                topk_weights = torch.full((topk,), 1.0 / max(1, topk), device=combined.device, dtype=combined.dtype)
            else:
                topk_weights, topk_indices = torch.topk(routing_weights, topk)
                topk_weights = topk_weights / (topk_weights.sum() + 1e-8)
            
            # Update expert counts for monitoring (detach here is fine - just stats)
            with torch.no_grad():
                for idx in topk_indices:
                    self.expert_counts[idx] += 1
                self.total_tokens += 1
            
            # Routed contribution: additive with normalized weights (DeepSeek-MoE style)
            for i in range(topk):
                k_idx = topk_indices[i].item()
                head_out = self.routed_heads[k_idx](combined).squeeze(-1)  # [N]
                logits = logits + topk_weights[i] * head_out
        
        return logits
    
    def get_load_balancing_loss(self) -> torch.Tensor:
        """Compute load balancing auxiliary loss (DeepSeek-MoE / Switch Transformer style).
        
        Computes loss immediately for current batch to avoid stale computation graph.
        Must be called BEFORE optimizer.step() to maintain valid gradients.
        
        Returns:
            Load balancing loss for current batch
        """
        if len(self._routing_probs_batch) == 0:
            return torch.tensor(0.0, device=self.prototype_anchors.device)
        
        # Stack all routing probs from current batch: [num_calls, K_routed]
        routing_probs = torch.stack(self._routing_probs_batch, dim=0)
        
        # Mean routing probability per expert: [K_routed]
        mean_prob = routing_probs.mean(dim=0)
        
        # Switch Transformer style: sum(P_i^2) * K, minimized when uniform
        load_balance_loss = (mean_prob ** 2).sum() * self.num_routed
        
        # Add coefficient of variation (CV) penalty to strengthen load balancing
        mean_val = mean_prob.mean()
        std_val = mean_prob.std()
        cv = std_val / (mean_val + 1e-8)
        load_balance_loss = load_balance_loss + cv
        
        # Clear batch accumulator
        self._routing_probs_batch = []
        
        return load_balance_loss
    
    def reset_routing_stats(self):
        """Reset routing statistics for a new epoch."""
        if self.expert_counts.numel() > 0:
            self.expert_counts.zero_()
        self.total_tokens.fill_(0.0)
        self._routing_probs_batch = []
    
    def get_expert_diversity_metrics(self) -> Dict[str, float]:
        """Get expert usage diversity metrics for monitoring.
        
        Uses normalized frequencies (0-1) instead of raw counts for stable metrics.
        
        Returns:
            Dictionary with std, cv (coefficient of variation), and max/min ratios
        """
        total = self.total_tokens.item()
        if total == 0:
            return {'std': 0.0, 'cv': 0.0, 'max_min_ratio': 1.0}
        if self.expert_counts.numel() == 0:
            return {'std': 0.0, 'cv': 0.0, 'max_min_ratio': 1.0}
        
        # Normalize counts to frequencies (0-1 range)
        freq = self.expert_counts.float() / total
        mean_freq = freq.mean().item()
        std_freq = freq.std().item()
        
        # Coefficient of Variation (normalized std)
        cv = std_freq / (mean_freq + 1e-8)
        
        # Max/min ratio (use frequencies, add small epsilon to avoid div by zero)
        max_freq = freq.max().item()
        min_freq = freq.min().item()
        max_min_ratio = (max_freq + 1e-8) / (min_freq + 1e-8)
        
        return {
            'std': std_freq,
            'cv': cv,
            'max_min_ratio': max_min_ratio,
        }
    
    def get_routing_stats(self, schema_emb: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Get routing statistics for analysis."""
        if self.num_routed == 0:
            return {
                'attn_scores': torch.zeros(0, device=schema_emb.device),
                'routing_weights': torch.zeros(0, device=schema_emb.device),
                'top_prototype': -1,
                'entropy': 0.0,
            }
        if schema_emb.dim() == 1:
            schema_emb = schema_emb.unsqueeze(0)
        
        schema_aug, _ = tangent_with_hierarchy(
            schema_emb,
            self.hyperbolic_dim,
            R=1.0,
            project_to_tangent=self.project_text_to_tangent,
        )
        proto_aug, _ = tangent_with_hierarchy(
            self.prototype_anchors,
            self.hyperbolic_dim,
            R=1.0,
            project_to_tangent=self.project_text_to_tangent,
        )
        query = self.query_proj(schema_aug)
        keys = self.key_proj(proto_aug)
        attn_scores = torch.mm(query, keys.t()) * self.scale
        routing_weights = F.softmax(attn_scores.squeeze(0), dim=0)
        if self.disable_semantic_routing:
            routing_weights = torch.full_like(routing_weights, 1.0 / max(1, routing_weights.numel()))
        
        return {
            'attn_scores': attn_scores.squeeze(0),
            'routing_weights': routing_weights,
            'top_prototype': routing_weights.argmax().item(),
            'entropy': -(routing_weights * (routing_weights + 1e-8).log()).sum().item(),
        }


def prototype_diversity_loss(anchors: torch.Tensor) -> torch.Tensor:
    """Encourage prototype anchors to be diverse (spread apart).
    
    Args:
        anchors: [K, text_dim] prototype anchor embeddings
    
    Returns:
        loss: scalar, mean pairwise cosine similarity (to minimize)
    """
    # No routed prototypes (or only one) means there is no pairwise diversity
    # term to optimize. Returning zero keeps ablations like --disable-moe
    # numerically stable without affecting the default routed setting.
    if anchors.size(0) < 2:
        return anchors.new_tensor(0.0)

    anchors_norm = F.normalize(anchors, dim=-1)
    sim_matrix = torch.mm(anchors_norm, anchors_norm.t())  # [K, K]
    
    # Exclude diagonal (self-similarity)
    K = anchors.size(0)
    mask = ~torch.eye(K, dtype=torch.bool, device=anchors.device)
    
    return sim_matrix[mask].mean()


class GraphPretrainer(nn.Module):
    """
    Goal-Conditioned Autoregressive Planner (Planning Foundation Model).
    
    Unified pretraining with Prefix-Causal Attention:
    - All data is treated as trajectories (transitions are L=2 trajectories)
    - Goal is always visible (prefix), states use causal attention
    - Single loss: Next State Prediction (autoregressive)
    
    This enables:
    1. GNN learns local physics (node/edge dynamics)
    2. Temporal Transformer learns global planning (goal-directed sequences)
    """
    def __init__(
        self,
        text_encoder: TextEncoder,
        hidden: int = 256,
        layers: int = 2,
        heads: int = 4,
        task_weights: dict = None,
        max_tokens: int = 64,
        transformer_layers: int = 2,
        num_numeric_slots: int = 3,
        schema_cache_path: str = None,
        # Temporal Transformer parameters
        temporal_layers: int = 6,
        temporal_heads: int = 8,
        max_seq_len: int = 64,
        # Semantic-routed NSP head parameters
        use_semantic_nsp: bool = False,
        num_nsp_prototypes: int = 32,
        diversity_loss_weight: float = 0.01,
        # Semantic-routed edge conv parameters
        num_edge_prototypes: int = 32,
        hyperbolic_dim: int = 1024,
        project_text_to_tangent: bool = True,
        disable_semantic_routing: bool = False,
        disable_moe: bool = False,
    ):
        super().__init__()
        self.hidden = hidden
        self.aug_dim = hidden + 1
        self.use_semantic_nsp = use_semantic_nsp
        self.num_nsp_prototypes = num_nsp_prototypes
        self.diversity_loss_weight = diversity_loss_weight
        self.disable_semantic_routing = disable_semantic_routing
        self.disable_moe = disable_moe
        
        self.encoder = HeteroGraphEncoder(
            text_encoder=text_encoder,
            hidden=hidden,
            layers=layers,
            heads=heads,
            max_tokens=max_tokens,
            transformer_layers=transformer_layers,
            num_numeric_slots=num_numeric_slots,
            schema_cache_path=schema_cache_path,
            num_edge_prototypes=num_edge_prototypes,
            hyperbolic_dim=hyperbolic_dim,
            project_text_to_tangent=project_text_to_tangent,
            disable_semantic_routing=disable_semantic_routing,
            disable_moe=disable_moe,
        )
        # Task weight for Next State Prediction
        self.task_weights = task_weights or {'NSP': 1.0}
        
        # Set2Set readout for graph tokens with early fusion (features + hierarchy)
        self.graph_readout = Set2Set(in_channels=self.aug_dim, processing_steps=3, num_layers=1)
        self.graph_readout_proj = nn.Linear(2 * self.aug_dim, self.aug_dim)

        # Temporal Transformer with Prefix-Causal Attention
        self.temporal_transformer = TemporalTransformer(
            hidden=hidden,
            num_layers=temporal_layers,
            num_heads=temporal_heads,
            max_seq_len=max_seq_len,
            hyperbolic_dim=hyperbolic_dim,
            project_text_to_tangent=project_text_to_tangent,
        )
        
        # Next State Prediction head: two modes
        if use_semantic_nsp:
            # Mode 1: Fixed K prototypes with semantic routing (zero-shot capable)
            self.semantic_nsp_head = SemanticRoutedNSPHead(
                hidden=self.aug_dim,
                num_prototypes=num_nsp_prototypes,
                text_dim=1024,  # BGE-m3 dim
                routing_dim=128,  # Attention-style routing dimension
                hyperbolic_dim=hyperbolic_dim,  # For hyperbolic distance routing
                project_text_to_tangent=project_text_to_tangent,
                disable_semantic_routing=disable_semantic_routing,
                disable_moe=disable_moe,
            )
            self.nsp_head = None  # Not used in this mode
            print(f"[GraphPretrainer] Using SemanticRoutedNSPHead with K={num_nsp_prototypes} prototypes")
        else:
            # Mode 2: Per-relation-type heads (original, dynamic vocabulary)
            self.semantic_nsp_head = None
            self.nsp_head = nn.ModuleDict()
        
        # Cache for schema embeddings (used in semantic routing mode)
        self._schema_emb_cache = EmbeddingCache(max_size=2000)

    def _bump_zero_fallback(self, key: str, n: int = 1) -> None:
        stats = getattr(self, "_zero_fallback_stats", None)
        if stats is not None:
            stats[key] = stats.get(key, 0) + n

    def _pool_graph(self, x_dict: Dict[str, torch.Tensor], data: HeteroData) -> torch.Tensor:
        """
        Pool graph representations with batch awareness.
        Returns: (B, hidden+1) where B is batch size
        
        Strategy: Single Set2Set readout over all nodes (early fusion).
        """
        # Get batch size from global node (must exist)
        assert 'global' in data.node_types, "global node type missing"
        assert hasattr(data['global'], 'batch'), "global node missing batch attribute"
        
        batch_size = int(data['global'].batch.max().item()) + 1
        device = next(self.parameters()).device
        x_all_list: List[torch.Tensor] = []
        batch_all_list: List[torch.Tensor] = []
        
        # Pool each node type using batch info - aggregate in TANGENT SPACE (T_0)
        for ntype, x in x_dict.items():
            if x.numel() == 0:
                continue
            
            # Get batch assignment (must exist for all node types)
            assert hasattr(data[ntype], 'batch'), f"Node type {ntype} missing batch attribute"
            batch = data[ntype].batch.to(x.device)
            
            x_all_list.append(x)
            batch_all_list.append(batch)
        
        if not x_all_list:
            return torch.zeros((batch_size, self.aug_dim), device=device)

        x_all = torch.cat(x_all_list, dim=0)
        batch_all = torch.cat(batch_all_list, dim=0)
        pooled = self.graph_readout(x_all, batch_all)
        if pooled.size(0) < batch_size:
            pad = torch.zeros(
                batch_size - pooled.size(0),
                pooled.size(1),
                device=pooled.device,
                dtype=pooled.dtype,
            )
            pooled = torch.cat([pooled, pad], dim=0)
        return self.graph_readout_proj(pooled)

    def _encode_goal(self, goal_texts, device: torch.device) -> torch.Tensor:
        """
        Encode goal text using frozen text encoder.
        NO FALLBACK - will fail if goal_texts is empty or malformed
        """
        # Flatten batched text (may be nested list after PyG batching)
        if isinstance(goal_texts, list):
            flat_texts = []
            for item in goal_texts:
                if isinstance(item, list):
                    flat_texts.extend(item)
                else:
                    flat_texts.append(item)
            goal_texts = flat_texts
        
        raise RuntimeError("_encode_goal_text should not be called - use goal_cache instead")
    
    @torch.no_grad()
    def _get_schema_embedding(self, ntype: str, device: torch.device) -> torch.Tensor:
        """Get semantic embedding for a relation type schema.
        
        Uses GPU-cached embeddings to avoid repeated CPU->GPU transfers.
        Converts ntype to rich text for better semantic representation.
        """
        # Check GPU cache first (fast path)
        cache_key = f"{ntype}_{device}"
        cached = self._schema_emb_cache.get(cache_key)
        if cached is not None:
            return cached
        
        # Check if we have CPU version (using ntype as key)
        cached_cpu = self._schema_emb_cache.get(ntype)
        if cached_cpu is not None:
            emb = cached_cpu.to(device)
            self._schema_emb_cache.put(cache_key, emb)  # Cache on GPU
            return emb
        
        # Compute embedding (only happens once per ntype)
        # e.g., "rel_at_s_cand" -> predicate "at"
        base_name = ntype.replace('rel_', '').replace('_cand', '').replace('_s', '')
        schema_cache = getattr(self.encoder, "schema_cache", None)
        if schema_cache is not None:
            emb = schema_cache.get(base_name)
            if emb is None:
                # Match schema entries like "at(person,city)" by predicate name
                matches = [i for i, s in enumerate(schema_cache.schemas) if s.startswith(f"{base_name}(")]
                if matches:
                    emb = schema_cache.embeddings[matches].mean(dim=0)
            if emb is not None:
                if emb.dim() == 1:
                    emb = emb.unsqueeze(0)
                self._schema_emb_cache.put(ntype, emb.cpu())  # CPU backup
                emb_gpu = emb.to(device)
                self._schema_emb_cache.put(cache_key, emb_gpu)  # GPU cache
                return emb_gpu
        
        # Cache-only mode: use zero vector for uncached schemas
        if schema_cache is None:
            self._bump_zero_fallback("nsp_schema_no_cache")
        else:
            self._bump_zero_fallback("nsp_schema_miss")
        emb = torch.zeros(1, 1024, dtype=torch.float32)
        self._schema_emb_cache.put(ntype, emb.cpu())  # CPU backup
        emb_gpu = emb.to(device)
        self._schema_emb_cache.put(cache_key, emb_gpu)  # GPU cache
        return emb_gpu

    def forward(
        self,
        trajectory_data: List[HeteroData],
        goal_emb: torch.Tensor,
        step_ids: torch.Tensor = None,
        collect_nsp_metrics: bool = False,
        collect_nsp_logits: bool = False,
    ):
        """Unified forward pass for Goal-Conditioned Autoregressive Planning.
        
        All data is treated as trajectories:
        - Transitions are L=2 trajectories: [S_0, S_1]
        - Longer sequences: [S_0, S_1, S_2, ...]
        
        Loss: Next State Prediction (autoregressive)
        - For position t, predict S_{t+1} using context [Goal, S_0, ..., S_t]
        
        Args:
            trajectory_data: List of L HeteroData batches, each containing B state graphs
                             trajectory_data[t] contains candidate relations with y_exist labels
                             for what relations exist in the NEXT state (t+1)
            goal_emb: [B, 1024] goal state embedding
            step_ids: [B, L] time step indices for positional encoding
        
        Returns:
            losses: Dict of loss components
            refined_seq: [B, L, hidden] refined state embeddings
        """
        dev = next(self.parameters()).device
        losses: Dict[str, torch.Tensor] = {}
        bce = nn.BCEWithLogitsLoss()
        if collect_nsp_metrics:
            bce_none = nn.BCEWithLogitsLoss(reduction='none')
        logits_buffer = [] if collect_nsp_logits else None
        targets_buffer = [] if collect_nsp_logits else None
        
        L = len(trajectory_data)
        B = goal_emb.size(0)
        
        # Step 1: Encode each state graph with GNN (local physics)
        graph_embeddings = []
        all_x_dicts = []
        
        for t, state_data in enumerate(trajectory_data):
            x_dict = self.encoder(state_data, return_masked_info=False)
            g_t = self._pool_graph(x_dict, state_data)  # [B, hidden+1]
            graph_embeddings.append(g_t)
            all_x_dicts.append(x_dict)
        
        # Stack to [B, L, hidden+1]
        graph_seq = torch.stack(graph_embeddings, dim=1)
        
        # Step 2: Apply Temporal Transformer with Prefix-Causal Attention
        # Goal is prefix (always visible), states are causal (see past only)
        refined_seq = self.temporal_transformer(
            graph_seq,
            goal_emb=goal_emb,
            step_ids=step_ids,
        )

        # Optional diagnostics: monitor feature norm saturation
        if getattr(self, "_collect_norm_stats", False):
            with torch.no_grad():
                graph_norms = graph_seq[..., :-1].detach().norm(p=2, dim=-1)
                refined_norms = refined_seq[..., :-1].detach().norm(p=2, dim=-1)

                def _summarize(norms: torch.Tensor) -> Dict[str, float]:
                    return {
                        "min": norms.min().item(),
                        "max": norms.max().item(),
                        "mean": norms.mean().item(),
                    }

                self._last_norm_stats = {
                    "graph_seq": _summarize(graph_norms),
                    "refined_seq": _summarize(refined_norms),
                }
        
        # Step 3: Next State Prediction Loss (autoregressive)
        # For each position t, predict candidates attached to state t (representing transition t -> t+1)
        # The candidates are in state_data[t], and their embeddings x_dict[t] are computed from S_t context.
        # We also collect simple statistics for debugging pathological low-loss batches.
        pos_total = 0
        neg_total = 0
        cand_total = 0
        sample_recorded = False
        sample_logits = None
        sample_target = None
        sample_ntype = ""
        sample_t = -1
        per_ntype_stats: Dict[str, Dict[str, float]] = {}

        per_sample_metrics = None
        if collect_nsp_metrics:
            per_sample_metrics = {
                'tp': torch.zeros(B, device=dev),
                'fp': torch.zeros(B, device=dev),
                'tn': torch.zeros(B, device=dev),
                'fn': torch.zeros(B, device=dev),
                'total': torch.zeros(B, device=dev),
                'loss_sum': torch.zeros(B, device=dev),
            }

        # NSP routing keys computed inside head in tangent space
        nsp_routing_keys = None

        for t in range(L):
            context_t = refined_seq[:, t, :]  # [B, hidden+1]
            
            state_data = trajectory_data[t]
            x_dict = all_x_dicts[t]
            
            # Predict candidate relation existence
            for ntype in state_data.node_types:
                if not ntype.endswith('_cand'):
                    continue
                if 'y_exist' not in state_data[ntype]:
                    continue
                
                x = x_dict.get(ntype)
                if x is None or x.numel() == 0:
                    continue

                # Get batch assignment for candidate nodes
                if hasattr(state_data[ntype], 'batch'):
                    node_batch = state_data[ntype].batch.to(dev)
                    # Broadcast context embedding to each candidate node
                    context_broadcast = context_t[node_batch]  # [N_cand, hidden+1]
                    
                    if self.use_semantic_nsp:
                        # Mode 1: Semantic-routed prototype heads
                        # Get schema embedding for this relation type
                        schema_emb = self._get_schema_embedding(ntype, dev)
                        logits = self.semantic_nsp_head(
                            x,
                            context_broadcast,
                            schema_emb,
                            keys=nsp_routing_keys,
                        )
                    else:
                        # Mode 2: Per-relation-type heads (original)
                        if ntype not in self.nsp_head:
                            self.nsp_head[ntype] = nn.Sequential(
                                nn.Linear(self.aug_dim * 2, self.aug_dim),
                                nn.ReLU(),
                                nn.Linear(self.aug_dim, 1),
                            ).to(dev)
                        combined = torch.cat([x, context_broadcast], dim=-1)  # [N_cand, hidden*2]
                        logits = self.nsp_head[ntype](combined).squeeze(-1)  # [N_cand]
                    
                    target = state_data[ntype]['y_exist'].to(dev).float()

                    if collect_nsp_logits and logits_buffer is not None and targets_buffer is not None:
                        logits_buffer.append(logits.detach().cpu())
                        targets_buffer.append(target.detach().cpu())
                    
                    loss_nsp = bce(logits, target)
                    losses[f'NSP/{ntype}/t{t}'] = loss_nsp

                    if collect_nsp_metrics and per_sample_metrics is not None:
                        with torch.no_grad():
                            probs = torch.sigmoid(logits.detach())
                            preds = (probs > 0.5).to(target.dtype)

                            is_tp = ((preds == 1) & (target == 1)).to(torch.float32)
                            is_fp = ((preds == 1) & (target == 0)).to(torch.float32)
                            is_tn = ((preds == 0) & (target == 0)).to(torch.float32)
                            is_fn = ((preds == 0) & (target == 1)).to(torch.float32)

                            idx = node_batch.to(torch.long)
                            per_sample_metrics['tp'].scatter_add_(0, idx, is_tp)
                            per_sample_metrics['fp'].scatter_add_(0, idx, is_fp)
                            per_sample_metrics['tn'].scatter_add_(0, idx, is_tn)
                            per_sample_metrics['fn'].scatter_add_(0, idx, is_fn)
                            per_sample_metrics['total'].scatter_add_(
                                0, idx, torch.ones_like(is_tp, dtype=torch.float32)
                            )

                            loss_vec = bce_none(logits.detach(), target)
                            per_sample_metrics['loss_sum'].scatter_add_(0, idx, loss_vec.to(torch.float32))

                    # Debug stats: count positives / negatives / total candidates
                    with torch.no_grad():
                        stat = per_ntype_stats.get(ntype)
                        if stat is None:
                            stat = {
                                "pos": 0.0,
                                "neg": 0.0,
                                "count": 0.0,
                                "logit_sum": 0.0,
                                "prob_sum": 0.0,
                            }
                            per_ntype_stats[ntype] = stat
                        count = float(target.numel())
                        stat["count"] += count
                        stat["pos"] += float((target == 1).sum().item())
                        stat["neg"] += float((target == 0).sum().item())
                        stat["logit_sum"] += float(logits.detach().sum().item())
                        stat["prob_sum"] += float(torch.sigmoid(logits.detach()).sum().item())
                        pos_total += int((target == 1).sum().item())
                        neg_total += int((target == 0).sum().item())
                        cand_total += int(target.numel())
                        if not sample_recorded and target.numel() > 0:
                            k = min(8, target.numel())
                            sample_logits = logits[:k].detach().cpu()
                            sample_target = target[:k].detach().cpu()
                            sample_ntype = ntype
                            sample_t = t
                            sample_recorded = True
        
        # Add prototype diversity loss if using semantic NSP
        if self.use_semantic_nsp and self.diversity_loss_weight > 0:
            div_loss = prototype_diversity_loss(self.semantic_nsp_head.prototype_anchors)
            losses['diversity'] = div_loss * self.diversity_loss_weight
        
        # Add load balancing auxiliary loss (DeepSeek-MoE style)
        # This encourages uniform expert utilization and prevents collapse
        load_balance_weight = 0.01  # alpha coefficient for auxiliary loss
        
        # Encoder load balancing loss (always add - if 0, no impact on gradient)
        encoder_lb_loss = self.encoder.get_load_balancing_loss()
        losses['load_balance_encoder'] = encoder_lb_loss * load_balance_weight
        
        # NSP head load balancing loss
        if self.use_semantic_nsp:
            nsp_lb_loss = self.semantic_nsp_head.get_load_balancing_loss()
            losses['load_balance_nsp'] = nsp_lb_loss * load_balance_weight
        
        # Aggregate losses
        losses['total'] = self._aggregate_losses(losses)

        # Expose NSP statistics for external debugging (e.g., in training loop)
        try:
            self._last_nsp_stats = {
                "pos": pos_total,
                "neg": neg_total,
                "cand": cand_total,
                "sample_ntype": sample_ntype,
                "sample_t": sample_t,
                "sample_logits": sample_logits,
                "sample_target": sample_target,
                "per_ntype": per_ntype_stats,
            }
        except Exception:
            # Debug info should never break training
            self._last_nsp_stats = None

        if collect_nsp_metrics and per_sample_metrics is not None:
            try:
                per_total = per_sample_metrics['total'].detach().clone()
                per_loss = per_sample_metrics['loss_sum'] / torch.clamp(per_total, min=1.0)
                per_loss = torch.where(per_total > 0, per_loss, torch.zeros_like(per_loss))
                self._last_nsp_metrics = {
                    'tp': int(per_sample_metrics['tp'].sum().item()),
                    'fp': int(per_sample_metrics['fp'].sum().item()),
                    'tn': int(per_sample_metrics['tn'].sum().item()),
                    'fn': int(per_sample_metrics['fn'].sum().item()),
                    'total': int(per_total.sum().item()),
                    'loss_bce': float((per_sample_metrics['loss_sum'].sum() / torch.clamp(per_total.sum(), min=1.0)).item()),
                    'per_sample': {
                        'tp': per_sample_metrics['tp'].detach().cpu(),
                        'fp': per_sample_metrics['fp'].detach().cpu(),
                        'tn': per_sample_metrics['tn'].detach().cpu(),
                        'fn': per_sample_metrics['fn'].detach().cpu(),
                        'total': per_total.detach().cpu(),
                        'loss_bce': per_loss.detach().cpu(),
                    },
                }
            except Exception:
                self._last_nsp_metrics = None

        if collect_nsp_logits:
            try:
                if logits_buffer and targets_buffer:
                    logits_cat = torch.cat(logits_buffer, dim=0)
                    targets_cat = torch.cat(targets_buffer, dim=0)
                else:
                    logits_cat = torch.empty(0, dtype=torch.float32)
                    targets_cat = torch.empty(0, dtype=torch.float32)
                self._last_nsp_logits = {
                    'logits': logits_cat,
                    'targets': targets_cat,
                }
            except Exception:
                self._last_nsp_logits = None
        else:
            self._last_nsp_logits = None

        return losses, refined_seq
    
    def _aggregate_losses(self, losses: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Aggregate task losses with weights."""
        from collections import defaultdict
        
        # Ensure we return a Tensor, not float
        # Use first parameter's device
        try:
            dev = next(self.parameters()).device
        except StopIteration:
            dev = torch.device('cpu')
            
        total_loss = torch.tensor(0.0, device=dev)
        
        task_losses = defaultdict(list)
        for k, v in losses.items():
            if k == 'total':
                continue
            task_prefix = k.split('/')[0]
            task_losses[task_prefix].append(v)
        
        has_loss = False
        has_grad_loss = False
        for task, loss_list in task_losses.items():
            if loss_list:
                task_avg = sum(loss_list) / len(loss_list)
                weight = self.task_weights.get(task, 1.0)
                total_loss = total_loss + weight * task_avg
                has_loss = True
                if isinstance(task_avg, torch.Tensor) and task_avg.requires_grad:
                    has_grad_loss = True
        
        # Some ablation settings can yield batches where all collected losses are
        # constant monitoring terms (no NSP candidates, zero MoE aux losses, etc.).
        # Backward on such a tensor would fail because it has no grad_fn.
        if not has_loss or not has_grad_loss:
            total_loss = total_loss.detach().clone().requires_grad_(True)
             
        return total_loss
