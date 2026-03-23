#!/usr/bin/env python3
"""
GPT-2 Based Planner Baseline for Next State Prediction (NSP).

This baseline treats planning state prediction as a sequence-to-sequence task:
- Input: Serialized current state (list of literals)
- Output: Serialized next state (list of literals)

We adapt this for the NSP task by:
1. Serializing states as text sequences
2. Using GPT-2 to predict next state literals
3. Mapping predictions back to y_exist labels

This provides a fair comparison with graph-based methods by using a
pre-trained language model (GPT-2) on the same task.
"""

import json
import logging
import os
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pad_sequence
from transformers import GPT2LMHeadModel, GPT2Tokenizer, GPT2Config

_log = logging.getLogger(__name__)


class GPT2PlannerNSP(nn.Module):
    """
    GPT-2 based planner adapted for Next State Prediction.
    
    Architecture:
    1. Serialize current state literals as text
    2. Use GPT-2 to encode the state
    3. Add a classification head for predicting y_exist per candidate
    
    Two modes:
    - 'generative': Generate next state text and parse (slower, more faithful to LLM planning)
    - 'discriminative': Use GPT-2 as encoder + classification head (faster, for fair comparison)
    """
    
    def __init__(
        self,
        model_name: str = "gpt2",
        mode: str = "discriminative",
        hidden_dim: int = 768,
        max_seq_len: int = 512,
        freeze_gpt2: bool = False,
    ):
        """
        Args:
            model_name: HuggingFace model name (gpt2, gpt2-medium, etc.)
            mode: 'discriminative' or 'generative'
            hidden_dim: Hidden dimension for classification head
            max_seq_len: Maximum sequence length
            freeze_gpt2: Whether to freeze GPT-2 weights
        """
        super().__init__()
        self.model_name = model_name
        self.mode = mode
        self.max_seq_len = max_seq_len
        
        _log.info(f"Loading GPT-2 model: {model_name}")
        
        # Load tokenizer and model
        self.tokenizer = GPT2Tokenizer.from_pretrained(model_name)
        self.tokenizer.pad_token = self.tokenizer.eos_token
        
        self.gpt2 = GPT2LMHeadModel.from_pretrained(model_name)
        self.gpt2_hidden_size = self.gpt2.config.n_embd
        
        if freeze_gpt2:
            for param in self.gpt2.parameters():
                param.requires_grad = False
            _log.info("GPT-2 weights frozen")
        
        # Classification head for discriminative mode
        self.classifier = nn.Sequential(
            nn.Linear(self.gpt2_hidden_size, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, 1),
        )
        
        # Candidate encoder (for encoding candidate literals)
        self.candidate_encoder = nn.Sequential(
            nn.Linear(self.gpt2_hidden_size, hidden_dim),
            nn.ReLU(),
        )
        
        # State-candidate attention
        self.attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=4,
            batch_first=True,
        )
    
    def serialize_state(self, literals: List[str]) -> str:
        """
        Serialize a list of state literals into a text string.
        
        Example:
            ["(at robot loc1)", "(holding ball1)"]
            -> "State: at(robot, loc1), holding(ball1)"
        """
        if not literals:
            return "State: empty"
        
        # Clean and format literals
        formatted = []
        for lit in literals:
            lit = lit.strip()
            # Convert PDDL format to more readable format
            if lit.startswith('(') and lit.endswith(')'):
                lit = lit[1:-1]  # Remove outer parens
            parts = lit.split()
            if len(parts) > 1:
                pred = parts[0]
                args = ', '.join(parts[1:])
                formatted.append(f"{pred}({args})")
            else:
                formatted.append(parts[0] if parts else lit)
        
        return "State: " + ", ".join(formatted[:50])  # Limit to avoid too long sequences
    
    def serialize_candidate(self, candidate_name: str) -> str:
        """Serialize a candidate literal for encoding."""
        # Clean format
        name = candidate_name.replace('_cand', '').replace('_', ' ')
        return f"Candidate: {name}"
    
    def encode_text(self, text: str, device: torch.device) -> torch.Tensor:
        """
        Encode text using GPT-2 and return the pooled representation.
        
        Returns:
            Tensor of shape [hidden_size]
        """
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            max_length=self.max_seq_len,
            truncation=True,
            padding=True,
        ).to(device)
        
        with torch.set_grad_enabled(self.training):
            outputs = self.gpt2.transformer(
                input_ids=inputs.input_ids,
                attention_mask=inputs.attention_mask,
            )
            # Use last token as representation (GPT-2 style)
            hidden_states = outputs.last_hidden_state
            # Get the last non-padding token
            seq_lens = inputs.attention_mask.sum(dim=1) - 1
            pooled = hidden_states[torch.arange(hidden_states.size(0)), seq_lens]
        
        return pooled
    
    def forward_discriminative(
        self,
        state_literals: List[str],
        candidate_names: List[str],
        device: torch.device,
    ) -> torch.Tensor:
        """
        Discriminative forward pass.
        
        Args:
            state_literals: List of current state literals
            candidate_names: List of candidate relation names
            device: Device to run on
            
        Returns:
            logits: [num_candidates] - Prediction logits for each candidate
        """
        # Encode current state
        state_text = self.serialize_state(state_literals)
        state_encoding = self.encode_text(state_text, device)  # [1, hidden]
        state_proj = self.candidate_encoder(state_encoding)  # [1, proj_dim]
        
        # Encode each candidate
        candidate_encodings = []
        for cand_name in candidate_names:
            cand_text = self.serialize_candidate(cand_name)
            cand_enc = self.encode_text(cand_text, device)
            candidate_encodings.append(cand_enc)
        
        if not candidate_encodings:
            return torch.tensor([], device=device)
        
        candidates = torch.cat(candidate_encodings, dim=0)  # [num_cand, hidden]
        candidates_proj = self.candidate_encoder(candidates)  # [num_cand, proj_dim]
        
        # Attention: state attends to candidates
        state_proj = state_proj.unsqueeze(0)  # [1, 1, proj_dim]
        candidates_proj = candidates_proj.unsqueeze(0)  # [1, num_cand, proj_dim]
        
        attended, _ = self.attention(
            query=candidates_proj,
            key=state_proj.expand(-1, candidates_proj.size(1), -1),
            value=state_proj.expand(-1, candidates_proj.size(1), -1),
        )
        
        # Combine attended representation with candidate representation
        combined = attended.squeeze(0) + candidates_proj.squeeze(0)  # [num_cand, proj_dim]
        
        # Classify
        logits = self.classifier(combined).squeeze(-1)  # [num_cand]
        
        return logits
    
    def forward_generative(
        self,
        state_literals: List[str],
        candidate_names: List[str],
        device: torch.device,
        max_new_tokens: int = 100,
    ) -> torch.Tensor:
        """
        Generative forward pass - generate next state and check candidates.
        
        This is slower but more faithful to how LLMs are used for planning.
        """
        # Create prompt
        state_text = self.serialize_state(state_literals)
        prompt = f"{state_text}\nNext state:"
        
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            max_length=self.max_seq_len - max_new_tokens,
            truncation=True,
        ).to(device)
        
        # Generate next state
        with torch.no_grad():
            outputs = self.gpt2.generate(
                inputs.input_ids,
                max_new_tokens=max_new_tokens,
                num_return_sequences=1,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        
        generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        generated_next_state = generated_text.split("Next state:")[-1].strip()
        
        # Check which candidates appear in generated text
        logits = []
        for cand_name in candidate_names:
            # Simple string matching (crude but fast)
            cand_clean = cand_name.replace('_cand', '').replace('_', ' ').lower()
            if cand_clean in generated_next_state.lower():
                logits.append(2.0)  # High logit if mentioned
            else:
                logits.append(-2.0)  # Low logit if not mentioned
        
        return torch.tensor(logits, device=device)
    
    def forward(
        self,
        data,  # HeteroData
        mode: Optional[str] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass on HeteroData.
        
        Args:
            data: HeteroData with state literals and candidates
            mode: Override self.mode if specified
            
        Returns:
            Dict mapping node_type -> logits
        """
        mode = mode or self.mode
        device = next(self.parameters()).device
        
        # Extract state literals from data
        state_literals = self._extract_state_literals(data)
        
        results = {}
        
        for ntype in data.node_types:
            if not ntype.endswith('_cand'):
                continue
            if 'y_exist' not in data[ntype]:
                continue
            
            # Get candidate names
            if hasattr(data[ntype], 'name'):
                candidate_names = list(data[ntype].name)
            else:
                # Use node type as proxy
                num_cands = data[ntype].y_exist.size(0)
                candidate_names = [f"{ntype}_{i}" for i in range(num_cands)]
            
            if not candidate_names:
                continue
            
            # Forward based on mode
            if mode == "generative":
                logits = self.forward_generative(state_literals, candidate_names, device)
            else:
                logits = self.forward_discriminative(state_literals, candidate_names, device)
            
            results[ntype] = logits
        
        return results
    
    def _extract_state_literals(self, data) -> List[str]:
        """Extract state literals from HeteroData."""
        literals = []
        
        # Try to get from metadata
        if hasattr(data, 'state_literals'):
            return list(data.state_literals)
        
        # Otherwise construct from node types
        for ntype in data.node_types:
            if ntype.endswith('_cand'):
                continue
            if hasattr(data[ntype], 'name'):
                for name in data[ntype].name:
                    literals.append(f"({ntype} {name})")
        
        return literals[:100]  # Limit for efficiency


class GPT2PlannerSimple(nn.Module):
    """
    Simplified GPT-2 planner that uses GPT-2 as a feature extractor.
    
    This version is faster and more suitable for batch training:
    1. Encode state as text -> GPT-2 -> pooled embedding
    2. Project to prediction dimension
    3. Predict per-candidate existence
    """
    
    def __init__(
        self,
        model_name: str = "gpt2",
        hidden_dim: int = 256,
        max_seq_len: int = 256,
        freeze_backbone: bool = True,
    ):
        super().__init__()
        self.max_seq_len = max_seq_len
        
        _log.info(f"Loading GPT-2 model: {model_name}")
        self.tokenizer = GPT2Tokenizer.from_pretrained(model_name)
        self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # Only load the transformer (not LM head)
        config = GPT2Config.from_pretrained(model_name)
        self.gpt2 = GPT2LMHeadModel.from_pretrained(model_name).transformer
        self.gpt2_hidden = config.n_embd
        
        if freeze_backbone:
            for param in self.gpt2.parameters():
                param.requires_grad = False
            _log.info("GPT-2 backbone frozen")
        
        # State projection
        self.state_proj = nn.Linear(self.gpt2_hidden, hidden_dim)
        
        # Prediction head
        self.head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, 1),
        )
        
        # Node type embedding for candidates
        self.node_type_embedding = nn.Embedding(100, hidden_dim)
    
    def forward(self, data) -> Dict[str, torch.Tensor]:
        """Forward pass on HeteroData."""
        device = next(self.parameters()).device
        
        # Serialize state to text
        state_text = self._serialize_data(data)
        
        # Encode with GPT-2
        inputs = self.tokenizer(
            state_text,
            return_tensors="pt",
            max_length=self.max_seq_len,
            truncation=True,
            padding=True,
        ).to(device)
        
        with torch.set_grad_enabled(self.training and not self._is_frozen()):
            outputs = self.gpt2(
                input_ids=inputs.input_ids,
                attention_mask=inputs.attention_mask,
            )
            # Pool: mean of last layer
            hidden = outputs.last_hidden_state
            mask = inputs.attention_mask.unsqueeze(-1)
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1)  # [1, hidden]
        
        results = {}
        node_type_idx = 0
        
        for ntype in data.node_types:
            if not ntype.endswith('_cand'):
                continue
            if 'y_exist' not in data[ntype]:
                continue
            
            num_cands = data[ntype].y_exist.size(0)
            if num_cands == 0:
                continue
            
            # Add node type embedding
            type_emb = self.node_type_embedding(
                torch.full((num_cands,), node_type_idx % 100, dtype=torch.long, device=device)
            )
            
            # Expand pooled state to all candidates and project
            state_expanded = pooled.expand(num_cands, -1)
            state_proj = self.state_proj(state_expanded)  # [num_cands, hidden_dim]
            
            # Concatenate state and type embedding
            combined = torch.cat([state_proj, type_emb], dim=-1)  # [num_cands, hidden_dim * 2]
            
            logits = self.head(combined).squeeze(-1)
            results[ntype] = logits
            node_type_idx += 1
        
        return results
    
    def _serialize_data(self, data) -> str:
        """Serialize HeteroData to text."""
        parts = ["Planning State:"]
        
        for ntype in data.node_types:
            if ntype.endswith('_cand'):
                continue
            if hasattr(data[ntype], 'name'):
                # Flatten nested lists produced by PyG Batch.from_data_list
                raw = data[ntype].name
                names: list = []
                for item in raw:
                    if isinstance(item, (list, tuple)):
                        names.extend(item)
                    else:
                        names.append(item)
                names = names[:20]  # Limit
                if names:
                    parts.append(f"{ntype}: {', '.join(names)}")
        
        return " ".join(parts)[:500]  # Truncate
    
    def _is_frozen(self) -> bool:
        """Check if GPT-2 backbone is frozen."""
        return not next(self.gpt2.parameters()).requires_grad


def compute_gpt2_loss(
    model: nn.Module,
    data,
    criterion: nn.Module = None,
) -> Tuple[torch.Tensor, int]:
    """Compute NSP loss for GPT-2 model."""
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


if __name__ == "__main__":
    import sys
    
    print("Testing GPT-2 Planner for NSP...")
    
    # Test simple version (faster)
    print("\n1. Testing GPT2PlannerSimple...")
    model = GPT2PlannerSimple(
        model_name="gpt2",
        hidden_dim=128,
        freeze_backbone=True,
    )
    print(f"   Trainable params: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    
    # Create dummy data
    from torch_geometric.data import HeteroData
    data = HeteroData()
    data['location'].name = ['loc1', 'loc2', 'loc3']
    data['robot'].name = ['robot1']
    data['at_cand'].y_exist = torch.tensor([1.0, 0.0, 1.0])
    data['at_cand'].name = ['at_loc1', 'at_loc2', 'at_loc3']
    
    outputs = model(data)
    print(f"   Outputs: {list(outputs.keys())}")
    
    loss, n = compute_gpt2_loss(model, data)
    print(f"   Loss: {loss.item():.4f}, Candidates: {n}")
    
    print("\nTest passed!")
