from typing import List, Optional
import os
import torch
from transformers import AutoTokenizer, AutoModel


class TextEncoder(torch.nn.Module):
    def __init__(
        self,
        model_name: str = "bert-base-uncased",
        trainable: bool = False,
        device: Optional[str] = None,
        lora_path: Optional[str] = None,
        merge_lora: bool = True,
        max_length: int = 256,
        disable_geometric_head: bool = False,
    ):
        super().__init__()
        self.max_length = max_length
        self.disable_geometric_head = disable_geometric_head
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        base_model = AutoModel.from_pretrained(model_name)
        if lora_path:
            try:
                from peft import PeftModel
            except Exception as e:  # pragma: no cover
                raise RuntimeError("PEFT is required to load LoRA adapters; please install 'peft'.") from e
            base_model = PeftModel.from_pretrained(base_model, lora_path)
            if merge_lora:
                # fold LoRA weights into base weights for inference embeddings
                base_model = base_model.merge_and_unload()
        self.model = base_model
        if not trainable:
            for p in self.model.parameters():
                p.requires_grad = False
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.to(self.device)

        # Geometric heads support
        self.use_geometric_head = False
        if (
            lora_path
            and not self.disable_geometric_head
            and os.path.exists(os.path.join(lora_path, "hyper_head.pt"))
        ):
            self._load_geometric_head(lora_path)

    def _load_geometric_head(self, model_path: str):
        """Load trained geometric projection heads (norm_adapter + radius_head)."""
        import json
        from semantic_encoder_finetune.geometry import HyperbolicLayer
        
        print(f"[TextEncoder] Loading geometric heads from {model_path}")
        self.use_geometric_head = True
        
        # Load config
        config_path = os.path.join(model_path, "disentangle_config.json")
        if os.path.exists(config_path):
            with open(config_path, 'r') as f:
                config = json.load(f)
            self.hyperbolic_dim = config.get("hyperbolic_dim", 1024)
        else:
            self.hyperbolic_dim = 1024
            
        # Load weights
        head_state = torch.load(os.path.join(model_path, "hyper_head.pt"), map_location=self.device)
        
        K = self.hyperbolic_dim
        self.norm_adapter = torch.nn.Sequential(
            torch.nn.Linear(K, K),
            torch.nn.Tanh(),
            torch.nn.Linear(K, K),
        ).to(self.device)
        
        self.radius_head = torch.nn.Linear(K, 1).to(self.device)
        
        self.norm_adapter.load_state_dict(head_state["norm_adapter"])
        self.radius_head.load_state_dict(head_state["radius_head"])
        
        # Freeze heads
        for p in self.norm_adapter.parameters(): p.requires_grad = False
        for p in self.radius_head.parameters(): p.requires_grad = False
            
        self.hyperbolic_proj = HyperbolicLayer(c=1.0).to(self.device)
        self.max_tangent_norm = 1.5
        print(f"[TextEncoder] Geometric head enabled. K={K}, c=1.0")

    @torch.no_grad()
    def encode(self, texts: List[str]) -> torch.Tensor:
        self.model.eval()
        toks = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        ).to(self.device)
        out = self.model(**toks)
        if hasattr(out, "pooler_output") and out.pooler_output is not None:
            emb = out.pooler_output
        else:
            h = out.last_hidden_state
            mask = toks["attention_mask"].unsqueeze(-1).to(h.dtype)
            denom = mask.sum(dim=1).clamp(min=1)
            emb = (h * mask).sum(dim=1) / denom
            
        # Apply geometric projection if enabled
        if self.use_geometric_head:
            emb = self._apply_geometric_projection(emb)
            
        return emb

    def _apply_geometric_projection(self, raw_emb: torch.Tensor) -> torch.Tensor:
        """Apply norm adjustment and hyperbolic projection."""
        import torch.nn.functional as F
        K = self.hyperbolic_dim
        
        # 1. Split subspaces
        raw_hyp = raw_emb[:, :K]
        raw_euc = raw_emb[:, K:]
        
        # 2. Adjust hyperbolic part
        # norm_adapter logic: break normalization to restore hierarchy
        adjusted_hyp = self.norm_adapter(raw_hyp)
        
        direction = F.normalize(adjusted_hyp, p=2, dim=1)
        radius = torch.sigmoid(self.radius_head(adjusted_hyp)).squeeze(-1) * self.max_tangent_norm
        tangent = direction * radius.unsqueeze(-1)
        
        # 3. Project to Poincaré ball
        hyp_emb = self.hyperbolic_proj.expmap(tangent)
        
        # 4. Re-assemble
        if raw_euc.shape[1] > 0:
            final_emb = torch.cat([hyp_emb, raw_euc], dim=-1)
        else:
            final_emb = hyp_emb
            
        return final_emb

    @torch.no_grad()
    def encode_long_text(self, text: str, chunk_size: int = 4096) -> torch.Tensor:
        """Encode a single long text by chunking and averaging embeddings.
        
        Args:
            text: Input text string
            chunk_size: Max tokens per chunk (default 4096 to fit in GPU)
            
        Returns:
            emb: [hidden_dim] pooled embedding
        """
        self.model.eval()
        # Tokenize without truncation first
        tokens = self.tokenizer(text, return_tensors="pt", add_special_tokens=True)["input_ids"][0]
        total_len = len(tokens)
        
        if total_len <= chunk_size:
            # Short enough, encode directly
            return self.encode([text])[0]
        
        # Chunking
        chunks = []
        for i in range(0, total_len, chunk_size - 2): # -2 for [CLS], [SEP] overlap safety
            # Slice tokens
            chunk_tokens = tokens[i : i + chunk_size]
            # Decode back to string to use standard encode() which handles special tokens
            chunk_text = self.tokenizer.decode(chunk_tokens, skip_special_tokens=True)
            chunks.append(chunk_text)
        
        # Encode chunks
        embs = []
        for chunk in chunks:
            # Temporarily set max_length to chunk_size to allow full encoding
            original_max = self.max_length
            self.max_length = chunk_size + 16 # buffer
            try:
                emb = self.encode([chunk])[0] # [hidden]
                embs.append(emb)
            finally:
                self.max_length = original_max
        
        # Average pooling
        if not embs:
            return torch.zeros(self.model.config.hidden_size, device=self.device)
        
        final_emb = torch.stack(embs).mean(dim=0)
        return final_emb

    def forward(self, texts: List[str]) -> torch.Tensor:
        toks = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        ).to(self.device)
        out = self.model(**toks)
        if hasattr(out, "pooler_output") and out.pooler_output is not None:
            emb = out.pooler_output
        else:
            h = out.last_hidden_state
            mask = toks["attention_mask"].unsqueeze(-1).to(h.dtype)
            denom = mask.sum(dim=1).clamp(min=1)
            emb = (h * mask).sum(dim=1) / denom
        return emb
