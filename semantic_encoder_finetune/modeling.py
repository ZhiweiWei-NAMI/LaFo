import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer
from peft import LoraConfig, get_peft_model, TaskType

from geometry import HyperbolicLayer


class HyperbolicBGE(nn.Module):
    def __init__(self, model_name="BAAI/bge-m3", use_lora=True, hyperbolic_dim=1024, embed_dim=1024):
        """Hyperbolic BGE with optional subspace disentanglement.
        
        Args:
            model_name: Base model name
            use_lora: Whether to use LoRA adapters
            hyperbolic_dim: Number of dimensions for hyperbolic subspace (first K dims).
                           Set to embed_dim (1024) for original behavior (all dims hyperbolic).
                           Set to smaller value (e.g., 128) for disentanglement:
                           - First K dims: hyperbolic (hierarchy)
                           - Remaining dims: Euclidean (preserved semantics)
            embed_dim: Total embedding dimension (1024 for BGE-m3)
        """
        super().__init__()
        
        self.hyperbolic_dim = hyperbolic_dim
        self.embed_dim = embed_dim
        self.euclidean_dim = embed_dim - hyperbolic_dim

        # 1. 加载基座
        print(f"Loading {model_name}...")
        print(f"Hyperbolic subspace: first {hyperbolic_dim} dims, Euclidean: remaining {self.euclidean_dim} dims")
        self.base_encoder = AutoModel.from_pretrained(model_name)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)

        if use_lora:
            peft_config = LoraConfig(
                task_type=TaskType.FEATURE_EXTRACTION,
                inference_mode=False,
                r=16,
                lora_alpha=32,
                lora_dropout=0.1,
                target_modules=["query", "key", "value", "dense"],
            )
            self.base_encoder = get_peft_model(self.base_encoder, peft_config)
            self.base_encoder.print_trainable_parameters()

        # 2. 关键修改：模长适配器 (Norm Adapter)
        # 只作用于双曲子空间 (前 hyperbolic_dim 维)
        # BGE输出是归一化的，我们需要一个层来打破归一化，
        # 让抽象概念（Parent）模长变短，具体概念（Child）模长变长。
        self.norm_adapter = nn.Sequential(
            nn.Linear(hyperbolic_dim, hyperbolic_dim),
            nn.Tanh(),
            nn.Linear(hyperbolic_dim, hyperbolic_dim),
        )

        # 初始化技巧：让初始输出接近原向量，但允许通过梯度改变长度
        # 最后一个线性层接近 Identity，但带一点噪声
        nn.init.eye_(self.norm_adapter[2].weight)
        nn.init.constant_(self.norm_adapter[2].bias, 0.0)

        # 半径头：为每个样本学习一个标量半径，防止 expmap 饱和到边界
        # 只作用于双曲子空间
        self.radius_head = nn.Linear(hyperbolic_dim, 1)
        nn.init.zeros_(self.radius_head.weight)
        nn.init.constant_(self.radius_head.bias, 0.0)

        # 3. 双曲投影
        self.hyperbolic_proj = HyperbolicLayer(c=1.0)
        # 最大切空间范数，限制映射稳定性（防边界饱和）
        self.max_tangent_norm = 1.5

    def forward(self, input_ids, attention_mask, return_raw=False):
        """Forward pass with optional raw embedding return for preserve loss.
        
        Args:
            input_ids: Token IDs
            attention_mask: Attention mask
            return_raw: If True, also return the raw BGE embedding (for preserve loss)
        
        Returns:
            If return_raw=False: (B, embed_dim) final embedding
            If return_raw=True: ((B, embed_dim) final, (B, embed_dim) raw)
        """
        # 1. 获取 BGE 原始向量 (Batch, embed_dim)
        outputs = self.base_encoder(input_ids=input_ids, attention_mask=attention_mask)
        raw_emb = outputs[0][:, 0]
        
        K = self.hyperbolic_dim
        
        # 2. 分离子空间
        raw_hyp = raw_emb[:, :K]   # 前 K 维 -> 双曲子空间
        raw_euc = raw_emb[:, K:]   # 后 embed_dim-K 维 -> 欧氏子空间（直接保留）

        # 3. 只对双曲子空间应用 norm_adapter + expmap
        adjusted_hyp = self.norm_adapter(raw_hyp)

        # 3.1 分离方向与半径（方向自由、半径受限以避免边界）
        direction = F.normalize(adjusted_hyp, p=2, dim=1)
        radius = torch.sigmoid(self.radius_head(adjusted_hyp)).squeeze(-1) * self.max_tangent_norm
        tangent = direction * radius.unsqueeze(-1)

        # 3.2 映射到庞加莱球
        hyp_emb = self.hyperbolic_proj.expmap(tangent)  # (B, K)

        # 4. 拼接：[Z_hyp, Z_euc]
        final_emb = torch.cat([hyp_emb, raw_euc], dim=-1)  # (B, embed_dim)

        if return_raw:
            return final_emb, raw_emb
        return final_emb
