import torch
import torch.nn as nn
import torch.nn.functional as F
import geoopt


class HyperbolicLayer(nn.Module):
    def __init__(self, c: float = 1.0) -> None:
        super().__init__()
        self.c = nn.Parameter(torch.tensor([c]), requires_grad=False)
        self.manifold = geoopt.PoincareBall(c=self.c)

    def expmap(self, x: torch.Tensor) -> torch.Tensor:
        """将欧氏向量映射到庞加莱球"""
        return self.manifold.expmap0(x)

    def dist(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return self.manifold.dist(x, y)


class HyperbolicContrastiveLoss(nn.Module):
    """结合层级约束的双曲对比损失 (InfoNCE in Poincaré Ball).

    参考: Poincaré Embeddings for Learning Hierarchical Representations
    (Nickel & Kiela, 2017)
    """

    def __init__(self, temperature: float = 0.05, c: float = 1.0) -> None:
        super().__init__()
        self.temperature = temperature
        self.manifold = geoopt.PoincareBall(c=c)
        # 层级惩罚的权重，作为对比损失的正则项
        self.hierarchy_weight = 2.0

    def forward(self, child_emb: torch.Tensor, parent_emb: torch.Tensor) -> torch.Tensor:
        """InfoNCE-style 对比损失 + 半径层级正则.

        child_emb: [B, D]
        parent_emb: [B, D]
        """

        batch_size = child_emb.size(0)

        # --- Part 1: Hyperbolic Contrastive Loss (In-batch negatives) ---
        # 计算所有 child 到所有 parent 的 pairwise 双曲距离矩阵
        dists = []
        for i in range(batch_size):
            c_expanded = child_emb[i].unsqueeze(0).expand(batch_size, -1)
            d = self.manifold.dist(c_expanded, parent_emb)  # [B]
            dists.append(d.unsqueeze(0))
        dist_matrix = torch.cat(dists, dim=0)  # [B, B]

        # 转换为相似度 logits：距离越小，相似度越大
        logits = -dist_matrix / self.temperature

        # InfoNCE / CrossEntropy：对角线 (i, i) 为正样本
        labels = torch.arange(batch_size, device=child_emb.device)
        contrastive_loss = F.cross_entropy(logits, labels)

        # --- Part 2: Hierarchy Regularization ---
        # 期望 parent 比 child 更靠近原点
        norm_child = self.manifold.dist0(child_emb)
        norm_parent = self.manifold.dist0(parent_emb)

        dist_margin = 0.1
        hierarchy_loss = torch.relu(norm_parent - norm_child + dist_margin).mean()

        return contrastive_loss + self.hierarchy_weight * hierarchy_loss
