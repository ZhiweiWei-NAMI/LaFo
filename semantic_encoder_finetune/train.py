import os
import json
import argparse

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from transformers import AutoModel

from modeling import HyperbolicBGE
from geometry import HyperbolicContrastiveLoss


class OntologyDataset(Dataset):
    def __init__(self, data_path: str, tokenizer, max_len: int = 512) -> None:
        self.data = []
        with open(data_path, "r", encoding="utf-8") as f:
            for line in f:
                self.data.append(json.loads(line))
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int):
        item = self.data[idx]
        negatives = item.get("negative_texts", [])
        return item["child_text"], item["parent_text"], negatives

    def collate_fn(self, batch):
        children, parents, negatives_list = zip(*batch)

        child_inputs = self.tokenizer(
            list(children),
            padding=True,
            truncation=True,
            max_length=self.max_len,
            return_tensors="pt",
        )
        parent_inputs = self.tokenizer(
            list(parents),
            padding=True,
            truncation=True,
            max_length=self.max_len,
            return_tensors="pt",
        )

        # 为每个正样本收集其负样本，并记录对应 child 的索引
        owner_indices = []  # 长度 = 总负样本数，每个元素是 batch 内 child 的索引
        neg_texts = []
        for idx, negs in enumerate(negatives_list):
            for n in negs:
                owner_indices.append(idx)
                neg_texts.append(n)

        if neg_texts:
            negative_inputs = self.tokenizer(
                neg_texts,
                padding=True,
                truncation=True,
                max_length=self.max_len,
                return_tensors="pt",
            )
        else:
            negative_inputs = None

        return child_inputs, parent_inputs, negative_inputs, owner_indices


def parse_args():
    parser = argparse.ArgumentParser(description="Train HyperbolicBGE with LoRA")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--device", type=str, default="cuda:3" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--model-name", type=str, default="BAAI/bge-m3")
    parser.add_argument("--data-path", type=str, default=None, help="Path to train_data.jsonl")
    parser.add_argument("--output-dir", type=str, default=None, help="Output directory for LoRA adapter")
    
    # Subspace disentanglement
    parser.add_argument("--hyperbolic-dim", type=int, default=1024,
                        help="Dims for hyperbolic subspace (first K dims). Set 1024 for original behavior, "
                             "set smaller (e.g., 128) to preserve Euclidean semantics in remaining dims.")
    parser.add_argument("--lambda-preserve", type=float, default=0.5,
                        help="Weight for Euclidean subspace preservation loss (only used when hyperbolic_dim < 1024)")
    
    return parser.parse_args()


def train() -> None:
    args = parse_args()
    
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_path = args.data_path or os.path.join(base_dir, "data", "train_data.jsonl")
    
    # Output directory: use disentangle suffix if hyperbolic_dim < 1024
    if args.output_dir:
        output_dir = args.output_dir
    elif args.hyperbolic_dim < 1024:
        output_dir = os.path.join(base_dir, "models", "output_lora_disentangle")
    else:
        output_dir = os.path.join(base_dir, "models", "output_lora")

    DEVICE = args.device
    use_preserve_loss = args.hyperbolic_dim < 1024
    
    print(f"=" * 60)
    print(f"Hyperbolic dim: {args.hyperbolic_dim} / 1024")
    print(f"Preserve loss: {'enabled (lambda=' + str(args.lambda_preserve) + ')' if use_preserve_loss else 'disabled'}")
    print(f"Output: {output_dir}")
    print(f"=" * 60)

    model = HyperbolicBGE(
        model_name=args.model_name,
        hyperbolic_dim=args.hyperbolic_dim,
    ).to(DEVICE)
    
    # Frozen base encoder for preserve loss (only if disentangling)
    frozen_encoder = None
    if use_preserve_loss:
        print("Loading frozen base encoder for preserve loss...")
        frozen_encoder = AutoModel.from_pretrained(args.model_name).to(DEVICE)
        frozen_encoder.eval()
        for p in frozen_encoder.parameters():
            p.requires_grad = False

    dataset = OntologyDataset(data_path, model.tokenizer)
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=dataset.collate_fn,
    )

    criterion = HyperbolicContrastiveLoss().to(DEVICE)

    # 参数分组：norm_adapter / radius_head 使用更大学习率，其余（主要是 LoRA）较小学习率
    base_lr = args.lr
    high_lr = 5e-4
    adapter_params = []
    base_params = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "norm_adapter" in name or "radius_head" in name:
            adapter_params.append(param)
        else:
            base_params.append(param)

    optimizer = torch.optim.AdamW(
        [
            {"params": base_params, "lr": base_lr},
            {"params": adapter_params, "lr": high_lr},
        ]
    )

    model.train()
    K = args.hyperbolic_dim

    for epoch in range(args.epochs):
        total_loss = 0.0
        total_hyp_loss = 0.0
        total_preserve_loss = 0.0
        loop = tqdm(dataloader, desc=f"Epoch {epoch + 1}/{args.epochs}")

        for child_inputs, parent_inputs, negative_inputs, owner_indices in loop:
            child_inputs = {k: v.to(DEVICE) for k, v in child_inputs.items()}
            parent_inputs = {k: v.to(DEVICE) for k, v in parent_inputs.items()}

            optimizer.zero_grad()

            # Forward with raw embedding return for preserve loss
            if use_preserve_loss:
                child_emb, child_raw = model(**child_inputs, return_raw=True)
                parent_emb, parent_raw = model(**parent_inputs, return_raw=True)
            else:
                child_emb = model(**child_inputs)
                parent_emb = model(**parent_inputs)

            # L_hyp: 只对前 K 维计算双曲对比损失
            child_hyp = child_emb[:, :K]
            parent_hyp = parent_emb[:, :K]
            loss_hyp = criterion(child_hyp, parent_hyp)

            # L_preserve: 后 1024-K 维与冻结 base 对齐
            loss_preserve = torch.tensor(0.0, device=DEVICE)
            if use_preserve_loss:
                with torch.no_grad():
                    child_base = frozen_encoder(**child_inputs)[0][:, 0]
                    parent_base = frozen_encoder(**parent_inputs)[0][:, 0]
                
                # 取后 1024-K 维
                child_gen = child_emb[:, K:]
                parent_gen = parent_emb[:, K:]
                child_base_gen = child_base[:, K:]
                parent_base_gen = parent_base[:, K:]
                
                # Cosine similarity preservation
                loss_preserve = (1 - F.cosine_similarity(child_gen, child_base_gen, dim=-1)).mean()
                loss_preserve += (1 - F.cosine_similarity(parent_gen, parent_base_gen, dim=-1)).mean()
                loss_preserve = loss_preserve / 2

            loss = loss_hyp + args.lambda_preserve * loss_preserve

            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            total_hyp_loss += loss_hyp.item()
            if use_preserve_loss:
                total_preserve_loss += loss_preserve.item()
            
            if use_preserve_loss:
                loop.set_postfix(loss=loss.item(), hyp=loss_hyp.item(), pres=loss_preserve.item())
            else:
                loop.set_postfix(loss=loss.item())

        avg_loss = total_loss / len(dataloader)
        avg_hyp = total_hyp_loss / len(dataloader)
        if use_preserve_loss:
            avg_pres = total_preserve_loss / len(dataloader)
            print(f"Epoch {epoch + 1} Avg Loss: {avg_loss:.6f} (hyp: {avg_hyp:.6f}, preserve: {avg_pres:.6f})")
        else:
            print(f"Epoch {epoch + 1} Average Loss: {avg_loss:.6f}")

        # 简单监控：查看当前模型下部分样本的双曲范数分布（child / parent）
        model.eval()
        with torch.no_grad():
            sample_size = min(32, len(dataset))
            sample_indices = torch.randperm(len(dataset))[:sample_size]

            sample_children = [dataset[i][0] for i in sample_indices]
            sample_parents = [dataset[i][1] for i in sample_indices]

            child_inputs = model.tokenizer(
                sample_children,
                padding=True,
                truncation=True,
                max_length=dataset.max_len,
                return_tensors="pt",
            )
            parent_inputs = model.tokenizer(
                sample_parents,
                padding=True,
                truncation=True,
                max_length=dataset.max_len,
                return_tensors="pt",
            )

            child_inputs = {k: v.to(DEVICE) for k, v in child_inputs.items()}
            parent_inputs = {k: v.to(DEVICE) for k, v in parent_inputs.items()}

            child_emb = model(**child_inputs)
            parent_emb = model(**parent_inputs)

            # 只对双曲子空间（前 K 维）计算范数
            child_hyp = child_emb[:, :K]
            parent_hyp = parent_emb[:, :K]
            child_norm = criterion.manifold.dist0(child_hyp)
            parent_norm = criterion.manifold.dist0(parent_hyp)

            def _stats(x: torch.Tensor):
                return x.min().item(), x.mean().item(), x.max().item()

            c_min, c_mean, c_max = _stats(child_norm)
            p_min, p_mean, p_max = _stats(parent_norm)

            print(
                f"  [Norm Stats] child dist0 min/mean/max = "
                f"{c_min:.4f} / {c_mean:.4f} / {c_max:.4f}; "
                f"parent dist0 min/mean/max = {p_min:.4f} / {p_mean:.4f} / {p_max:.4f}"
            )

        model.train()

    os.makedirs(output_dir, exist_ok=True)
    # 使用 safetensors 安全序列化，避免后续加载时依赖 torch.load .bin
    model.base_encoder.save_pretrained(output_dir, safe_serialization=True)
    # 另存可学习头（norm_adapter / radius_head）
    head_state = {
        "norm_adapter": model.norm_adapter.state_dict(),
        "radius_head": model.radius_head.state_dict(),
    }
    torch.save(head_state, os.path.join(output_dir, "hyper_head.pt"))
    
    # 保存解纠缠配置
    disentangle_config = {
        "hyperbolic_dim": args.hyperbolic_dim,
        "embed_dim": 1024,
        "lambda_preserve": args.lambda_preserve,
        "model_name": args.model_name,
    }
    with open(os.path.join(output_dir, "disentangle_config.json"), "w") as f:
        json.dump(disentangle_config, f, indent=2)
    
    print(f"Training Complete. Model saved to {output_dir}")
    print(f"Disentangle config: hyperbolic_dim={args.hyperbolic_dim}")
    if use_preserve_loss:
        print(f"Euclidean subspace preserved: dims [{args.hyperbolic_dim}:1024]")


if __name__ == "__main__":
    train()
