import os
import argparse

import torch
from peft import PeftModel

from modeling import HyperbolicBGE


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def test_hierarchy(use_adapter: bool = True, use_heads: bool = True) -> None:
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    lora_dir = os.path.join(base_dir, "models", "output_lora")

    print(f"Loading model... use_adapter={use_adapter}")
    model = HyperbolicBGE(model_name="BAAI/bge-m3", use_lora=False)
    if use_adapter:
        adapter_cfg = os.path.join(lora_dir, "adapter_config.json")
        if os.path.exists(adapter_cfg):
            model.base_encoder = PeftModel.from_pretrained(model.base_encoder, lora_dir)
            print("Loaded LoRA adapter from:", lora_dir)
        else:
            print("No adapter found at", lora_dir, "— running base model.")
    # 尝试加载已训练的几何头（norm_adapter / radius_head），使半径学习生效
    if use_heads:
        head_path = os.path.join(lora_dir, "hyper_head.pt")
        if os.path.exists(head_path):
            state = torch.load(head_path, map_location=DEVICE)
            if "norm_adapter" in state:
                model.norm_adapter.load_state_dict(state["norm_adapter"])
            if "radius_head" in state:
                model.radius_head.load_state_dict(state["radius_head"])
            print("Loaded hyperbolic heads from:", head_path)
        else:
            print("No hyperbolic heads found at", head_path, "— using default initialization (norms may be constant initially).")
    model.to(DEVICE)
    model.eval()

    pairs = [
    ("Agent", "Agent. An entity that can act and make decisions in an environment."),
    ("SoftwareService", "SoftwareService. A software-based service that provides specific functionality, often via an API or user interface."),
    ("UAV Agent", "UAV Agent. An unmanned aerial vehicle (UAV) controlled by an onboard or remote agent."),
    ("Fruit", "Fruit. An edible, usually sweet plant structure that contains seeds."),
    ("Banana", "Banana. A yellow, elongated fruit with soft, sweet flesh."),
    ("Apple", "Apple. A round fruit, typically red, green, or yellow, with crisp flesh."),
    ("Orange", "Orange. A citrus fruit with a thick orange rind and juicy, segmented flesh."),
]

    texts = [p[1] for p in pairs]
    inputs = model.tokenizer(texts, padding=True, return_tensors="pt")
    inputs = {k: v.to(DEVICE) for k, v in inputs.items()}

    with torch.no_grad():
        embeddings = model(**inputs)

    manifold = model.hyperbolic_proj.manifold
    norms = manifold.dist0(embeddings)

    print("\n--- Norm Analysis (Should increase with specificity) ---")
    for i, (name, _) in enumerate(pairs):
        print(f"{name}: Norm = {norms[i].item():.4f}")

    print("\n--- Hierarchy Check ---")
    if norms[0] < norms[1]:
        print("SUCCESS: Agent (Parent) is closer to origin than SoftwareService (Child).")
    else:
        print("FAIL: Hierarchy logic violated.")

    # 基础对比
    dist_agent_sw = manifold.dist(embeddings[0], embeddings[1]).item()
    dist_agent_banana = manifold.dist(embeddings[0], embeddings[3]).item()

    # 进一步对比
    dist_agent_uav = manifold.dist(embeddings[0], embeddings[2]).item()
    dist_sw_uav = manifold.dist(embeddings[1], embeddings[2]).item()

    dist_sw_banana = manifold.dist(embeddings[1], embeddings[3]).item()
    dist_uav_banana = manifold.dist(embeddings[2], embeddings[3]).item()

    dist_banana_apple = manifold.dist(embeddings[3], embeddings[4]).item()
    dist_banana_orange = manifold.dist(embeddings[3], embeddings[5]).item()
    dist_apple_orange = manifold.dist(embeddings[4], embeddings[5]).item()

    print(f"\nDistance(Agent, SoftwareService) = {dist_agent_sw:.4f}")
    print(f"Distance(Agent, Banana)         = {dist_agent_banana:.4f}")
    print(f"Distance(Agent, UAV Agent)      = {dist_agent_uav:.4f}")
    print(f"Distance(SoftwareService, UAV)  = {dist_sw_uav:.4f}")
    print(f"Distance(SoftwareService, Banana) = {dist_sw_banana:.4f}")
    print(f"Distance(UAV Agent, Banana)     = {dist_uav_banana:.4f}")
    print(f"Distance(Banana, Apple)         = {dist_banana_apple:.4f}")
    print(f"Distance(Banana, Orange)        = {dist_banana_orange:.4f}")
    print(f"Distance(Apple, Orange)         = {dist_apple_orange:.4f}")

    if dist_agent_sw < dist_agent_banana:
        print("SUCCESS: Semantic distance is correct.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-adapter", action="store_true", help="Run without loading LoRA adapter")
    parser.add_argument("--no-heads", action="store_true", help="Do not load trained hyperbolic heads (norm_adapter/radius_head)")
    args = parser.parse_args()
    test_hierarchy(use_adapter=not args.no_adapter, use_heads=not args.no_heads)
