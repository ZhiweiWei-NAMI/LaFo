import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import torch
from sklearn.decomposition import PCA
from tqdm import tqdm

from visualize import (
    load_model,
    build_graph_and_embeddings,
    get_node_depth,
    DATA_PATH,
    PLOT_DIR,
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def _ascii_label(text: str) -> str:
    s = text.split(".")[0]
    s = s.split("。")[0]
    s = "".join(ch for ch in s if ord(ch) < 128)
    return s.strip()


def logmap0_numpy(model, x_np: np.ndarray) -> np.ndarray:
    man = model.hyperbolic_proj.manifold
    x = torch.from_numpy(x_np).to(DEVICE)
    with torch.no_grad():
        v = man.logmap0(x)
    return v.detach().cpu().numpy()


def visualize_tangent_pca(max_lines: int = 5000):
    model = load_model(load_adapter=True, load_heads=True)
    G, text_map, _ = build_graph_and_embeddings(model, DATA_PATH, max_lines=max_lines, use_heads=True)
    depths = get_node_depth(G)

    texts = list(text_map.keys())
    if not texts:
        print("No texts available for tangent projection.")
        return

    X = np.stack([text_map[t]["vec"] for t in texts], axis=0)

    print("Projecting to tangent space (Log Map)...")
    T = logmap0_numpy(model, X)

    print("Running PCA...")
    pca = PCA(n_components=2)
    Z = pca.fit_transform(T)

    df = pd.DataFrame({
        "x": Z[:, 0],
        "y": Z[:, 1],
        "text": texts,
        "depth": [depths.get(t, 0) for t in texts],
    })

    plt.figure(figsize=(12, 10), dpi=300)
    sns.scatterplot(
        data=df,
        x="x",
        y="y",
        hue="depth",
        palette="coolwarm_r",
        s=50,
        alpha=0.8,
        edgecolor="black",
        linewidth=0.3,
        legend="full",
    )

    plt.title("Tangent Space Projection (Log-Map)\nHyperbolic Cones Unrolled to Euclidean Plane", fontsize=15)
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.grid(True, linestyle="--", alpha=0.3)

    out_path = PLOT_DIR / "figure4_tangent_projection.png"
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()
    print("Saved", out_path)


if __name__ == "__main__":
    visualize_tangent_pca(max_lines=15000)
