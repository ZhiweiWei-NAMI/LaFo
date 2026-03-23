import os
from pathlib import Path

import json
import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import networkx as nx
import pandas as pd
import umap
from matplotlib.patches import Circle
from tqdm import tqdm
from sklearn.cluster import KMeans

from modeling import HyperbolicBGE
from peft import PeftModel


# ================= Paths & Config =================
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models" / "output_lora"
DATA_PATH = BASE_DIR / "data" / "train_data.jsonl"
PLOT_DIR = BASE_DIR / "plot"
PLOT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Academic plotting style
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["axes.linewidth"] = 1.5
plt.rcParams["xtick.major.width"] = 1.5
plt.rcParams["ytick.major.width"] = 1.5


def load_model(load_adapter: bool = True, load_heads: bool = True):
    print("Loading model for visualization...")
    model = HyperbolicBGE(model_name="BAAI/bge-m3", use_lora=False)

    adapter_cfg = MODEL_DIR / "adapter_config.json"
    if load_adapter and adapter_cfg.exists():
        model.base_encoder = PeftModel.from_pretrained(model.base_encoder, str(MODEL_DIR))
        print("Loaded LoRA adapter from:", MODEL_DIR)
    elif load_adapter:
        print("Requested LoRA adapter but none found at", MODEL_DIR, "— running base encoder only.")
    else:
        print("LoRA adapter disabled — running base encoder only.")

    head_path = MODEL_DIR / "hyper_head.pt"
    if load_heads and head_path.exists():
        state = torch.load(str(head_path), map_location=DEVICE)
        if "norm_adapter" in state:
            model.norm_adapter.load_state_dict(state["norm_adapter"])
        if "radius_head" in state:
            model.radius_head.load_state_dict(state["radius_head"])
        print("Loaded hyperbolic heads from:", head_path)
    elif load_heads:
        print("Requested hyperbolic heads but none found at", head_path, "— using default init.")
    else:
        print("Hyperbolic heads disabled for this run (no geometry adaptation).")

    model.to(DEVICE)
    model.eval()
    return model


def build_graph_and_embeddings(model, data_path: Path, max_lines: int = 15000, use_heads: bool = True):
    """Build a parent->child DAG and compute embeddings for all unique texts.

    Returns:
        G: nx.DiGraph with edges parent->child
        text_map: {text: {"vec": np.ndarray[D], "norm": float}}
        edges: list of (child_text, parent_text)
    """
    G = nx.DiGraph()

    print("Reading data and building edge list...")
    lines = []
    with open(data_path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= max_lines:
                break
            lines.append(json.loads(line))

    unique_texts = set()
    edges = []

    for item in lines:
        c_text = item["child_text"]
        p_text = item["parent_text"]
        unique_texts.add(c_text)
        unique_texts.add(p_text)
        edges.append((c_text, p_text))  # store as (child, parent)
        G.add_edge(p_text, c_text)  # parent -> child

    print(f"Unique texts: {len(unique_texts)}, edges: {len(edges)}")

    # Batch inference
    unique_texts = list(unique_texts)
    batch_size = 32
    vectors = []
    norms = []  # Euclidean radius in Poincaré ball (0..1)

    with torch.no_grad():
        for i in tqdm(range(0, len(unique_texts), batch_size), desc="Embedding"):
            batch = unique_texts[i : i + batch_size]
            inputs = model.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            )
            inputs = {k: v.to(DEVICE) for k, v in inputs.items()}

            if use_heads:
                emb = model(**inputs)
            else:
                outputs = model.base_encoder(**inputs)
                raw_emb = outputs[0][:, 0]
                direction = F.normalize(raw_emb, p=2, dim=1)
                radius = torch.full(
                    (direction.size(0),),
                    0.9,
                    device=direction.device,
                    dtype=direction.dtype,
                )
                tangent = direction * radius.unsqueeze(-1)
                emb = model.hyperbolic_proj.expmap(tangent)
            vs = emb.detach().cpu().numpy()
            rs = torch.norm(emb, p=2, dim=1).detach().cpu().numpy()

            vectors.append(vs)
            norms.append(rs)

    vectors = np.concatenate(vectors, axis=0) if vectors else np.zeros((0, 1024))
    norms = np.concatenate(norms, axis=0) if norms else np.zeros((0,))

    text_map = {txt: {"vec": v, "norm": r} for txt, v, r in zip(unique_texts, vectors, norms)}
    return G, text_map, edges


def get_node_depth(G: nx.DiGraph):
    """Compute depth per node with roots (in_degree=0) as depth 0.
    If multiple roots, take max depth across sources.
    """
    depths = {}
    roots = [n for n, d in G.in_degree() if d == 0]
    if not roots:
        # If no explicit roots, return zeros to avoid crashes
        return {n: 0 for n in G.nodes}

    for root in roots:
        sp = nx.shortest_path_length(G, source=root)
        for node, depth in sp.items():
            if node in depths:
                depths[node] = max(depths[node], depth)
            else:
                depths[node] = depth
    return depths


# ================= Plotting =================


def plot_poincare_disk(text_map, edges, depths, out_suffix: str = "", annotate_outer_k: int = 0):
    """Figure 1: Poincaré Disk Projection via polar coordinates.

    Angle = UMAP(High-Dim vectors) -> arctan2 angle
    Radius = Euclidean radius ||z|| in the Poincaré ball (faithful to disk geometry)
    """
    print("Generating Poincaré Disk plot...")

    texts = list(text_map.keys())
    if len(texts) == 0:
        print("No texts to plot.")
        return

    vectors = np.array([text_map[t]["vec"] for t in texts])
    real_norms = np.array([text_map[t]["norm"] for t in texts])

    # UMAP to 2D, then use angle only
    reducer = umap.UMAP(n_components=2, metric="cosine", random_state=42)
    embedding_2d = reducer.fit_transform(vectors)
    angles = np.arctan2(embedding_2d[:, 1], embedding_2d[:, 0])

    r = real_norms.clip(0.0, 0.999)  # keep inside unit disk
    x = r * np.cos(angles)
    y = r * np.sin(angles)

    plot_df = pd.DataFrame(
        {
            "x": x,
            "y": y,
            "text": texts,
            "depth": [depths.get(t, 0) for t in texts],
        }
    )

    fig, ax = plt.subplots(figsize=(10, 10), dpi=300)

    # Unit circle boundary
    boundary = Circle((0, 0), 1.0, color="black", fill=False, linestyle="--", linewidth=1, alpha=0.5)
    ax.add_patch(boundary)

    coord_map = {row["text"]: (row["x"], row["y"]) for _, row in plot_df.iterrows()}

    # Draw edges (parent->child stored as (child, parent) in edges list index)
    for child, parent in edges:
        if child in coord_map and parent in coord_map:
            cx, cy = coord_map[child]
            px, py = coord_map[parent]
            ax.plot([px, cx], [py, cy], color="gray", alpha=0.15, linewidth=0.5, zorder=1)

    sns.scatterplot(
        data=plot_df,
        x="x",
        y="y",
        hue="depth",
        palette="viridis",
        s=60,
        edgecolor="white",
        linewidth=0.5,
        ax=ax,
        zorder=2,
        legend="full",
    )

    ax.set_xlim(-1.05, 1.05)
    ax.set_ylim(-1.05, 1.05)
    ax.set_aspect("equal")
    ax.axis("off")
    plt.title("Learned Poincaré Embeddings\n(Radius ∝ Euclidean Norm in Disk)", fontsize=16)

    plt.tight_layout()
    out_name = "figure1_poincare_disk" + out_suffix + ".png"
    out_path = PLOT_DIR / out_name
    plt.savefig(out_path)
    plt.close(fig)
    print("Saved", out_path)


def plot_poincare_disk_advanced(G, text_map, edges, depths, out_name: str = "figure1_galaxy_pro.png"):
    print("Generating Advanced Poincaré Galaxy Plot...")

    texts = list(text_map.keys())
    if not texts:
        print("No texts to plot in advanced view.")
        return

    vectors = np.array([text_map[t]["vec"] for t in texts])
    real_norms = np.array([text_map[t]["norm"] for t in texts])

    reducer = umap.UMAP(n_components=2, metric="cosine", random_state=42)
    embedding_2d = reducer.fit_transform(vectors)
    angles = np.arctan2(embedding_2d[:, 1], embedding_2d[:, 0])

    r = real_norms
    x = r * np.cos(angles)
    y = r * np.sin(angles)

    n_clusters = 5
    kmeans = KMeans(n_clusters=n_clusters, random_state=42)
    cluster_labels = kmeans.fit_predict(angles.reshape(-1, 1))

    df = pd.DataFrame(
        {
            "x": x,
            "y": y,
            "text": texts,
            "depth": [depths.get(t, 0) for t in texts],
            "cluster": cluster_labels,
        }
    )

    fig, ax = plt.subplots(figsize=(12, 12), dpi=300)

    sns.kdeplot(
        data=df,
        x="x",
        y="y",
        fill=True,
        cmap="mako",
        thresh=0.05,
        alpha=0.3,
        ax=ax,
        levels=10,
        zorder=0,
    )

    boundary = Circle((0, 0), 1.0, color="#333333", fill=False, linestyle="--", linewidth=1.5, alpha=0.8)
    ax.add_patch(boundary)

    coord_map = {row["text"]: (row["x"], row["y"]) for _, row in df.iterrows()}
    for child, parent in edges:
        if child in coord_map and parent in coord_map:
            cx, cy = coord_map[child]
            px, py = coord_map[parent]
            dist_sq = (cx - px) ** 2 + (cy - py) ** 2
            if dist_sq < 1.5:
                ax.plot([px, cx], [py, cy], color="gray", alpha=0.1, linewidth=0.3, zorder=1)

    sns.scatterplot(
        data=df,
        x="x",
        y="y",
        hue="cluster",
        palette="Set2",
        style="cluster",
        size="depth",
        sizes=(20, 100),
        alpha=0.9,
        edgecolor="white",
        linewidth=0.5,
        ax=ax,
        zorder=2,
        legend=False,
    )

    ax.set_xlim(-1.1, 1.1)
    ax.set_ylim(-1.1, 1.1)
    ax.set_aspect("equal")
    ax.axis("off")

    plt.title(
        "Poincaré Semantic Galaxy: Low-Altitude Ontology\n(Color=Semantic Cluster, Radius=Hierarchy Depth)",
        fontsize=15,
        pad=20,
    )

    plt.tight_layout()
    out_path = PLOT_DIR / out_name
    plt.savefig(out_path, facecolor="white")
    plt.close(fig)
    print("Saved", out_path)


def plot_norm_depth_distribution(text_map, depths, max_depth: int = 6, out_suffix: str = ""):
    """Figure 2: Boxplot of Euclidean radius vs. ontology depth."""
    print("Generating Norm-Depth distribution plot...")

    data = []
    for txt, info in text_map.items():
        d = depths.get(txt, -1)
        if 0 <= d <= max_depth:
            data.append({"Depth": d, "Euclidean Radius": float(info["norm"])})

    if not data:
        print("No data points for norm-depth plot.")
        return

    df = pd.DataFrame(data)

    fig, ax = plt.subplots(figsize=(8, 6), dpi=300)
    sns.boxplot(
        x="Depth",
        y="Euclidean Radius",
        hue="Depth",
        data=df,
        palette="Blues",
        width=0.5,
        ax=ax,
        dodge=False,
    )
    leg = ax.get_legend()
    if leg is not None:
        leg.remove()
    sns.swarmplot(x="Depth", y="Euclidean Radius", data=df, color=".25", size=2, alpha=0.6, ax=ax)

    means = df.groupby("Depth")["Euclidean Radius"].mean()
    for depth, mean_val in means.items():
        ax.text(
            depth,
            mean_val,
            f"{mean_val:.3f}",
            ha="center",
            va="bottom",
            fontsize=8,
            color="black",
        )

    plt.title("Norm Growth by Ontology Depth", fontsize=14)
    plt.xlabel("Ontological Depth (0=Root)", fontsize=12)
    plt.ylabel("Euclidean Radius (||z||)", fontsize=12)
    plt.grid(axis="y", linestyle="--", alpha=0.5)

    plt.tight_layout()
    out_name = "figure2_norm_stats" + out_suffix + ".png"
    out_path = PLOT_DIR / out_name
    plt.savefig(out_path)
    plt.close(fig)
    print("Saved", out_path)


if __name__ == "__main__":
    # 1) LoRA + hyperbolic heads (fine-tuned geometry)
    model_lora = load_model(load_adapter=True, load_heads=True)
    G_lora, text_map_lora, edges_lora = build_graph_and_embeddings(
        model_lora, DATA_PATH, use_heads=True
    )
    depths_lora = get_node_depth(G_lora)
    plot_poincare_disk(
        text_map_lora,
        edges_lora,
        depths_lora,
        out_suffix="",
        annotate_outer_k=5,
    )
    plot_norm_depth_distribution(text_map_lora, depths_lora, out_suffix="")
    plot_poincare_disk_advanced(G_lora, text_map_lora, edges_lora, depths_lora, out_name="figure1_galaxy_pro.png")

    # 2) No LoRA finetuning + hyperbolic heads
    model_nofinetune = load_model(load_adapter=False, load_heads=True)
    G_nof, text_map_nof, edges_nof = build_graph_and_embeddings(
        model_nofinetune, DATA_PATH, use_heads=True
    )
    depths_nof = get_node_depth(G_nof)
    plot_poincare_disk(
        text_map_nof,
        edges_nof,
        depths_nof,
        out_suffix="_no_finetune",
        annotate_outer_k=5,
    )
    plot_norm_depth_distribution(text_map_nof, depths_nof, out_suffix="_no_finetune")

    # 3) LoRA finetuning but without geometry heads (raw encoder geometry)
    model_noheads = load_model(load_adapter=True, load_heads=False)
    G_nh, text_map_nh, edges_nh = build_graph_and_embeddings(
        model_noheads, DATA_PATH, use_heads=False
    )
    depths_nh = get_node_depth(G_nh)
    plot_poincare_disk(
        text_map_nh,
        edges_nh,
        depths_nh,
        out_suffix="_no_heads",
        annotate_outer_k=0,
    )
    plot_norm_depth_distribution(text_map_nh, depths_nh, out_suffix="_no_heads")
