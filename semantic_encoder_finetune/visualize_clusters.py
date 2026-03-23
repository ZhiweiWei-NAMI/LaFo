import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
import umap

from matplotlib.colors import LinearSegmentedColormap
import matplotlib.colors as mcolors

from visualize import load_model, build_graph_and_embeddings, DATA_PATH, PLOT_DIR


N_CLUSTERS = 5


def _ascii_label(text: str) -> str:
    s = text.split(".")[0]
    s = s.split("。")[0]
    s = re.sub(r"^(Concept:\s*|Label:\s*)", "", s, flags=re.IGNORECASE)
    s = re.sub(r"[^A-Za-z0-9\s_\-/]", " ", s)
    s = re.sub(r"\s+", " ", s).strip().lower()
    if not s:
        return ""
    tokens = [t for t in s.split() if len(t) >= 2]
    return " ".join(tokens)


def _cluster_assignments(text_map: dict, n_clusters: int) -> dict:
    texts = list(text_map.keys())
    vectors = np.array([text_map[t]["vec"] for t in texts])
    reducer = umap.UMAP(n_components=2, metric="cosine", random_state=42)
    emb2d = reducer.fit_transform(vectors)
    angles = np.arctan2(emb2d[:, 1], emb2d[:, 0])
    km = KMeans(n_clusters=n_clusters, random_state=42)
    labels = km.fit_predict(angles.reshape(-1, 1))
    return {t: int(c) for t, c in zip(texts, labels)}


def _tfidf_top_frequencies(per_cluster_texts: list[list[str]], top_k: int = 40) -> list[dict]:
    corpus = [" ".join(lst) if lst else "" for lst in per_cluster_texts]
    vec = TfidfVectorizer(token_pattern=r"(?u)\b[\w\-\/]+\b", lowercase=True)
    X = vec.fit_transform(corpus)
    names = vec.get_feature_names_out()
    freqs_per_cluster = []
    for i in range(X.shape[0]):
        row = X[i].toarray().ravel()
        idx = row.argsort()[::-1][:top_k]
        freq = {names[j]: float(row[j]) for j in idx if row[j] > 0}
        freqs_per_cluster.append(freq)
    return freqs_per_cluster


def generate_cluster_wordclouds(n_clusters: int = N_CLUSTERS, max_lines: int = 15000, parents_only: bool = True):
    model = load_model(load_adapter=True, load_heads=True)
    G, text_map, edges = build_graph_and_embeddings(model, DATA_PATH, max_lines=max_lines, use_heads=True)

    if parents_only:
        parents = {p for (_, p) in edges}
        selected_texts = [t for t in text_map.keys() if t in parents]
    else:
        selected_texts = list(text_map.keys())

    subset_map = {t: text_map[t] for t in selected_texts}
    assign = _cluster_assignments(subset_map, n_clusters)
    df = pd.DataFrame({"text": selected_texts, "cluster": [assign[t] for t in selected_texts]})
    df["clean_label"] = df["text"].apply(_ascii_label)

    per_cluster_texts = []
    for i in range(n_clusters):
        subset = df[df["cluster"] == i]["clean_label"].tolist()
        subset = [s for s in subset if s]
        per_cluster_texts.append(subset)

    freqs_per_cluster = _tfidf_top_frequencies(per_cluster_texts, top_k=40)

    colors = sns.color_palette("Set2", n_colors=n_clusters)
    cmaps = [LinearSegmentedColormap.from_list(f"c{i}", ["#FFFFFF", mcolors.to_hex(colors[i])]) for i in range(n_clusters)]

    cols = n_clusters
    fig, axes = plt.subplots(1, cols, figsize=(5 * cols, 5), dpi=300)
    if cols == 1:
        axes = [axes]

    for i in range(n_clusters):
        ax = axes[i]
        freq = freqs_per_cluster[i]
        if not freq:
            ax.text(0.5, 0.5, "Empty", ha="center", va="center")
            ax.axis("off")
            continue
        wc = WordCloud(
            width=520,
            height=520,
            background_color="white",
            colormap=cmaps[i],
            max_words=40,
            prefer_horizontal=0.9,
        )
        wc = wc.generate_from_frequencies(freq)
        ax.imshow(wc, interpolation="bilinear")
        ax.axis("off")
        ax.set_title(f"Cluster {i}\n(N={len(per_cluster_texts[i])})", fontsize=12)

    plt.suptitle(f"Semantic Islands (K={n_clusters})", fontsize=16, y=1.02)
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = PLOT_DIR / ("figure3_semantic_islands_parents.png" if parents_only else "figure3_semantic_islands.png")
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out_path)


if __name__ == "__main__":
    generate_cluster_wordclouds(n_clusters=N_CLUSTERS, max_lines=15000, parents_only=True)
