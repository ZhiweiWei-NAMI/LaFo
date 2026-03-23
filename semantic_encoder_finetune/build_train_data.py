import json
import os
import random
from collections import defaultdict
from pathlib import Path

from rdflib import BNode, Graph, RDFS
from rdflib.namespace import SKOS


def _literals(graph, node, predicate, lang: str | None = None, limit: int | None = None) -> list[str]:
    values: list[str] = []
    for obj in graph.objects(node, predicate):
        if lang is None or getattr(obj, "language", None) == lang:
            values.append(str(obj))
    if limit is not None:
        return values[:limit]
    return values


def build_concept_views(graph, node) -> dict:
    """Verbalize a concept into separate English and Chinese views.

    Returns a dict with optional keys "en" and "zh".
    """
    uri = str(node)

    labels_en = _literals(graph, node, RDFS.label, lang="en", limit=3)
    labels_zh = _literals(graph, node, RDFS.label, lang="zh", limit=3)
    defs_en = _literals(graph, node, SKOS.definition, lang="en", limit=2)
    defs_zh = _literals(graph, node, SKOS.definition, lang="zh", limit=2)
    comments_en = _literals(graph, node, RDFS.comment, lang="en", limit=1)
    comments_zh = _literals(graph, node, RDFS.comment, lang="zh", limit=1)

    # Fallback local name
    local = uri
    if "#" in local:
        local = local.split("#")[-1]
    elif "/" in local:
        local = local.rsplit("/", 1)[-1]

    views: dict = {}

    # English view
    en_label = labels_en[0] if labels_en else local
    en_parts: list[str] = [f"{en_label}."]
    if defs_en:
        en_parts.append(f"{defs_en[0]}")
    elif comments_en:
        en_parts.append(f"{comments_en[0]}")
    elif defs_zh:
        # 没有英文定义时，退回使用中文定义以保留语义
        en_parts.append(f"{defs_zh[0]}")
    elif comments_zh:
        en_parts.append(f"{comments_zh[0]}")

    views["en"] = " ".join(en_parts)

    # Chinese view（仅在有中文信息时构造）
    if labels_zh or defs_zh or comments_zh:
        zh_label = labels_zh[0] if labels_zh else local
        zh_parts: list[str] = [f"{zh_label}。"]
        if defs_zh:
            zh_parts.append(defs_zh[0])
        elif comments_zh:
            zh_parts.append(comments_zh[0])
        elif defs_en:
            zh_parts.append(defs_en[0])
        elif comments_en:
            zh_parts.append(comments_en[0])
        views["zh"] = " ".join(zh_parts)

    return views


def main() -> None:
    base_dir = Path(__file__).resolve().parent.parent
    ontology_dir = base_dir / "data" / "ontology"
    output_path = base_dir / "data" / "train_data.jsonl"

    ttl_files = sorted(ontology_dir.glob("*.ttl"))
    if not ttl_files:
        raise FileNotFoundError(f"No .ttl files found in {ontology_dir}")

    # 1) 将所有 TTL 文件合并到同一个图中，支持跨文件的层级关系
    graph = Graph()
    for ttl in ttl_files:
        graph.parse(ttl, format="turtle")

    # 2) 构建直接子类图：child -> set(parents)
    adjacency: dict = defaultdict(set)

    for child, _, parent in graph.triples((None, RDFS.subClassOf, None)):
        # 跳过匿名节点（如限制表达式），只保留显式命名类之间的层级
        if isinstance(child, BNode) or isinstance(parent, BNode):
            continue
        adjacency[child].add(parent)

    # 3) 计算传递闭包：为每个概念找到所有祖先（直接+间接）
    closure_pairs = set()
    ancestors_by_child: dict = defaultdict(set)

    for start in adjacency.keys():
        seen = set()
        stack = list(adjacency[start])

        while stack:
            anc = stack.pop()
            if anc in seen or anc == start:
                continue
            seen.add(anc)
            closure_pairs.add((start, anc))
            ancestors_by_child[start].add(anc)
            # 继续向上追溯更高层祖先
            stack.extend(adjacency.get(anc, []))

    # 3.1) 统计所有概念节点，并构建 parent -> children 映射（用于兄弟负样本）
    all_nodes = set(adjacency.keys())
    for children in adjacency.values():
        all_nodes.update(children)

    children_by_parent: dict = defaultdict(set)
    for child, parents in adjacency.items():
        for p in parents:
            children_by_parent[p].add(child)

    # 4) 为每个概念构建中英文多视图缓存
    views_cache: dict = {}

    def get_views(node):
        if node not in views_cache:
            views_cache[node] = build_concept_views(graph, node)
        return views_cache[node]

    pairs = []

    for child, parent in sorted(closure_pairs, key=lambda x: (str(x[0]), str(x[1]))):
        child_views = get_views(child)
        parent_views = get_views(parent)

        # 所有视图组合：En-En, Zh-Zh, En-Zh, Zh-En
        lang_pairs = [("en", "en"), ("zh", "zh"), ("en", "zh"), ("zh", "en")]

        for lang_child, lang_parent in lang_pairs:
            if lang_child not in child_views or lang_parent not in parent_views:
                continue

            child_text = child_views[lang_child]
            parent_text = parent_views[lang_parent]

            # 构造困难负样本：优先选择与 child 同语言的 view
            ancestors = ancestors_by_child.get(child, set())

            candidate_negs: set = set()
            # 兄弟：共享至少一个直接父类的其他子类
            for p in adjacency.get(child, set()):
                candidate_negs.update(children_by_parent.get(p, set()))

            candidate_negs.discard(child)
            candidate_negs.difference_update(ancestors)

            # 如果兄弟不足，再从全局补充非祖先 / 非自身
            if len(candidate_negs) < 2:
                global_candidates = all_nodes - ancestors - {child}
                candidate_negs.update(global_candidates)

            max_negs = 2
            neg_nodes = list(candidate_negs)
            if not neg_nodes:
                negative_texts: list[str] = []
            else:
                # 采样并为每个候选选择与 child 同语言优先的文本
                if len(neg_nodes) > max_negs:
                    neg_nodes = random.sample(neg_nodes, max_negs)

                negative_texts = []
                other_lang = "zh" if lang_child == "en" else "en"
                for n in neg_nodes:
                    v = get_views(n)
                    if lang_child in v:
                        negative_texts.append(v[lang_child])
                    elif other_lang in v:
                        negative_texts.append(v[other_lang])

            pairs.append(
                {
                    "child_text": child_text,
                    "parent_text": parent_text,
                    "negative_texts": negative_texts,
                }
            )

    os.makedirs(output_path.parent, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for item in pairs:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"Wrote {len(pairs)} training pairs to {output_path}")


if __name__ == "__main__":
    main()
