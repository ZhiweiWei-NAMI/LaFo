import rdflib
from rdflib import RDF, RDFS, OWL
import json
import os

# 定义命名空间（根据你的ttl文件调整）
AERO = rdflib.Namespace("http://www.example.org/aero#")  # 假设的前缀，请根据ttl实际内容修改
PROV = rdflib.Namespace("http://www.w3.org/ns/prov#")


def load_ontology(file_path: str) -> rdflib.Graph:
    g = rdflib.Graph()
    g.parse(file_path, format="turtle")
    return g


def get_rich_text(g: rdflib.Graph, entity: rdflib.term.Identifier) -> str:
    """构建实体的富文本描述"""
    label = g.value(entity, RDFS.label)
    comment = g.value(entity, RDFS.comment)

    entity_str = str(entity)
    text = f"Concept: {label if label else entity_str.split('#')[-1]}.\n"
    if comment:
        text += f"Definition: {comment}\n"

    # 获取直接父类名称作为上下文补充
    parents = list(g.objects(entity, RDFS.subClassOf))
    parent_labels = []
    for p in parents:
        p_lbl = g.value(p, RDFS.label)
        if p_lbl:
            parent_labels.append(str(p_lbl))

    if parent_labels:
        text += f"Context: Subclass of {', '.join(parent_labels)}."

    return text


def process_data(ttl_path: str, output_path: str) -> None:
    g = load_ontology(ttl_path)
    data_pairs = []

    # 提取所有类
    classes = list(g.subjects(RDF.type, OWL.Class))

    print(f"Found {len(classes)} classes.")

    for cls in classes:
        # 获取子类关系 (Child, subClassOf, Parent)
        # 这里我们训练的是：Child 是否被 Parent 包含
        parents = list(g.objects(cls, RDFS.subClassOf))

        child_text = get_rich_text(g, cls)

        for parent in parents:
            # 排除空白节点
            if isinstance(parent, rdflib.BNode):
                continue

            parent_text = get_rich_text(g, parent)

            data_pairs.append(
                {
                    "child_text": child_text,
                    "parent_text": parent_text,
                    "relation": "subclass_of",
                }
            )

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for item in data_pairs:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"Saved {len(data_pairs)} pairs to {output_path}")


if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ttl_path = os.path.join(base_dir, "data", "aero.ttl")
    output_path = os.path.join(base_dir, "data", "train_data.jsonl")
    process_data(ttl_path, output_path)
