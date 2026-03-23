import hashlib
import re
from pathlib import Path
from typing import Dict, List, Any


def domain_info(domain_path: str) -> Dict[str, Any]:
    p = Path(domain_path)
    text = p.read_text(encoding="utf-8")
    h = hashlib.sha256(text.encode("utf-8")).hexdigest()
    actions = re.findall(r"\(\:action\s+([\w-]+)", text)
    # naive predicate extraction inside (:predicates ...)
    preds: List[str] = []
    for m in re.finditer(r"\(\:predicates([\s\S]*?)\)", text, re.MULTILINE):
        block = m.group(1)
        names = re.findall(r"\(([\w-]+)\b", block)
        preds.extend([n for n in names if n not in preds])
    return {"path": str(p), "sha256": h, "actions": actions, "predicates": preds}
