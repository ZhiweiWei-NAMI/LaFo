#!/usr/bin/env python3
"""Merge legacy planning revision results with UniGraph-only increment results."""

import argparse
import copy
import json
import os
from typing import Dict


UNIGRAPH_LABEL = "A* + UniGraph-style NSP (PlanGraph)"


def _load_json(path: str) -> Dict:
    with open(path) as handle:
        return json.load(handle)


def _save_json(path: str, payload: Dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as handle:
        json.dump(payload, handle, indent=2)


def _find_unigraph_heuristic(bucket: Dict) -> Dict:
    if UNIGRAPH_LABEL in bucket:
        return copy.deepcopy(bucket[UNIGRAPH_LABEL])
    available = ", ".join(sorted(bucket))
    raise KeyError(f"Missing {UNIGRAPH_LABEL} in bucket with heuristics: {available}")


def merge_canonical_or_shared(base_data: Dict, unigraph_data: Dict) -> Dict:
    merged = copy.deepcopy(base_data)
    for domain_name, base_bucket in merged["results"].items():
        if domain_name not in unigraph_data["results"]:
            raise KeyError(f"Missing domain {domain_name} in UniGraph increment results")
        uni_bucket = unigraph_data["results"][domain_name]
        base_bucket[UNIGRAPH_LABEL] = _find_unigraph_heuristic(uni_bucket)
    return merged


def merge_online_shift(base_data: Dict, unigraph_data: Dict) -> Dict:
    merged = copy.deepcopy(base_data)
    merged["results"][UNIGRAPH_LABEL] = _find_unigraph_heuristic(unigraph_data["results"])
    return merged


def merge_schema_versioning(base_data: Dict, unigraph_data: Dict) -> Dict:
    merged = copy.deepcopy(base_data)
    for domain_name, base_bucket in merged["results"].items():
        if domain_name not in unigraph_data["results"]:
            raise KeyError(f"Missing domain {domain_name} in UniGraph schema results")
        uni_domain_bucket = unigraph_data["results"][domain_name]
        for version_name, version_bucket in base_bucket["versions"].items():
            if version_name not in uni_domain_bucket["versions"]:
                raise KeyError(f"Missing version {domain_name}/{version_name} in UniGraph schema results")
            uni_version_bucket = uni_domain_bucket["versions"][version_name]["heuristics"]
            version_bucket["heuristics"][UNIGRAPH_LABEL] = _find_unigraph_heuristic(uni_version_bucket)
    return merged


def main() -> int:
    parser = argparse.ArgumentParser(description="Merge revision planning results with UniGraph-only increments")
    parser.add_argument("--canonical-base", required=True)
    parser.add_argument("--canonical-unigraph", required=True)
    parser.add_argument("--shared-base", required=True)
    parser.add_argument("--shared-unigraph", required=True)
    parser.add_argument("--online-hard-base", required=True)
    parser.add_argument("--online-hard-unigraph", required=True)
    parser.add_argument("--online-extreme-base", required=True)
    parser.add_argument("--online-extreme-unigraph", required=True)
    parser.add_argument("--schema-base", required=True)
    parser.add_argument("--schema-unigraph", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    canonical_merged = merge_canonical_or_shared(
        _load_json(args.canonical_base),
        _load_json(args.canonical_unigraph),
    )
    shared_merged = merge_canonical_or_shared(
        _load_json(args.shared_base),
        _load_json(args.shared_unigraph),
    )
    online_hard_merged = merge_online_shift(
        _load_json(args.online_hard_base),
        _load_json(args.online_hard_unigraph),
    )
    online_extreme_merged = merge_online_shift(
        _load_json(args.online_extreme_base),
        _load_json(args.online_extreme_unigraph),
    )
    schema_merged = merge_schema_versioning(
        _load_json(args.schema_base),
        _load_json(args.schema_unigraph),
    )

    _save_json(os.path.join(args.output_dir, "eval_results_canonical.json"), canonical_merged)
    _save_json(os.path.join(args.output_dir, "shared_eval.json"), shared_merged)
    _save_json(os.path.join(args.output_dir, "online_shift_uav_hard.json"), online_hard_merged)
    _save_json(os.path.join(args.output_dir, "online_shift_uav_extreme.json"), online_extreme_merged)
    _save_json(os.path.join(args.output_dir, "schema_versioning_eval.json"), schema_merged)
    print(f"Saved merged UniGraph revision results to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
