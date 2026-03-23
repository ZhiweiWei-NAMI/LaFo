#!/usr/bin/env python3
"""Merge highest-regime partial reruns back into full planning result files."""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
from typing import Dict, List

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.planning_eval_config import attach_partial_rerun_metadata


def _load_json(path: str) -> Dict:
    with open(path) as handle:
        return json.load(handle)


def _save_json(path: str, payload: Dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as handle:
        json.dump(payload, handle, indent=2)


def _domains_from_payload(payload: Dict) -> List[str]:
    if "results" in payload and isinstance(payload["results"], dict):
        return [str(name) for name in payload["results"].keys()]
    config = payload.get("config", {})
    if "domains" in config and isinstance(config["domains"], list):
        return [str(name) for name in config["domains"]]
    if "domain" in config:
        return [str(config["domain"])]
    return []


def merge_domain_buckets(base_data: Dict, partial_data: Dict, metadata_tag: str) -> Dict:
    if "results" not in base_data or "results" not in partial_data:
        raise KeyError("Both inputs must contain a top-level 'results' object")
    merged = copy.deepcopy(base_data)
    for domain_name, bucket in partial_data["results"].items():
        merged["results"][domain_name] = copy.deepcopy(bucket)
    merged["config"] = attach_partial_rerun_metadata(
        merged.get("config", {}),
        metadata_tag,
        partial_data.get("config", {}),
        domains=_domains_from_payload(partial_data),
    )
    return merged


def replace_output(base_data: Dict, partial_data: Dict, metadata_tag: str) -> Dict:
    merged = copy.deepcopy(partial_data)
    merged["config"] = attach_partial_rerun_metadata(
        merged.get("config", {}),
        metadata_tag,
        partial_data.get("config", {}),
        domains=_domains_from_payload(partial_data),
    )
    if base_data.get("config", {}).get("partial_reruns"):
        existing = copy.deepcopy(base_data["config"]["partial_reruns"])
        current = copy.deepcopy(merged["config"].get("partial_reruns", {}))
        existing.update(current)
        merged["config"]["partial_reruns"] = existing
    return merged


def main() -> int:
    parser = argparse.ArgumentParser(description="Merge partial planning reruns into full result JSONs")
    parser.add_argument("--mode", choices=["domain-buckets", "replace"], default="domain-buckets")
    parser.add_argument("--base", required=True, help="Existing full result JSON")
    parser.add_argument("--partial", required=True, help="Partial rerun JSON")
    parser.add_argument("--output", required=True, help="Merged output JSON")
    parser.add_argument(
        "--metadata-tag",
        default="fair_highest_regime",
        help="Tag stored under config.partial_reruns for traceability",
    )
    args = parser.parse_args()

    base_data = _load_json(args.base)
    partial_data = _load_json(args.partial)

    if args.mode == "domain-buckets":
        merged = merge_domain_buckets(base_data, partial_data, args.metadata_tag)
    else:
        merged = replace_output(base_data, partial_data, args.metadata_tag)

    _save_json(args.output, merged)
    print(f"Saved merged planning results to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
