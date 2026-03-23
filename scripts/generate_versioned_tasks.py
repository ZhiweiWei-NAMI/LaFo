#!/usr/bin/env python3
"""Prepare manifests for schema-version zero-shot transfer experiments."""

import argparse
import json
import os
import sys
from typing import Dict, List

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.eval_planning import DOMAINS, _format_problem_profile, generate_problems_if_needed
from scripts.planning_experiment_utils import resolve_problem_files


DEFAULT_DOMAINS = ["uav_hard", "uav_extreme"]
BASE_DOMAIN_FILE = "data_gen/domains/uav_lowalt/domain.pddl"
VERSIONED_DOMAIN_FILE = "data_gen/domains/uav_lowalt/domain_v2.pddl"


def build_manifest(domains: List[str], n_problems: int, seed: int) -> Dict[str, object]:
    manifest = {
        "domains": {},
        "base_domain_file": BASE_DOMAIN_FILE,
        "versioned_domain_file": VERSIONED_DOMAIN_FILE,
        "n_problems": n_problems,
        "seed": seed,
    }
    for domain_name in domains:
        if domain_name not in DOMAINS:
            raise ValueError(f"Unknown domain: {domain_name}")
        generate_problems_if_needed(domain_name, n_problems=n_problems, seed=seed)
        problems = resolve_problem_files(DOMAINS[domain_name]["problems_dir"], n_problems=n_problems)
        description = _format_problem_profile(domain_name, problems[0]) if problems else DOMAINS[domain_name]["description"]
        manifest["domains"][domain_name] = {
            "description": description,
            "problems_dir": DOMAINS[domain_name]["problems_dir"],
            "problem_files": problems,
        }
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare schema-versioning task manifests")
    parser.add_argument("--domains", type=str, default=",".join(DEFAULT_DOMAINS))
    parser.add_argument("--n-problems", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output",
        type=str,
        default="results/planning/schema_versioning_manifest.json",
        help="Output manifest JSON",
    )
    args = parser.parse_args()

    domains = [item.strip() for item in args.domains.split(",") if item.strip()]
    manifest = build_manifest(domains, n_problems=args.n_problems, seed=args.seed)

    output_path = args.output
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w") as handle:
        json.dump(manifest, handle, indent=2)
    print(f"Saved schema-versioning manifest to {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
