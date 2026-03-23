#!/usr/bin/env python3
"""Evaluate schema-version zero-shot transfer on UAV planning problems."""

import argparse
import json
import os
import sys
from typing import Dict, List

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.eval_planning import DOMAINS, _format_problem_profile, generate_problems_if_needed
from scripts.planning_eval_config import apply_budget_preset_to_args
from scripts.planning_experiment_utils import (
    add_shared_planning_args,
    aggregate_runs,
    build_heuristics,
    resolve_problem_files,
    run_planner,
)


ALLOWED_DOMAINS = ["uav_hard", "uav_extreme"]
BASE_DOMAIN_FILE = "data_gen/domains/uav_lowalt/domain.pddl"
VERSIONED_DOMAIN_FILE = "data_gen/domains/uav_lowalt/domain_v2.pddl"


def evaluate_problem_set(domain_file: str, problem_files: List[str], heuristic, timeout: float) -> Dict[str, object]:
    details = []
    for problem_file in problem_files:
        details.append(run_planner(domain_file, problem_file, heuristic, timeout=timeout))
    summary = aggregate_runs(details)
    summary["details"] = details
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate schema-version zero-shot transfer")
    parser.add_argument("--domains", type=str, default=",".join(ALLOWED_DOMAINS))
    parser.add_argument("--n-problems", type=int, default=20)
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument(
        "--output",
        type=str,
        default="results/planning/schema_versioning_eval.json",
        help="Output JSON path",
    )
    add_shared_planning_args(parser)
    args = parser.parse_args()
    apply_budget_preset_to_args(args)

    domains = [item.strip() for item in args.domains.split(",") if item.strip()]
    unknown = sorted(set(domains) - set(ALLOWED_DOMAINS))
    if unknown:
        raise ValueError(f"Unsupported domains: {', '.join(unknown)}")

    heuristics = build_heuristics(
        args,
        allowed=["goalcount", "gpt2_nsp_pg", "strips_hgn_pg", "unigraph_style_nsp_pg", "plangfm"],
    )

    results: Dict[str, object] = {
        "config": {
            "domains": domains,
            "n_problems": args.n_problems,
            "budget_preset": args.budget_preset,
            "timeout": args.timeout,
            "prepare_timeout": args.prepare_timeout,
            "plan_graph_timeout": args.plan_graph_timeout,
            "trajectory_timeout": args.trajectory_timeout,
            "experiment": "schema-version zero-shot transfer",
            "heuristics": list(heuristics.keys()),
        },
        "results": {},
    }

    for domain_name in domains:
        generate_problems_if_needed(domain_name, n_problems=args.n_problems, seed=args.seed)
        problem_files = resolve_problem_files(DOMAINS[domain_name]["problems_dir"], n_problems=args.n_problems)
        description = _format_problem_profile(domain_name, problem_files[0]) if problem_files else DOMAINS[domain_name]["description"]
        results["results"][domain_name] = {
            "description": description,
            "versions": {},
        }
        for version_name, domain_file in [("v1", BASE_DOMAIN_FILE), ("v2", VERSIONED_DOMAIN_FILE)]:
            version_bucket: Dict[str, object] = {}
            for heuristic_name, heuristic in heuristics.items():
                print(f"[{domain_name}][{version_name}] {heuristic_name}")
                summary = evaluate_problem_set(domain_file, problem_files, heuristic, timeout=args.timeout)
                version_bucket[heuristic_name] = summary
                print(
                    f"  success={summary['total_successes']}/{summary['n_problems']} "
                    f"avg_nodes={summary['avg_nodes_expanded']:.1f} avg_time={summary['avg_search_time']:.3f}s"
                )
            results["results"][domain_name]["versions"][version_name] = {
                "domain_file": domain_file,
                "heuristics": version_bucket,
            }

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w") as handle:
        json.dump(results, handle, indent=2)
    print(f"Saved schema-versioning results to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
