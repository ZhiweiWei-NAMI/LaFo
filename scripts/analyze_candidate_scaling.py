#!/usr/bin/env python3
"""Analyze NSP candidate scaling on validation traces and UAV planning tasks."""

import argparse
import json
import math
import os
import random
import sys
from statistics import mean, median
from typing import Dict, Iterable, List, Optional, Sequence

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pyperplan.pddl.parser import Parser

from pretrain.datasets.curriculum_dataset import literals_to_state_graph
from pretrain.graph_build.pyg_builder import PygGraphBuilder
from pretrain.planning.heuristics import build_state_graph_from_pddl_literals
from scripts.eval_planning import DOMAINS, generate_problems_if_needed
from scripts.planning_experiment_utils import resolve_problem_files


DEFAULT_PLANNING_DOMAINS = [
    "uav_hard",
    "uav_extreme",
    "uav_large",
    "uav_easy_shared",
    "uav_medium_shared",
    "uav_hard_shared",
    "uav_extreme_shared",
    "uav_large_shared",
]


def _percentile(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    sorted_values = sorted(values)
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    idx = (len(sorted_values) - 1) * q
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return float(sorted_values[lo])
    weight = idx - lo
    return float(sorted_values[lo] * (1.0 - weight) + sorted_values[hi] * weight)


def _summarize_rows(rows: Iterable[Dict[str, object]], fields: Sequence[str]) -> Dict[str, Dict[str, float]]:
    rows = list(rows)
    summary: Dict[str, Dict[str, float]] = {}
    for field in fields:
        values = [float(row[field]) for row in rows if row.get(field) is not None]
        summary[field] = {
            "count": len(values),
            "mean": mean(values) if values else 0.0,
            "median": median(values) if values else 0.0,
            "p90": _percentile(values, 0.90),
            "p95": _percentile(values, 0.95),
        }
    return summary


def _load_val_samples(data_path: str, val_ratio: float, seed: int, domains: Optional[Sequence[str]]) -> List[Dict[str, object]]:
    if os.path.isdir(data_path):
        data_path = os.path.join(data_path, "all_samples.jsonl")
    with open(data_path, "r") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    rng = random.Random(seed)
    rng.shuffle(rows)
    val_size = int(len(rows) * val_ratio)
    subset = rows[:val_size]
    if domains:
        allowed = set(domains)
        subset = [row for row in subset if row.get("domain") in allowed]
    return subset


def collect_nsp_val_rows(data_path: str, val_ratio: float, seed: int, domains: Optional[Sequence[str]]) -> List[Dict[str, object]]:
    builder = PygGraphBuilder(mask_ratio=0.0, neg_sample_ratio=1.0, seed=seed)
    rows: List[Dict[str, object]] = []
    for sample in _load_val_samples(data_path, val_ratio=val_ratio, seed=seed, domains=domains):
        domain_name = sample.get("domain", "unknown")
        sample_id = sample.get("sample_id", "unknown")
        for transition in sample.get("transitions", []):
            state_graph = literals_to_state_graph(transition.get("state_literals", []))
            next_graph = literals_to_state_graph(transition.get("next_state_literals", []))
            stats = builder.get_candidate_statistics(state_graph, next_graph)
            rows.append(
                {
                    "source": "nsp_val",
                    "domain": domain_name,
                    "sample_id": sample_id,
                    "step_idx": int(transition.get("step_idx", 0)),
                    **stats,
                }
            )
    return rows


def _problem_graphs(domain_file: str, problem_file: str):
    parser = Parser(domain_file, problem_file)
    domain = parser.parse_domain()
    problem = parser.parse_problem(domain)
    object_types = {
        name: getattr(obj_type, "name", str(obj_type))
        for name, obj_type in problem.objects.items()
    }
    init_state = [str(item) for item in problem.initial_state]
    goal_state = [str(item) for item in problem.goal]
    return (
        build_state_graph_from_pddl_literals(init_state, object_types),
        build_state_graph_from_pddl_literals(goal_state, object_types),
    )


def collect_planning_rows(domains: Sequence[str], n_problems: int, seed: int) -> List[Dict[str, object]]:
    builder = PygGraphBuilder(mask_ratio=0.0, neg_sample_ratio=1.0, seed=seed)
    rows: List[Dict[str, object]] = []
    for domain_name in domains:
        if domain_name not in DOMAINS:
            raise ValueError(f"Unknown planning domain: {domain_name}")
        generate_problems_if_needed(domain_name, n_problems=n_problems, seed=seed)
        config = DOMAINS[domain_name]
        for problem_file in resolve_problem_files(config["problems_dir"], n_problems=n_problems):
            state_graph, goal_graph = _problem_graphs(config["domain_file"], problem_file)
            stats = builder.get_candidate_statistics(state_graph, goal_graph)
            rows.append(
                {
                    "source": "planning",
                    "domain": domain_name,
                    "problem": os.path.basename(problem_file),
                    **stats,
                }
            )
    return rows


def _summarize_by_domain(rows: List[Dict[str, object]], fields: Sequence[str]) -> Dict[str, Dict[str, Dict[str, float]]]:
    out: Dict[str, Dict[str, Dict[str, float]]] = {}
    domains = sorted({str(row["domain"]) for row in rows})
    for domain_name in domains:
        out[domain_name] = _summarize_rows([row for row in rows if row["domain"] == domain_name], fields)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze candidate scaling statistics")
    parser.add_argument("--data-path", type=str, default="data/trace_pretrain")
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--nsp-domains",
        type=str,
        default="",
        help="Optional comma-separated pretrain domains to include; empty means all val domains",
    )
    parser.add_argument(
        "--planning-domains",
        type=str,
        default=",".join(DEFAULT_PLANNING_DOMAINS),
        help="Comma-separated UAV planning domains",
    )
    parser.add_argument("--n-planning-problems", type=int, default=20)
    parser.add_argument(
        "--output",
        type=str,
        default="results/eval/candidate_scaling_summary.json",
        help="Output JSON path",
    )
    args = parser.parse_args()

    nsp_domains = [item.strip() for item in args.nsp_domains.split(",") if item.strip()] or None
    planning_domains = [item.strip() for item in args.planning_domains.split(",") if item.strip()]
    fields = [
        "object_count",
        "num_positive",
        "num_negative",
        "num_train_candidates",
        "num_infer_candidates",
    ]

    nsp_rows = collect_nsp_val_rows(args.data_path, val_ratio=args.val_ratio, seed=args.seed, domains=nsp_domains)
    planning_rows = collect_planning_rows(planning_domains, n_problems=args.n_planning_problems, seed=args.seed)

    results = {
        "config": {
            "data_path": args.data_path,
            "val_ratio": args.val_ratio,
            "seed": args.seed,
            "nsp_domains": nsp_domains,
            "planning_domains": planning_domains,
            "n_planning_problems": args.n_planning_problems,
        },
        "nsp_val_split": {
            "summary": _summarize_rows(nsp_rows, fields),
            "per_domain": _summarize_by_domain(nsp_rows, fields),
            "rows": nsp_rows,
        },
        "planning_tasks": {
            "summary": _summarize_rows(planning_rows, fields),
            "per_domain": _summarize_by_domain(planning_rows, fields),
            "rows": planning_rows,
        },
    }

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w") as handle:
        json.dump(results, handle, indent=2)
    print(f"Saved candidate scaling summary to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
