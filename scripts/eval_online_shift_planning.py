#!/usr/bin/env python3
"""Evaluate online weather-shift replanning on UAV domains."""

import argparse
import json
import math
import os
import random
import re
import sys
import tempfile
from typing import Dict, List, Optional, Sequence, Set, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pretrain.planning.planner import GraphGuidedPlanner
from scripts.eval_planning import DOMAINS, generate_problems_if_needed
from scripts.planning_eval_config import apply_budget_preset_to_args
from scripts.planning_experiment_utils import (
    add_shared_planning_args,
    aggregate_runs,
    build_heuristics,
    resolve_problem_files,
)


ALLOWED_DOMAINS = ["uav_hard", "uav_extreme"]
ALLOWED_HEURISTICS = ["goalcount", "gpt2_nsp_pg", "strips_hgn_pg", "unigraph_style_nsp_pg", "plangfm"]
FLYABLE_WEATHER = {"clear", "cloudy"}
BAD_WEATHER = ["rainy", "stormy"]
GOOD_WEATHER = ["clear", "cloudy"]


def _split_literal(literal: str) -> Tuple[str, List[str]]:
    text = literal.strip()
    if text.startswith("(") and text.endswith(")"):
        text = text[1:-1].strip()
    parts = text.split()
    if not parts:
        return "", []
    return parts[0], parts[1:]


def _parse_problem_template(problem_file: str) -> Dict[str, object]:
    text = open(problem_file).read()
    problem_match = re.search(r"\(define\s+\(problem\s+([^\)]+)\)", text)
    init_match = re.search(r"\(:init\s*(.*?)\)\s*\(:goal", text, flags=re.DOTALL)
    objects_match = re.search(r"\(:objects\s*(.*?)\)\s*\(:init", text, flags=re.DOTALL)
    goal_match = re.search(r"\(:goal\s*\(and\s*(.*?)\)\s*\)\s*\)\s*$", text, flags=re.DOTALL)
    if not problem_match or not init_match or not objects_match or not goal_match:
        raise RuntimeError(f"Failed to parse problem template: {problem_file}")
    return {
        "problem_name": problem_match.group(1).strip(),
        "objects_block": objects_match.group(1).strip(),
        "init_literals": re.findall(r"\([^\)]+\)", init_match.group(1)),
        "goal_literals": re.findall(r"\([^\)]+\)", goal_match.group(1)),
    }


def _apply_action_sequence(task, init_state: Set[str], actions: Sequence[str]) -> Set[str]:
    operator_map = {op.name: op for op in task.operators}
    state = set(init_state)
    for action in actions:
        op = operator_map.get(action)
        if op is None:
            raise KeyError(f"Unknown grounded action in plan: {action}")
        preconditions = {str(item) for item in op.preconditions}
        if not preconditions.issubset(state):
            raise RuntimeError(f"Action preconditions not satisfied during replay: {action}")
        add_effects = {str(item) for item in op.add_effects}
        del_effects = {str(item) for item in op.del_effects}
        state = (state - del_effects) | add_effects
    return state


def _extract_state_structures(state: Set[str]) -> Dict[str, object]:
    adjacency: Dict[str, List[str]] = {}
    weather_map: Dict[str, str] = {}
    uav_pos: Dict[str, str] = {}
    pkg_at: Dict[str, str] = {}
    pkg_dest: Dict[str, str] = {}
    carrying: Dict[str, str] = {}
    delivered: Set[str] = set()

    for literal in state:
        pred, args = _split_literal(literal)
        if pred == "connected" and len(args) == 2:
            adjacency.setdefault(args[0], []).append(args[1])
        elif pred == "weather_at" and len(args) == 2:
            weather_map[args[0]] = args[1]
        elif pred == "at" and len(args) == 2 and args[0].startswith("uav"):
            uav_pos[args[0]] = args[1]
        elif pred == "pkg_at" and len(args) == 2:
            pkg_at[args[0]] = args[1]
        elif pred == "pkg_destination" and len(args) == 2:
            pkg_dest[args[0]] = args[1]
        elif pred == "carrying" and len(args) == 2:
            carrying[args[1]] = args[0]
        elif pred == "pkg_delivered" and len(args) == 1:
            delivered.add(args[0])

    return {
        "adjacency": adjacency,
        "weather_map": weather_map,
        "uav_pos": uav_pos,
        "pkg_at": pkg_at,
        "pkg_dest": pkg_dest,
        "carrying": carrying,
        "delivered": delivered,
    }


def _path_exists(start: str, end: str, weather_map: Dict[str, str], adjacency: Dict[str, List[str]]) -> bool:
    if weather_map.get(start) not in FLYABLE_WEATHER or weather_map.get(end) not in FLYABLE_WEATHER:
        return False
    queue = [start]
    visited = {start}
    while queue:
        curr = queue.pop(0)
        if curr == end:
            return True
        for nxt in adjacency.get(curr, []):
            if nxt not in visited and weather_map.get(nxt) in FLYABLE_WEATHER:
                visited.add(nxt)
                queue.append(nxt)
    return False


def _remaining_problem_is_connected(state: Set[str], weather_map: Dict[str, str], adjacency: Dict[str, List[str]]) -> bool:
    info = _extract_state_structures(state)
    uav_pos = info["uav_pos"]
    pkg_at = info["pkg_at"]
    pkg_dest = info["pkg_dest"]
    carrying = info["carrying"]
    delivered = info["delivered"]

    for pkg, dest in pkg_dest.items():
        if pkg in delivered:
            continue
        if pkg in carrying:
            carrier = carrying[pkg]
            start = uav_pos.get(carrier)
            if not start or not _path_exists(start, dest, weather_map, adjacency):
                return False
            continue
        pkg_loc = pkg_at.get(pkg)
        if not pkg_loc:
            return False
        reachable = any(
            _path_exists(uav_loc, pkg_loc, weather_map, adjacency)
            and _path_exists(pkg_loc, dest, weather_map, adjacency)
            for uav_loc in uav_pos.values()
        )
        if not reachable:
            return False
    return True


def _replace_weather_literal(state: Set[str], loc: str, new_weather: str) -> Set[str]:
    out = set()
    replaced = False
    for literal in state:
        pred, args = _split_literal(literal)
        if pred == "weather_at" and len(args) == 2 and args[0] == loc:
            out.add(f"(weather_at {loc} {new_weather})")
            replaced = True
        else:
            out.add(literal)
    if not replaced:
        out.add(f"(weather_at {loc} {new_weather})")
    return out


def _sample_shifted_state(
    base_state: Set[str],
    shift_ratio: float,
    shift_seed: int,
    max_attempts: int = 64,
) -> Tuple[Set[str], Dict[str, object]]:
    rng = random.Random(shift_seed)
    info = _extract_state_structures(base_state)
    weather_map = dict(info["weather_map"])
    adjacency = info["adjacency"]
    blocked = set(info["uav_pos"].values())
    locations = [loc for loc in sorted(weather_map) if loc not in blocked]
    if not locations:
        raise RuntimeError("No eligible locations available for weather shift")

    shift_k = max(1, int(math.ceil(len(locations) * shift_ratio)))
    shift_k = min(shift_k, len(locations))

    for _ in range(max_attempts):
        shift_type = rng.choice(["degrade", "improve", "mixed"])
        candidate_state = set(base_state)
        candidate_weather = dict(weather_map)
        if shift_type == "degrade":
            flip_pool = [loc for loc in locations if candidate_weather[loc] in FLYABLE_WEATHER]
        elif shift_type == "improve":
            flip_pool = [loc for loc in locations if candidate_weather[loc] not in FLYABLE_WEATHER]
        else:
            flip_pool = list(locations)
        if not flip_pool:
            continue
        chosen = rng.sample(flip_pool, min(shift_k, len(flip_pool)))
        changed = []
        for loc in chosen:
            old_weather = candidate_weather[loc]
            if shift_type == "degrade":
                new_weather = rng.choice(BAD_WEATHER)
            elif shift_type == "improve":
                new_weather = rng.choice(GOOD_WEATHER)
            else:
                weather_pool = BAD_WEATHER if old_weather in FLYABLE_WEATHER else GOOD_WEATHER
                new_weather = rng.choice(weather_pool)
            if new_weather == old_weather:
                continue
            candidate_weather[loc] = new_weather
            candidate_state = _replace_weather_literal(candidate_state, loc, new_weather)
            changed.append({"location": loc, "from": old_weather, "to": new_weather})
        if not changed:
            continue
        if _remaining_problem_is_connected(candidate_state, candidate_weather, adjacency):
            return candidate_state, {
                "shift_type": shift_type,
                "changed_locations": changed,
            }

    raise RuntimeError("Failed to sample a solvable online weather shift")


def _write_problem(
    output_path: str,
    domain_name: str,
    template: Dict[str, object],
    init_state: Set[str],
) -> None:
    goal_literals = template["goal_literals"]
    lines = [
        f"(define (problem {template['problem_name']}-shifted)",
        f"  (:domain {domain_name})",
        "",
        "  (:objects",
    ]
    for raw_line in str(template["objects_block"]).splitlines():
        lines.append(f"    {raw_line.strip()}")
    lines.extend([
        "  )",
        "",
        "  (:init",
    ])
    for literal in sorted(init_state):
        lines.append(f"    {literal}")
    lines.extend([
        "  )",
        "",
        "  (:goal (and",
    ])
    for literal in goal_literals:
        lines.append(f"    {literal}")
    lines.extend([
        "  ))",
        ")",
    ])
    with open(output_path, "w") as handle:
        handle.write("\n".join(lines))


def _run_replanning_trial(
    heuristic,
    domain_key: str,
    problem_file: str,
    timeout: float,
    shift_ratio: float,
    shift_seed: int,
) -> Dict[str, object]:
    domain_file = DOMAINS[domain_key]["domain_file"]
    problem_template = _parse_problem_template(problem_file)
    domain_name = "uav-lowalt"

    base_planner = GraphGuidedPlanner(heuristic=heuristic, timeout=timeout, max_nodes=50000)
    base_result = base_planner.solve(domain_file, problem_file)
    record: Dict[str, object] = {
        "problem": os.path.basename(problem_file),
        "base_success": bool(base_result.success),
        "base_nodes": int(base_result.nodes_expanded),
        "base_plan_length": int(base_result.plan_length),
        "replan_success": False,
        "replan_nodes": 0,
        "replan_latency": 0.0,
        "cost_inflation": None,
        "shift_type": None,
        "changed_locations": [],
        "prefix_steps": 0,
        "error": base_result.error,
    }
    if not base_result.success:
        return record

    prefix_steps = int(math.ceil(base_result.plan_length * 0.3))
    current_state = _apply_action_sequence(base_planner._task, base_planner.get_initial_state(), base_result.plan[:prefix_steps])
    static_literals = set(problem_template["init_literals"]) - set(base_planner.get_initial_state())
    full_current_state = current_state | static_literals
    shifted_state, shift_meta = _sample_shifted_state(full_current_state, shift_ratio=shift_ratio, shift_seed=shift_seed)
    record["prefix_steps"] = prefix_steps
    record["shift_type"] = shift_meta["shift_type"]
    record["changed_locations"] = shift_meta["changed_locations"]

    with tempfile.TemporaryDirectory(prefix="online_shift_") as tmpdir:
        shifted_problem_file = os.path.join(tmpdir, os.path.basename(problem_file))
        _write_problem(shifted_problem_file, domain_name, problem_template, shifted_state)
        replan_planner = GraphGuidedPlanner(heuristic=heuristic, timeout=timeout, max_nodes=50000)
        replan_result = replan_planner.solve(domain_file, shifted_problem_file)

    record["replan_success"] = bool(replan_result.success)
    record["replan_nodes"] = int(replan_result.nodes_expanded)
    record["replan_latency"] = float(replan_result.search_time)
    record["replan_plan_length"] = int(replan_result.plan_length)
    record["error"] = replan_result.error if not replan_result.success else None
    if replan_result.success and base_result.plan_length > 0:
        record["cost_inflation"] = float((prefix_steps + replan_result.plan_length) / base_result.plan_length)
    return record


def _aggregate_trials(rows: List[Dict[str, object]]) -> Dict[str, float]:
    base_summary = aggregate_runs(
        {
            "success": row["base_success"],
            "nodes_expanded": row["base_nodes"],
            "search_time": 0.0,
            "plan_length": row["base_plan_length"],
        }
        for row in rows
    )
    replan_rows = [
        {
            "success": row["replan_success"],
            "nodes_expanded": row["replan_nodes"],
            "search_time": row["replan_latency"],
            "plan_length": row.get("replan_plan_length", 0),
        }
        for row in rows
        if row["base_success"]
    ]
    replan_summary = aggregate_runs(replan_rows) if replan_rows else {
        "n_problems": 0,
        "total_successes": 0,
        "success_rate": 0.0,
        "avg_nodes_expanded": 0.0,
        "avg_search_time": 0.0,
        "avg_plan_length": 0.0,
    }
    cost_values = [row["cost_inflation"] for row in rows if row["cost_inflation"] is not None]
    return {
        "base_success_rate": base_summary["success_rate"],
        "replan_success_rate": replan_summary["success_rate"],
        "avg_base_nodes": base_summary["avg_nodes_expanded"],
        "avg_replan_nodes": replan_summary["avg_nodes_expanded"],
        "avg_replan_latency": replan_summary["avg_search_time"],
        "avg_cost_inflation": sum(cost_values) / len(cost_values) if cost_values else 0.0,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate online weather-shift replanning")
    parser.add_argument("--domain", type=str, default="uav_hard", choices=ALLOWED_DOMAINS)
    parser.add_argument("--problem-file", type=str, default=None, help="Optional single problem file override")
    parser.add_argument("--n-problems", type=int, default=20)
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument("--shift-ratio", type=float, default=0.2)
    parser.add_argument("--shift-seed", type=int, default=123)
    parser.add_argument(
        "--output",
        type=str,
        default="results/planning/online_shift_eval.json",
        help="Output JSON path",
    )
    add_shared_planning_args(parser)
    args = parser.parse_args()
    apply_budget_preset_to_args(args)

    heuristics = build_heuristics(args, allowed=ALLOWED_HEURISTICS)

    if args.problem_file:
        problem_files = [args.problem_file]
    else:
        generate_problems_if_needed(args.domain, n_problems=args.n_problems, seed=args.seed)
        problem_files = resolve_problem_files(DOMAINS[args.domain]["problems_dir"], n_problems=args.n_problems)

    results: Dict[str, object] = {
        "config": {
            "domain": args.domain,
            "n_problems": len(problem_files),
            "budget_preset": args.budget_preset,
            "timeout": args.timeout,
            "prepare_timeout": args.prepare_timeout,
            "plan_graph_timeout": args.plan_graph_timeout,
            "trajectory_timeout": args.trajectory_timeout,
            "shift_ratio": args.shift_ratio,
            "shift_seed": args.shift_seed,
            "heuristics": list(heuristics.keys()),
        },
        "results": {},
    }

    for heuristic_name, heuristic in heuristics.items():
        print(f"[{args.domain}] {heuristic_name}")
        rows = []
        for idx, problem_file in enumerate(problem_files):
            row = _run_replanning_trial(
                heuristic=heuristic,
                domain_key=args.domain,
                problem_file=problem_file,
                timeout=args.timeout,
                shift_ratio=args.shift_ratio,
                shift_seed=args.shift_seed + idx,
            )
            rows.append(row)
            print(
                f"  [{idx + 1}/{len(problem_files)}] base={int(row['base_success'])} "
                f"replan={int(row['replan_success'])} shift={row['shift_type']}"
            )
        results["results"][heuristic_name] = {
            "summary": _aggregate_trials(rows),
            "details": rows,
        }

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w") as handle:
        json.dump(results, handle, indent=2)
    print(f"Saved online-shift replanning results to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
