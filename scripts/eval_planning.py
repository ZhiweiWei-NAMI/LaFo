#!/usr/bin/env python3
"""
Planning Evaluation Script for PlanGFM.

Evaluates planning performance on downstream tasks:
- UAV Low-Altitude (zero-shot, new domain)
- Airport (zero-shot, unseen in training)
- Logistics (seen in training)

Comparisons:
- BFS (Blind, h=0)
- A* + Goal Count
- A* + STRIPS (hFF/hMax/hAdd/LM-Cut)
- A* + PlanGFM Prediction (base)
- A* + PlanGFM Prediction (base_bge)
- NSP baselines used for loss eval (Random/Frequency/GNN/STRIPS-HGN/GPT2/UniGraph-style)

Usage:
    python scripts/eval_planning.py \
      --checkpoint results/scaling/ckpts/scale_base/final-step-0030000.pt \
      --base-bge-checkpoint results/ablations/ckpts/ablation_base_bge/final-step-0030000.pt \
      --schema-cache pretrain/cache/schema_embeddings_BAAI_bge-m3+output_lora_planning_shared.pt \
      --output results/planning/eval_results.json \
      --device cuda:0

    python scripts/eval_planning.py \
      --checkpoint results/scaling/ckpts/scale_base/final-step-0030000.pt \
      --gpt2-nsp-checkpoint results/gpt2_planner/final.pt \
      --strips-hgn-checkpoint results/strips_hgn/final.pt \
      --unigraph-style-nsp-checkpoint results/unigraph_style_nsp/final.pt \
      --schema-cache pretrain/cache/schema_embeddings_BAAI_bge-m3+output_lora_planning_shared.pt \
      --domains uav_easy_shared,uav_medium_shared,uav_hard_shared,uav_extreme_shared,uav_large_shared \
      --heuristics goalcount,gpt2_nsp_pg,strips_hgn_pg,unigraph_style_nsp_pg,plangfm \
      --plangfm-scoring-mode mixed \
      --n-problems 20 \
      --timeout 60 \
      --output results/planning/shared_eval.json \
      --device cuda:0
"""
import argparse
import json
import os
import re
import shutil
import sys
import time
from collections import defaultdict
from typing import Any, Dict, List, Optional

import torch

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pretrain.planning.planner import GraphGuidedPlanner, PlanningResult
from pretrain.planning.heuristics import (
    BlindHeuristic,
    GoalCountHeuristic,
    PlanGFMHeuristic,
    PlanGraphNSPHeuristic,
    StripsHeuristic,
    RandomNSPHeuristic,
    FrequencyNSPHeuristic,
    NSPModelHeuristic,
)
from scripts.checkpoint_utils import resolve_checkpoint
from scripts.planning_eval_config import (
    add_budget_preset_arg,
    apply_budget_preset_to_args,
)


DEFAULT_PLANGFM_CHECKPOINT = "results/scaling/ckpts/scale_base/final-step-0030000.pt"
DEFAULT_PLANGFM_CHECKPOINT_LEGACY = ["results/scaling/ckpts/scale_base/step-0028000.pt"]
DEFAULT_BASE_BGE_CHECKPOINT = "results/ablations/ckpts/ablation_base_bge/final-step-0030000.pt"
DEFAULT_BASE_BGE_CHECKPOINT_LEGACY = ["results/ablations/ckpts/ablation_base_bge/step-0030000.pt"]
DEFAULT_GPT2_CHECKPOINT = "results/gpt2_planner/final.pt"
DEFAULT_GPT2_CHECKPOINT_LEGACY = ["results/gpt2_planner/gpt2_planner.pt"]
DEFAULT_GNN_CHECKPOINT = "results/gnn_baseline/final.pt"
DEFAULT_GNN_CHECKPOINT_LEGACY = [
    "results/gnn_baseline/gnn_baseline.pt",
    "results/fair_baselines/gnn_baseline/gnn_baseline.pt",
]
DEFAULT_STRIPS_HGN_CHECKPOINT = "results/strips_hgn/final.pt"
DEFAULT_STRIPS_HGN_CHECKPOINT_LEGACY = ["results/strips_hgn/strips_hgn_nsp.pt"]
DEFAULT_UNIGRAPH_STYLE_CHECKPOINT = "results/unigraph_style_nsp/final.pt"
DEFAULT_UNIGRAPH_STYLE_CHECKPOINT_LEGACY = ["results/unigraph_style_nsp/unigraph_style_nsp.pt"]


# Domain configurations
DOMAINS = {
    'uav_easy': {
        'domain_file': 'data_gen/domains/uav_lowalt/domain.pddl',
        'problems_dir': 'data/planning_tasks/uav_easy',
        'type': 'zero-shot',
        'group': 'uav_base',
        'description': 'UAV Easy',
        'difficulty': 'easy',
    },
    'uav_medium': {
        'domain_file': 'data_gen/domains/uav_lowalt/domain.pddl',
        'problems_dir': 'data/planning_tasks/uav_medium',
        'type': 'zero-shot',
        'group': 'uav_base',
        'description': 'UAV Medium',
        'difficulty': 'medium',
    },
    'uav_hard': {
        'domain_file': 'data_gen/domains/uav_lowalt/domain.pddl',
        'problems_dir': 'data/planning_tasks/uav_hard',
        'type': 'zero-shot',
        'group': 'uav_base',
        'description': 'UAV Hard',
        'difficulty': 'hard',
    },
    'uav_extreme': {
        'domain_file': 'data_gen/domains/uav_lowalt/domain.pddl',
        'problems_dir': 'data/planning_tasks/uav_extreme',
        'type': 'zero-shot',
        'group': 'uav_base',
        'description': 'UAV Extreme',
        'difficulty': 'extreme',
    },
    'uav_large': {
        'domain_file': 'data_gen/domains/uav_lowalt/domain.pddl',
        'problems_dir': 'data/planning_tasks/uav_large',
        'type': 'zero-shot',
        'group': 'uav_large',
        'description': 'UAV Large',
        'difficulty': 'large',
    },
    'uav_xlarge': {
        'domain_file': 'data_gen/domains/uav_lowalt/domain.pddl',
        'problems_dir': 'data/planning_tasks/uav_xlarge',
        'type': 'zero-shot',
        'group': 'uav_large',
        'description': 'UAV XLarge',
        'difficulty': 'xlarge',
    },
    'uav_easy_shared': {
        'domain_file': 'data_gen/domains/uav_lowalt/domain_shared.pddl',
        'problems_dir': 'data/planning_tasks/uav_easy_shared',
        'type': 'zero-shot',
        'group': 'uav_shared',
        'description': 'UAV Easy Shared',
        'difficulty': 'easy',
        'shared_resources': True,
        'problem_domain_name': 'uav-lowalt-shared',
    },
    'uav_medium_shared': {
        'domain_file': 'data_gen/domains/uav_lowalt/domain_shared.pddl',
        'problems_dir': 'data/planning_tasks/uav_medium_shared',
        'type': 'zero-shot',
        'group': 'uav_shared',
        'description': 'UAV Medium Shared',
        'difficulty': 'medium',
        'shared_resources': True,
        'problem_domain_name': 'uav-lowalt-shared',
    },
    'uav_hard_shared': {
        'domain_file': 'data_gen/domains/uav_lowalt/domain_shared.pddl',
        'problems_dir': 'data/planning_tasks/uav_hard_shared',
        'type': 'zero-shot',
        'group': 'uav_shared',
        'description': 'UAV Hard Shared',
        'difficulty': 'hard',
        'shared_resources': True,
        'problem_domain_name': 'uav-lowalt-shared',
    },
    'uav_extreme_shared': {
        'domain_file': 'data_gen/domains/uav_lowalt/domain_shared.pddl',
        'problems_dir': 'data/planning_tasks/uav_extreme_shared',
        'type': 'zero-shot',
        'group': 'uav_shared',
        'description': 'UAV Extreme Shared',
        'difficulty': 'extreme',
        'shared_resources': True,
        'problem_domain_name': 'uav-lowalt-shared',
    },
    'uav_large_shared': {
        'domain_file': 'data_gen/domains/uav_lowalt/domain_shared.pddl',
        'problems_dir': 'data/planning_tasks/uav_large_shared',
        'type': 'zero-shot',
        'group': 'uav_shared',
        'description': 'UAV Large Shared',
        'difficulty': 'large',
        'shared_resources': True,
        'problem_domain_name': 'uav-lowalt-shared',
    },
    'gripper': {
        'domain_file': 'classical-domains/classical/gripper/domain.pddl',
        'problems_dir': 'data/planning_tasks/gripper',
        'type': 'seen',
        'group': 'classical_seen',
        'description': 'Gripper (seen in training)',
    },
    'ferry': {
        'domain_file': 'classical-domains/classical/ferry/domain.pddl',
        'problems_dir': 'data/planning_tasks/ferry',
        'type': 'seen',
        'group': 'classical_seen',
        'description': 'Ferry (seen in training)',
    },
}


# Required UAV predicate keys for schema cache validation
UAV_SCHEMA_KEYS = [
    # Predicate names
    "at", "carrying", "empty_hands", "battery_ok",
    "connected", "weather_at", "flyable_weather",
    "pkg_at", "pkg_destination", "pkg_delivered",
    "in_sector", "sector_available",
    # Parenthesized forms that appear in warnings
    "(at)", "(carrying)", "(empty_hands)", "(battery_ok)",
    "(connected)", "(weather_at)", "(flyable_weather)",
    "(pkg_at)", "(pkg_destination)", "(pkg_delivered)",
    "(in_sector)", "(sector_available)",
]


def _parse_typed_objects(objects_block: str) -> Dict[str, List[str]]:
    """Parse PDDL typed object declarations into a type -> object names map."""
    tokens = objects_block.replace("\n", " ").split()
    by_type: Dict[str, List[str]] = {}
    pending: List[str] = []
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok == "-" and i + 1 < len(tokens):
            obj_type = tokens[i + 1]
            if pending:
                by_type.setdefault(obj_type, []).extend(pending)
                pending = []
            i += 2
            continue
        pending.append(tok)
        i += 1
    return by_type


def _extract_problem_profile(problem_file: str) -> Dict[str, Any]:
    """Infer the real generated task configuration from a problem PDDL file."""
    text = open(problem_file, "r").read()
    objects_match = re.search(r"\(:objects\s*(.*?)\)\s*\(:init", text, flags=re.DOTALL)
    init_match = re.search(r"\(:init\s*(.*?)\)\s*\(:goal", text, flags=re.DOTALL)
    if not objects_match:
        return {}

    by_type = _parse_typed_objects(objects_match.group(1))
    locations = by_type.get("location", [])
    coords = []
    for loc in locations:
        match = re.match(r"loc_(\d+)_(\d+)$", loc)
        if match:
            coords.append((int(match.group(1)), int(match.group(2))))

    rows = max((r for r, _ in coords), default=-1) + 1 if coords else None
    cols = max((c for _, c in coords), default=-1) + 1 if coords else None

    bad_weather = 0
    if init_match:
        for literal in re.findall(r"\([^\)]+\)", init_match.group(1)):
            parts = literal.strip("()").split()
            if len(parts) == 3 and parts[0] == "weather_at" and parts[2] in {"rainy", "stormy"}:
                bad_weather += 1

    return {
        "grid_rows": rows,
        "grid_cols": cols,
        "n_locations": len(locations),
        "n_uavs": len(by_type.get("uav", [])),
        "n_packages": len(by_type.get("package", [])),
        "n_sectors": len(by_type.get("sector", [])),
        "bad_weather_cells": bad_weather,
    }


def _format_problem_profile(domain_name: str, problem_file: str) -> str:
    """Format a human-readable domain configuration from a real problem instance."""
    config = DOMAINS[domain_name]
    profile = _extract_problem_profile(problem_file)
    if not profile:
        return config["description"]

    parts: List[str] = []
    rows = profile.get("grid_rows")
    cols = profile.get("grid_cols")
    if rows and cols:
        parts.append(f"{rows}x{cols}")
    if profile.get("n_uavs") is not None:
        parts.append(f"{profile['n_uavs']} UAV")
    if profile.get("n_packages") is not None:
        parts.append(f"{profile['n_packages']} pkg")
    if profile.get("bad_weather_cells"):
        parts.append(f"{profile['bad_weather_cells']} bad-weather cells")
    if config.get("shared_resources") or profile.get("n_sectors"):
        parts.append("sector capacity")
    return f"{config['description']} ({', '.join(parts)})"


def _expected_uav_problem_profile(domain_name: str) -> Dict[str, Any]:
    """Return the expected generated profile for a UAV domain."""
    from data_gen.domains.uav_lowalt.generator import UAVProblemGenerator

    config = DOMAINS[domain_name]
    difficulty = config.get("difficulty")
    if not difficulty:
        return {}

    settings = UAVProblemGenerator.get_difficulty_settings(difficulty)
    rows, cols = settings["grid_size"]
    n_locations = rows * cols
    shared_resources = bool(config.get("shared_resources"))
    return {
        "grid_rows": rows,
        "grid_cols": cols,
        "n_locations": n_locations,
        "n_uavs": settings["n_uavs"],
        "n_packages": settings["n_packages"],
        "n_sectors": n_locations if shared_resources else 0,
    }


def _profile_matches_expected(actual: Dict[str, Any], expected: Dict[str, Any]) -> bool:
    if not expected:
        return True
    for key, expected_value in expected.items():
        if actual.get(key) != expected_value:
            return False
    return True


def _reset_problem_directory(problems_dir: str) -> None:
    if os.path.isdir(problems_dir):
        shutil.rmtree(problems_dir)
    os.makedirs(problems_dir, exist_ok=True)


def _validate_problem_profiles(domain_name: str, problem_files: List[str]) -> None:
    expected = _expected_uav_problem_profile(domain_name)
    if not expected:
        return

    for problem_file in problem_files:
        actual = _extract_problem_profile(problem_file)
        if not _profile_matches_expected(actual, expected):
            raise RuntimeError(
                "Problem profile mismatch for "
                f"{domain_name}: expected {expected}, got {actual} in {problem_file}"
            )


def validate_schema_cache(cache_path: Optional[str], label: str) -> None:
    """Check that required UAV predicate keys exist in schema cache."""
    if not cache_path or not os.path.exists(cache_path):
        print(f"[WARN] {label} schema cache not found: {cache_path}")
        return
    try:
        from pretrain.semantics.schema_embeddings import SchemaEmbeddingCache
        cache = SchemaEmbeddingCache.load(cache_path)
    except Exception as e:
        print(f"[WARN] Failed to load {label} schema cache: {e}")
        return
    missing = [k for k in UAV_SCHEMA_KEYS if k not in cache]
    if missing:
        print(f"[WARN] {label} schema cache missing {len(missing)} UAV keys: {missing[:6]}")
    else:
        print(f"[OK] {label} schema cache contains all UAV predicate keys")


def generate_problems_if_needed(domain_name: str, n_problems: int = 20, seed: int = 42):
    """Generate problems for a domain if they don't exist."""
    config = DOMAINS[domain_name]
    problems_dir = config['problems_dir']

    existing_files: List[str] = []
    if os.path.isdir(problems_dir):
        existing_files = sorted(
            os.path.join(problems_dir, f)
            for f in os.listdir(problems_dir)
            if f.endswith('.pddl')
        )
        if len(existing_files) >= n_problems:
            sample_files = existing_files[:n_problems]
            if domain_name.startswith('uav_'):
                expected = _expected_uav_problem_profile(domain_name)
                actual = _extract_problem_profile(sample_files[0])
                if _profile_matches_expected(actual, expected):
                    _validate_problem_profiles(domain_name, sample_files)
                    print(f"[{domain_name}] Found {len(existing_files)} existing problems with matching profile")
                    return
                print(
                    f"[{domain_name}] Existing profile {actual} does not match expected {expected}; regenerating"
                )
            else:
                print(f"[{domain_name}] Found {len(existing_files)} existing problems")
                return

    _reset_problem_directory(problems_dir)
    
    if domain_name.startswith('uav_'):
        from data_gen.domains.uav_lowalt.generator import UAVProblemGenerator
        difficulty = config.get('difficulty', 'medium')
        generator = UAVProblemGenerator(seed=seed)
        generator.generate_batch(
            problems_dir,
            n_problems=n_problems,
            difficulty=difficulty,
            domain_name=config.get('problem_domain_name'),
            shared_resources=config.get('shared_resources', False),
        )
        
    elif domain_name == 'gripper':
        # Use existing gripper problems or generate simple ones
        _generate_gripper_problems(problems_dir, n_problems, seed)
        
    elif domain_name == 'ferry':
        # Use existing ferry problems
        _generate_ferry_problems(problems_dir, n_problems, seed)

    generated_files = sorted(
        os.path.join(problems_dir, f)
        for f in os.listdir(problems_dir)
        if f.endswith('.pddl')
    )[:n_problems]
    if len(generated_files) < n_problems:
        raise RuntimeError(
            f"[{domain_name}] Expected {n_problems} generated problems, found {len(generated_files)}"
        )
    if domain_name.startswith('uav_'):
        _validate_problem_profiles(domain_name, generated_files)

    print(f"[{domain_name}] Generated {n_problems} problems")


def _generate_gripper_problems(output_dir: str, n_problems: int, seed: int):
    """Generate simple gripper problems."""
    import random
    rng = random.Random(seed)
    
    # Check if we can copy from classical-domains
    classical_dir = "classical-domains/classical/gripper"
    if os.path.exists(classical_dir):
        import shutil
        pddl_files = sorted([f for f in os.listdir(classical_dir) if f.endswith('.pddl') and f != 'domain.pddl'])
        # Use only simpler problems (prob01-prob05)
        simple_files = [f for f in pddl_files if any(f.startswith(p) for p in ['prob01', 'prob02', 'prob03', 'prob04', 'prob05'])]
        if not simple_files:
            simple_files = pddl_files[:n_problems]
        for i, f in enumerate(simple_files[:n_problems]):
            src = os.path.join(classical_dir, f)
            dst = os.path.join(output_dir, f"problem_{i:03d}.pddl")
            shutil.copy(src, dst)
        return
    
    # Fallback: generate simple gripper problems
    for i in range(n_problems):
        n_balls = rng.randint(2, 4)
        balls = " ".join([f"ball{j}" for j in range(n_balls)])
        init_balls = "\n    ".join([f"(at ball{j} rooma)" for j in range(n_balls)])
        goal_balls = "\n    ".join([f"(at ball{j} roomb)" for j in range(n_balls)])
        
        problem = f"""(define (problem gripper-{i})
  (:domain gripper-strips)
  (:objects rooma roomb - room
            {balls} - ball
            left right - gripper)
  (:init
    (at-robby rooma)
    (free left)
    (free right)
    {init_balls}
  )
  (:goal (and
    {goal_balls}
  ))
)"""
        with open(os.path.join(output_dir, f"problem_{i:03d}.pddl"), 'w') as f:
            f.write(problem)


def _generate_ferry_problems(output_dir: str, n_problems: int, seed: int):
    """Generate simple ferry problems (2-3 locs, 1-3 cars) - untyped PDDL."""
    import random
    rng = random.Random(seed)
    
    # Ferry domain uses untyped PDDL with predicate-based typing
    for i in range(n_problems):
        n_locs = rng.randint(2, 3)
        n_cars = rng.randint(1, min(3, n_locs))
        
        locs = [f"l{j}" for j in range(n_locs)]
        cars = [f"c{j}" for j in range(n_cars)]
        
        # Random initial and goal locations for each car
        init_locs = [rng.choice(locs) for _ in cars]
        goal_locs = [rng.choice([l for l in locs if l != init_locs[j]]) for j in range(len(cars))]
        
        # Predicate-based type declarations
        loc_preds = "\n    ".join([f"(location {l})" for l in locs])
        car_preds = "\n    ".join([f"(car {c})" for c in cars])
        init_cars = "\n    ".join([f"(at {cars[j]} {init_locs[j]})" for j in range(n_cars)])
        goal_cars = "\n    ".join([f"(at {cars[j]} {goal_locs[j]})" for j in range(n_cars)])
        not_eq = "\n    ".join([f"(not-eq {locs[j]} {locs[k]})" for j in range(n_locs) for k in range(n_locs) if j != k])
        
        problem = f"""(define (problem ferry-simple-{i})
  (:domain ferry)
  (:objects {" ".join(locs + cars)})
  (:init
    {loc_preds}
    {car_preds}
    (at-ferry {locs[0]})
    (empty-ferry)
    {not_eq}
    {init_cars}
  )
  (:goal (and
    {goal_cars}
  ))
)"""
        with open(os.path.join(output_dir, f"problem_{i:03d}.pddl"), 'w') as f:
            f.write(problem)


def load_plangfm_model(
    checkpoint_path: str,
    device: str,
    schema_cache_path: Optional[str] = None,
):
    """Load PlanGFM model for heuristic.
    
    Uses the same robust inference logic as unified_eval.py to correctly
    infer model dimensions from checkpoint state dict.
    """
    from scripts.unified_eval import load_plangfm_model as _load
    
    if schema_cache_path is None:
        schema_cache_path = "pretrain/cache/schema_embeddings_BAAI_bge-m3+output_lora_planning_shared.pt"
    if schema_cache_path and not os.path.exists(schema_cache_path):
        print(f"[WARN] Schema cache not found: {schema_cache_path}")
        schema_cache_path = None
    
    model, text_encoder = _load(
        checkpoint_path,
        device,
        schema_cache_path_override=schema_cache_path,
        no_text_encoder=False,
    )
    return model, text_encoder


def run_evaluation(
    domain_name: str,
    heuristic_name: str,
    heuristic: Any,
    n_problems: int = 20,
    timeout: float = 60.0,
) -> Dict[str, Any]:
    """Run evaluation on a domain with given heuristic."""
    config = DOMAINS[domain_name]
    domain_file = config['domain_file']
    problems_dir = config['problems_dir']
    
    # Get problem files
    problem_files = sorted([
        os.path.join(problems_dir, f) 
        for f in os.listdir(problems_dir) 
        if f.endswith('.pddl')
    ])[:n_problems]
    
    if not problem_files:
        return {'error': f'No problems found in {problems_dir}'}

    domain_profile = _extract_problem_profile(problem_files[0])
    
    print(f"\n[{domain_name}] Evaluating {heuristic_name} on {len(problem_files)} problems...")
    
    # Create planner
    planner = GraphGuidedPlanner(
        heuristic=heuristic,
        timeout=timeout,
        max_nodes=50000,
    )
    
    results = []
    successes = 0
    total_nodes = 0
    total_length = 0
    total_parse = 0.0
    total_prep = 0.0
    total_time = 0.0
    total_wall = 0.0
    state_cache_hit_problems = 0
    
    for i, problem_file in enumerate(problem_files):
        try:
            result = planner.solve(domain_file, problem_file)
            cache_status = "off"
            if result.prep_details.get("state_cache_enabled"):
                cache_status = "hit" if result.state_cache_hit else "miss"
            prep_notes = []
            if result.prep_details.get("plan_graph_timeout_hit"):
                source = result.prep_details.get("plan_graph_timeout_source") or "timeout"
                prep_notes.append(f"pg_cap={source}")
            if result.prep_details.get("trajectory_timeout_hit"):
                source = result.prep_details.get("trajectory_timeout_source") or "timeout"
                prep_notes.append(f"traj_cap={source}")
            if result.prep_details.get("state_cache_hits", 0):
                prep_notes.append(f"state_hits={result.prep_details['state_cache_hits']}")
            prep_suffix = f" {' '.join(prep_notes)}" if prep_notes else ""
            results.append({
                'problem': os.path.basename(problem_file),
                'success': result.success,
                'plan_length': result.plan_length,
                'nodes_expanded': result.nodes_expanded,
                'parse_time': result.parse_time,
                'prep_time': result.prep_time,
                'search_time': result.search_time,
                'wall_time': result.wall_time,
                'state_cache_hit': result.state_cache_hit,
                'prep_details': result.prep_details,
                'error': result.error,
            })
            
            if result.success:
                successes += 1
                total_length += result.plan_length
            total_nodes += result.nodes_expanded
            total_parse += result.parse_time
            total_prep += result.prep_time
            total_time += result.search_time
            total_wall += result.wall_time
            state_cache_hit_problems += int(result.state_cache_hit)
            
            status = "✓" if result.success else "✗"
            print(
                f"  [{i+1}/{len(problem_files)}] {status} "
                f"nodes={result.nodes_expanded} "
                f"prep={result.prep_time:.2f}s "
                f"search={result.search_time:.2f}s "
                f"total={result.wall_time:.2f}s "
                f"cache={cache_status}{prep_suffix}"
            )
            
        except Exception as e:
            results.append({
                'problem': os.path.basename(problem_file),
                'success': False,
                'error': str(e),
            })
            print(f"  [{i+1}/{len(problem_files)}] Error: {e}")
    
    # Compute summary statistics
    n_total = len(problem_files)
    summary = {
        'domain': domain_name,
        'domain_description': _format_problem_profile(domain_name, problem_files[0]),
        'heuristic': heuristic_name,
        'domain_type': config['type'],
        'domain_group': config.get('group', config['type']),
        'problem_profile': domain_profile,
        'n_problems': n_total,
        'success_rate': successes / n_total if n_total > 0 else 0.0,
        'avg_nodes_expanded': total_nodes / n_total if n_total > 0 else 0.0,
        'avg_plan_length': total_length / successes if successes > 0 else 0.0,
        'avg_parse_time': total_parse / n_total if n_total > 0 else 0.0,
        'avg_prep_time': total_prep / n_total if n_total > 0 else 0.0,
        'avg_search_time': total_time / n_total if n_total > 0 else 0.0,
        'avg_wall_time': total_wall / n_total if n_total > 0 else 0.0,
        'state_cache_hit_problems': state_cache_hit_problems,
        'state_cache_hit_rate': state_cache_hit_problems / n_total if n_total > 0 else 0.0,
        'total_successes': successes,
        'details': results,
    }
    
    print(
        f"  Summary: {successes}/{n_total} solved, "
        f"avg_nodes={summary['avg_nodes_expanded']:.1f}, "
        f"avg_prep={summary['avg_prep_time']:.2f}s, "
        f"avg_search={summary['avg_search_time']:.2f}s, "
        f"state_cache_hits={state_cache_hit_problems}/{n_total}"
    )
    
    return summary


def main():
    parser = argparse.ArgumentParser(description="Planning Evaluation for PlanGFM")
    parser.add_argument("--checkpoint", type=str, default=DEFAULT_PLANGFM_CHECKPOINT,
                       help="Path to PlanGFM checkpoint")
    parser.add_argument("--base-bge-checkpoint", type=str, default=DEFAULT_BASE_BGE_CHECKPOINT,
                       help="Path to PlanGFM base_bge ablation checkpoint")
    parser.add_argument("--gpt2-nsp-checkpoint", type=str, default=DEFAULT_GPT2_CHECKPOINT,
                       help="Path to GPT2 NSP baseline checkpoint")
    parser.add_argument("--gnn-baseline-checkpoint", type=str, default=DEFAULT_GNN_CHECKPOINT,
                       help="Path to GNN NSP baseline checkpoint")
    parser.add_argument("--strips-hgn-checkpoint", type=str, default=DEFAULT_STRIPS_HGN_CHECKPOINT,
                       help="Path to STRIPS-HGN NSP baseline checkpoint")
    parser.add_argument("--unigraph-style-nsp-checkpoint", type=str, default=DEFAULT_UNIGRAPH_STYLE_CHECKPOINT,
                       help="Path to UniGraph-style NSP baseline checkpoint")
    parser.add_argument("--baseline-data", type=str, default="data/trace_pretrain",
                       help="Training data path for Frequency baseline")
    parser.add_argument("--frequency-max-traces", type=int, default=500,
                       help="Max traces for Frequency baseline fitting")
    parser.add_argument("--nsp-neg-sample-ratio", type=float, default=1.0,
                       help="Neg sample ratio for NSP baseline heuristics")
    parser.add_argument("--output", type=str, default="results/planning/eval_results.json",
                       help="Output JSON file")
    parser.add_argument("--device", type=str, default="cuda:0",
                       help="Device for model inference")
    add_budget_preset_arg(parser)
    parser.add_argument("--schema-cache", type=str,
                       default="pretrain/cache/schema_embeddings_BAAI_bge-m3+output_lora_planning_shared.pt",
                       help="Schema cache path for PlanGFM (base)")
    parser.add_argument("--base-bge-schema-cache", type=str,
                       default="pretrain/cache/schema_embeddings_BAAI_bge-m3_base_planning_shared.pt",
                       help="Schema cache path for PlanGFM base_bge")
    parser.add_argument(
        "--disable-cross-problem-state-cache",
        action="store_true",
        help="Disable in-memory cross-problem state/transition cache",
    )
    parser.add_argument(
        "--state-cache-max-entries",
        type=int,
        default=20000,
        help="Maximum cached state-value entries per heuristic instance",
    )
    parser.add_argument(
        "--state-cache-max-transition-entries",
        type=int,
        default=100000,
        help="Maximum cached transition-score entries per heuristic instance",
    )
    parser.add_argument(
        "--state-cache-min-similarity",
        type=float,
        default=0.9,
        help="Minimum Jaccard similarity for approximate cross-problem state reuse",
    )
    parser.add_argument(
        "--prepare-timeout",
        type=float,
        default=30.0,
        help="Wall-clock budget for heuristic prepare() in seconds (<=0 disables)",
    )
    parser.add_argument(
        "--plan-graph-timeout",
        type=float,
        default=20.0,
        help="Wall-clock budget for plan-graph construction in seconds (<=0 disables)",
    )
    parser.add_argument(
        "--trajectory-timeout",
        type=float,
        default=10.0,
        help="Wall-clock budget for PlanGFM rollout trajectories in seconds (<=0 disables)",
    )
    parser.add_argument(
        "--neural-scoring-mode",
        "--plangfm-scoring-mode",
        dest="neural_scoring_mode",
        type=str,
        default="mixed",
        choices=["pg_only", "pg_traj_min", "mixed"],
        help=(
            "Scoring mode for neural PlanGraph heuristics: "
            "mixed=max(hFF,h_pg,h_traj); "
            "pg_only=PlanGFM max(h_pg,h_traj) (others use h_pg); "
            "pg_traj_min=PlanGFM min(h_pg,h_traj) (others use h_pg)."
        ),
    )
    parser.add_argument(
        "--plangfm-n-trajectories",
        type=int,
        default=25,
        help="Number of PlanGFM rollout trajectories (set 0 to disable trajectory signal)",
    )
    parser.add_argument(
        "--plangfm-max-rollout-steps",
        type=int,
        default=100,
        help="Max rollout steps per PlanGFM trajectory",
    )
    parser.add_argument("--strips-heuristic", type=str, default="hff",
                       help="STRIPS heuristic type: hff/hmax/hadd/lmcut")
    parser.add_argument("--n-problems", type=int, default=20,
                       help="Number of problems per domain")
    parser.add_argument("--timeout", type=float, default=60.0,
                       help="Timeout per problem in seconds")
    parser.add_argument("--seed", type=int, default=42,
                       help="Random seed for problem generation")
    parser.add_argument("--domains", type=str, default="uav_hard,uav_extreme",
                       help="Comma-separated list of domains to evaluate")
    parser.add_argument("--heuristics", type=str,
                       default="blind,goalcount,strips,random,frequency,gnn,strips_hgn,gpt2_nsp,unigraph_style_nsp,plangfm",
                       help="Comma-separated list of heuristics to evaluate, including optional unigraph_style_nsp and unigraph_style_nsp_pg")
    args = parser.parse_args()
    apply_budget_preset_to_args(args)

    def _resolve_arg_checkpoint(arg_value: str, default_value: str, legacy: List[str]) -> str:
        if arg_value != default_value:
            return arg_value
        resolved = resolve_checkpoint(default_value, legacy)
        if resolved != default_value:
            print(f"[checkpoint] Fallback: {default_value} -> {resolved}")
        return resolved

    args.checkpoint = _resolve_arg_checkpoint(
        args.checkpoint,
        DEFAULT_PLANGFM_CHECKPOINT,
        DEFAULT_PLANGFM_CHECKPOINT_LEGACY,
    )
    args.base_bge_checkpoint = _resolve_arg_checkpoint(
        args.base_bge_checkpoint,
        DEFAULT_BASE_BGE_CHECKPOINT,
        DEFAULT_BASE_BGE_CHECKPOINT_LEGACY,
    )
    args.gpt2_nsp_checkpoint = _resolve_arg_checkpoint(
        args.gpt2_nsp_checkpoint,
        DEFAULT_GPT2_CHECKPOINT,
        DEFAULT_GPT2_CHECKPOINT_LEGACY,
    )
    args.gnn_baseline_checkpoint = _resolve_arg_checkpoint(
        args.gnn_baseline_checkpoint,
        DEFAULT_GNN_CHECKPOINT,
        DEFAULT_GNN_CHECKPOINT_LEGACY,
    )
    args.strips_hgn_checkpoint = _resolve_arg_checkpoint(
        args.strips_hgn_checkpoint,
        DEFAULT_STRIPS_HGN_CHECKPOINT,
        DEFAULT_STRIPS_HGN_CHECKPOINT_LEGACY,
    )
    args.unigraph_style_nsp_checkpoint = _resolve_arg_checkpoint(
        args.unigraph_style_nsp_checkpoint,
        DEFAULT_UNIGRAPH_STYLE_CHECKPOINT,
        DEFAULT_UNIGRAPH_STYLE_CHECKPOINT_LEGACY,
    )
    
    # Create output directory
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    
    # Parse domain and heuristic lists
    domains_to_eval = [d.strip() for d in args.domains.split(',')]
    heuristics_to_eval = [h.strip() for h in args.heuristics.split(',')]
    
    print("="*60)
    print("PlanGFM Planning Evaluation")
    print("="*60)
    print(f"Domains: {domains_to_eval}")
    print(f"Heuristics: {heuristics_to_eval}")
    print(f"Problems per domain: {args.n_problems}")
    print(f"Timeout: {args.timeout}s")
    print(
        "Cross-problem state cache: "
        f"{'disabled' if args.disable_cross_problem_state_cache else 'enabled'} "
        f"(states={args.state_cache_max_entries}, "
        f"transitions={args.state_cache_max_transition_entries}, "
        f"min_sim={args.state_cache_min_similarity})"
    )
    print(
        "Prep budgets: "
        f"prepare={args.prepare_timeout}s, "
        f"plan_graph={args.plan_graph_timeout}s, "
        f"trajectory={args.trajectory_timeout}s"
    )
    print()
    
    # Generate problems if needed
    for domain in domains_to_eval:
        if domain in DOMAINS:
            generate_problems_if_needed(domain, args.n_problems, args.seed)
    
    # Validate schema caches (UAV predicates)
    validate_schema_cache(args.schema_cache, "base")
    if args.base_bge_checkpoint:
        validate_schema_cache(args.base_bge_schema_cache, "base_bge")

    # Load models
    plangfm_model, text_encoder = None, None
    plangfm_base_bge_model, text_encoder_base_bge = None, None
    gpt2_nsp_model = None
    unigraph_style_nsp_model = None
    gnn_baseline_model = None
    strips_hgn_model = None
    freq_baseline = None
    
    if 'plangfm' in heuristics_to_eval and args.checkpoint:
        print("Loading PlanGFM model (base)...")
        plangfm_model, text_encoder = load_plangfm_model(
            args.checkpoint,
            args.device,
            schema_cache_path=args.schema_cache,
        )

    if 'plangfm_base_bge' in heuristics_to_eval and args.base_bge_checkpoint:
        print("Loading PlanGFM model (base_bge)...")
        plangfm_base_bge_model, text_encoder_base_bge = load_plangfm_model(
            args.base_bge_checkpoint,
            args.device,
            schema_cache_path=args.base_bge_schema_cache,
        )
    
    # Load NSP baselines used for loss evaluation
    if 'frequency' in heuristics_to_eval:
        from pretrain.baselines.fair_baselines import FrequencyBaseline
        print("Fitting Frequency baseline...")
        freq_baseline = FrequencyBaseline()
        freq_baseline.fit(args.baseline_data, max_traces=args.frequency_max_traces)

    if ('gnn' in heuristics_to_eval or 'gnn_pg' in heuristics_to_eval) and args.gnn_baseline_checkpoint:
        from pretrain.baselines.fair_baselines import GNNBaseline
        from scripts.unified_eval import _infer_gnn_config_from_state, _filter_state_dict_by_shape
        print("Loading GNN NSP baseline...")
        checkpoint = torch.load(args.gnn_baseline_checkpoint, map_location=args.device)
        config = checkpoint.get('config', {})
        state = checkpoint.get('model_state_dict', checkpoint)
        if not isinstance(state, dict):
            raise RuntimeError("GNN checkpoint missing state_dict")

        inferred_hidden_dim, inferred_layers = _infer_gnn_config_from_state(
            state,
            fallback_hidden_dim=config.get('hidden_dim', 128),
            fallback_layers=config.get('num_layers', 3),
        )
        gnn_baseline_model = GNNBaseline(
            hidden_dim=inferred_hidden_dim,
            num_layers=inferred_layers,
        ).to(args.device)

        embed_types = set()
        for key in state.keys():
            if key.startswith('node_embeddings.'):
                parts = key.split('.')
                if len(parts) >= 3:
                    embed_types.add(parts[1])
        for ntype in sorted(embed_types):
            gnn_baseline_model._ensure_embedding(ntype, args.device)

        filtered_state, mismatched, unexpected = _filter_state_dict_by_shape(
            state,
            gnn_baseline_model.state_dict(),
        )
        incompatible = gnn_baseline_model.load_state_dict(filtered_state, strict=False)
        if mismatched or unexpected or incompatible.missing_keys or incompatible.unexpected_keys:
            print(
                "[Warning] GNN checkpoint mismatch: "
                f"mismatched={len(mismatched)}, "
                f"unexpected={len(unexpected)}, "
                f"missing={len(incompatible.missing_keys)}"
            )
        gnn_baseline_model.eval()

    if ('strips_hgn' in heuristics_to_eval or 'strips_hgn_pg' in heuristics_to_eval) and args.strips_hgn_checkpoint:
        from pretrain.baselines.strips_hgn_nsp import STRIPSHGNforNSP
        print("Loading STRIPS-HGN NSP baseline...")
        checkpoint = torch.load(args.strips_hgn_checkpoint, map_location=args.device)
        config = checkpoint.get('config', {})
        strips_hgn_model = STRIPSHGNforNSP(
            hidden_dim=config.get('hidden_dim', 128),
            num_message_passing_steps=config.get('num_message_passing_steps', 5),
        ).to(args.device)
        strips_hgn_model.load_state_dict(checkpoint['model_state_dict'])
        strips_hgn_model.eval()

    if ('gpt2_nsp' in heuristics_to_eval or 'gpt2_nsp_pg' in heuristics_to_eval) and args.gpt2_nsp_checkpoint:
        from pretrain.baselines.gpt2_planner import GPT2PlannerSimple
        print("Loading GPT2 NSP baseline...")
        checkpoint = torch.load(args.gpt2_nsp_checkpoint, map_location=args.device)
        config = checkpoint.get('config', {})
        gpt2_nsp_model = GPT2PlannerSimple(
            model_name=config.get('model_name', 'gpt2'),
            hidden_dim=config.get('hidden_dim', 256),
            freeze_backbone=True,
        ).to(args.device)
        incompatible = gpt2_nsp_model.load_state_dict(checkpoint['model_state_dict'], strict=False)
        if incompatible.missing_keys or incompatible.unexpected_keys:
            print(
                "[Warning] GPT2 NSP checkpoint mismatch: "
                f"missing={len(incompatible.missing_keys)}, "
                f"unexpected={len(incompatible.unexpected_keys)}"
            )
        gpt2_nsp_model.eval()

    if ('unigraph_style_nsp' in heuristics_to_eval or 'unigraph_style_nsp_pg' in heuristics_to_eval) and args.unigraph_style_nsp_checkpoint:
        from pretrain.baselines.unigraph_style_nsp import load_unigraph_style_nsp_model
        print("Loading UniGraph-style NSP baseline...")
        unigraph_style_nsp_model = load_unigraph_style_nsp_model(
            args.unigraph_style_nsp_checkpoint,
            device=args.device,
        )
    
    # Build heuristics
    heuristics = {}
    use_state_cache = not args.disable_cross_problem_state_cache
    
    if 'blind' in heuristics_to_eval:
        heuristics['BFS (h=0)'] = BlindHeuristic()
    
    if 'goalcount' in heuristics_to_eval:
        heuristics['A* + Goal Count'] = GoalCountHeuristic()

    if 'strips' in heuristics_to_eval:
        heuristics['A* + STRIPS'] = StripsHeuristic(args.strips_heuristic)

    if 'random' in heuristics_to_eval:
        heuristics['A* + Random NSP'] = RandomNSPHeuristic(seed=args.seed)

    if 'frequency' in heuristics_to_eval:
        heuristics['A* + Frequency NSP'] = FrequencyNSPHeuristic(freq_baseline)

    if 'gnn' in heuristics_to_eval and gnn_baseline_model is not None:
        heuristics['A* + GNN NSP'] = NSPModelHeuristic(
            gnn_baseline_model,
            args.device,
            neg_sample_ratio=args.nsp_neg_sample_ratio,
            seed=args.seed,
        )

    if 'gnn_pg' in heuristics_to_eval and gnn_baseline_model is not None:
        heuristics['A* + GNN NSP (PlanGraph)'] = PlanGraphNSPHeuristic(
            gnn_baseline_model,
            args.device,
            neg_sample_ratio=args.nsp_neg_sample_ratio,
            seed=args.seed,
            scoring_mode=args.neural_scoring_mode,
            prepare_timeout_s=args.prepare_timeout,
            plan_graph_timeout_s=args.plan_graph_timeout,
            use_cross_problem_state_cache=use_state_cache,
            state_cache_max_entries=args.state_cache_max_entries,
            state_cache_max_transition_entries=args.state_cache_max_transition_entries,
            state_cache_approx_min_similarity=args.state_cache_min_similarity,
        )

    if 'strips_hgn' in heuristics_to_eval and strips_hgn_model is not None:
        heuristics['A* + STRIPS-HGN NSP'] = NSPModelHeuristic(
            strips_hgn_model,
            args.device,
            neg_sample_ratio=args.nsp_neg_sample_ratio,
            seed=args.seed,
        )

    if 'strips_hgn_pg' in heuristics_to_eval and strips_hgn_model is not None:
        heuristics['A* + STRIPS-HGN NSP (PlanGraph)'] = PlanGraphNSPHeuristic(
            strips_hgn_model,
            args.device,
            neg_sample_ratio=args.nsp_neg_sample_ratio,
            seed=args.seed,
            scoring_mode=args.neural_scoring_mode,
            prepare_timeout_s=args.prepare_timeout,
            plan_graph_timeout_s=args.plan_graph_timeout,
            use_cross_problem_state_cache=use_state_cache,
            state_cache_max_entries=args.state_cache_max_entries,
            state_cache_max_transition_entries=args.state_cache_max_transition_entries,
            state_cache_approx_min_similarity=args.state_cache_min_similarity,
        )

    if 'gpt2_nsp' in heuristics_to_eval and gpt2_nsp_model is not None:
        heuristics['A* + GPT2 NSP'] = NSPModelHeuristic(
            gpt2_nsp_model,
            args.device,
            neg_sample_ratio=args.nsp_neg_sample_ratio,
            seed=args.seed,
        )

    if 'gpt2_nsp_pg' in heuristics_to_eval and gpt2_nsp_model is not None:
        heuristics['A* + GPT2 NSP (PlanGraph)'] = PlanGraphNSPHeuristic(
            gpt2_nsp_model,
            args.device,
            neg_sample_ratio=args.nsp_neg_sample_ratio,
            seed=args.seed,
            scoring_mode=args.neural_scoring_mode,
            prepare_timeout_s=args.prepare_timeout,
            plan_graph_timeout_s=args.plan_graph_timeout,
            use_cross_problem_state_cache=use_state_cache,
            state_cache_max_entries=args.state_cache_max_entries,
            state_cache_max_transition_entries=args.state_cache_max_transition_entries,
            state_cache_approx_min_similarity=args.state_cache_min_similarity,
        )

    if 'unigraph_style_nsp' in heuristics_to_eval and unigraph_style_nsp_model is not None:
        heuristics['A* + UniGraph-style NSP'] = NSPModelHeuristic(
            unigraph_style_nsp_model,
            args.device,
            neg_sample_ratio=args.nsp_neg_sample_ratio,
            seed=args.seed,
        )

    if 'unigraph_style_nsp_pg' in heuristics_to_eval and unigraph_style_nsp_model is not None:
        heuristics['A* + UniGraph-style NSP (PlanGraph)'] = PlanGraphNSPHeuristic(
            unigraph_style_nsp_model,
            args.device,
            neg_sample_ratio=args.nsp_neg_sample_ratio,
            seed=args.seed,
            scoring_mode=args.neural_scoring_mode,
            prepare_timeout_s=args.prepare_timeout,
            plan_graph_timeout_s=args.plan_graph_timeout,
            use_cross_problem_state_cache=use_state_cache,
            state_cache_max_entries=args.state_cache_max_entries,
            state_cache_max_transition_entries=args.state_cache_max_transition_entries,
            state_cache_approx_min_similarity=args.state_cache_min_similarity,
        )
    
    if 'plangfm' in heuristics_to_eval and plangfm_model is not None:
        heuristics['A* + PlanGFM (base)'] = PlanGFMHeuristic(
            plangfm_model,
            text_encoder,
            args.device,
            n_trajectories=args.plangfm_n_trajectories,
            max_rollout_steps=args.plangfm_max_rollout_steps,
            scoring_mode=args.neural_scoring_mode,
            prepare_timeout_s=args.prepare_timeout,
            plan_graph_timeout_s=args.plan_graph_timeout,
            trajectory_timeout_s=args.trajectory_timeout,
            use_cross_problem_state_cache=use_state_cache,
            state_cache_max_entries=args.state_cache_max_entries,
            state_cache_max_transition_entries=args.state_cache_max_transition_entries,
            state_cache_approx_min_similarity=args.state_cache_min_similarity,
        )

    if 'plangfm_base_bge' in heuristics_to_eval and plangfm_base_bge_model is not None:
        heuristics['A* + PlanGFM (base_bge)'] = PlanGFMHeuristic(
            plangfm_base_bge_model,
            text_encoder_base_bge,
            args.device,
            n_trajectories=args.plangfm_n_trajectories,
            max_rollout_steps=args.plangfm_max_rollout_steps,
            scoring_mode=args.neural_scoring_mode,
            prepare_timeout_s=args.prepare_timeout,
            plan_graph_timeout_s=args.plan_graph_timeout,
            trajectory_timeout_s=args.trajectory_timeout,
            use_cross_problem_state_cache=use_state_cache,
            state_cache_max_entries=args.state_cache_max_entries,
            state_cache_max_transition_entries=args.state_cache_max_transition_entries,
            state_cache_approx_min_similarity=args.state_cache_min_similarity,
        )
    
    # Run evaluations
    all_results = {
        'config': {
            'checkpoint': args.checkpoint,
            'budget_preset': args.budget_preset,
            'n_problems': args.n_problems,
            'timeout': args.timeout,
            'seed': args.seed,
            'domains': domains_to_eval,
            'heuristics': heuristics_to_eval,
            'state_cache_disabled': bool(args.disable_cross_problem_state_cache),
            'state_cache_max_entries': args.state_cache_max_entries,
            'state_cache_max_transition_entries': args.state_cache_max_transition_entries,
            'state_cache_min_similarity': args.state_cache_min_similarity,
            'prepare_timeout': args.prepare_timeout,
            'plan_graph_timeout': args.plan_graph_timeout,
            'trajectory_timeout': args.trajectory_timeout,
        },
        'results': {},
    }
    
    for domain in domains_to_eval:
        if domain not in DOMAINS:
            print(f"Warning: Unknown domain '{domain}', skipping")
            continue
        
        problem_files = sorted([
            os.path.join(DOMAINS[domain]['problems_dir'], f)
            for f in os.listdir(DOMAINS[domain]['problems_dir'])
            if f.endswith('.pddl')
        ])
        domain_label = _format_problem_profile(domain, problem_files[0]) if problem_files else DOMAINS[domain]['description']

        print(f"\n{'='*60}")
        print(f"Domain: {domain_label}")
        print(f"Type: {DOMAINS[domain]['type']}")
        print('='*60)
        
        all_results['results'][domain] = {}
        
        for heuristic_name, heuristic in heuristics.items():
            result = run_evaluation(
                domain_name=domain,
                heuristic_name=heuristic_name,
                heuristic=heuristic,
                n_problems=args.n_problems,
                timeout=args.timeout,
            )
            all_results['results'][domain][heuristic_name] = result
    
    # Save results
    with open(args.output, 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f"\nResults saved to: {args.output}")
    
    # Print summary table
    print_summary_table(all_results)


def print_summary_table(all_results: Dict):
    """Print summary comparison table with all metrics."""
    print("\n" + "="*100)
    print("PLANNING EVALUATION SUMMARY")
    print("="*100)
    
    # Header
    domains = list(all_results['results'].keys())
    if not domains:
        return
    
    heuristics = list(all_results['results'][domains[0]].keys())
    domain_groups: Dict[str, List[str]] = defaultdict(list)
    for domain in domains:
        group = DOMAINS.get(domain, {}).get('group', 'other')
        domain_groups[group].append(domain)
    
    # Print separate tables for each metric
    metrics = [
        ('Success Rate (%)', 'success_rate', lambda x: f"{x*100:>6.1f}"),
        ('Avg Nodes Expanded', 'avg_nodes_expanded', lambda x: f"{x:>6.0f}"),
        ('Avg Plan Length', 'avg_plan_length', lambda x: f"{x:>6.1f}"),
        ('Avg Prep (s)', 'avg_prep_time', lambda x: f"{x:>6.3f}"),
        ('Avg Search (s)', 'avg_search_time', lambda x: f"{x:>6.3f}"),
        ('Avg Wall (s)', 'avg_wall_time', lambda x: f"{x:>6.3f}"),
    ]
    
    for group_name, group_domains in domain_groups.items():
        print(f"\n[{group_name}]")
        for metric_name, metric_key, fmt in metrics:
            print(f"\n{metric_name}:")
            print(f"  {'Heuristic':<28} | " + " | ".join(f"{d:<18}" for d in group_domains))
            print("  " + "-" * (34 + 22 * len(group_domains)))

            for h in heuristics:
                row = f"  {h:<28} |"
                for d in group_domains:
                    if d in all_results['results'] and h in all_results['results'][d]:
                        r = all_results['results'][d][h]
                        val = r.get(metric_key, 0)
                        row += f" {fmt(val):>18} |"
                    else:
                        row += f" {'N/A':>18} |"
                print(row)
    
    print("\n" + "="*100)


if __name__ == "__main__":
    main()
