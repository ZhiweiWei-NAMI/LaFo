#!/usr/bin/env python3
"""Complete Data Generation Pipeline.

整合 SPAR 复杂度控制的数据生成流程:
1. 从 domains_config.yaml 读取配置
2. 对每个 domain，按难度梯度生成不同复杂度的 Problem
3. 调用求解器生成 Plan
4. 输出 (problem, plan, complexity) 数据集

Usage:
    python -m data_gen.generate_dataset --domain ferry --out data/generated
    python -m data_gen.generate_dataset --all --out data/generated
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import tempfile
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
import random

import yaml
from tqdm import tqdm

from unified_planning.io import PDDLReader
from unified_planning.shortcuts import OneshotPlanner
from unified_planning.engines import PlanGenerationResultStatus

from data_gen.complexity import ComplexityCalculator
from data_gen.problem_gen.param_search import (
    ParameterSearcher, 
    get_param_specs,
    ParamSpec,
)
from data_gen.problem_gen import generators


@dataclass
class Sample:
    """A single training sample."""
    domain: str
    problem_id: str
    problem_pddl: str
    plan: List[str]
    schema_score: float
    instance_score: float
    total_score: float
    difficulty_tier: str
    params: Dict[str, Any]
    solve_time: float


def load_config(config_path: str) -> Dict[str, Any]:
    """Load domains_config.yaml."""
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def solve_problem(
    domain_path: str,
    problem_pddl: str,
    solver: str = "up-builtin",
    timeout: int = 30,
) -> Tuple[Optional[List[str]], float]:
    """Solve a problem and return (plan, solve_time).
    
    Returns (None, time) if unsolvable or timeout.
    """
    # Write problem to temp file
    with tempfile.NamedTemporaryFile('w', suffix='.pddl', delete=False) as f:
        f.write(problem_pddl)
        prob_path = f.name
    
    start_time = time.time()
    plan = None
    
    try:
        if solver == "up-builtin":
            reader = PDDLReader()
            problem = reader.parse_problem(domain_path, prob_path)
            
            with OneshotPlanner(problem_kind=problem.kind) as planner:
                result = planner.solve(problem, timeout=timeout)
                
                if result.status == PlanGenerationResultStatus.SOLVED_SATISFICING:
                    plan = []
                    for action in result.plan.actions:
                        params = " ".join(str(p) for p in action.actual_parameters)
                        plan.append(f"({action.action.name} {params})")
        else:
            # TODO: Add fast-downward, enhsp support
            pass
            
    except Exception as e:
        pass
    finally:
        os.unlink(prob_path)
    
    solve_time = time.time() - start_time
    return plan, solve_time


def generate_for_domain(
    domain_name: str,
    domain_path: str,
    generator_fn,
    target_count: int,
    difficulty_config: Dict[str, Any],
    solver_config: Dict[str, Any],
    output_dir: Path,
    base_seed: int = 42,
) -> List[Sample]:
    """Generate samples for a single domain with difficulty gradient."""
    
    # Get parameter specs
    try:
        param_specs = get_param_specs(domain_name)
    except ValueError:
        print(f"  [skip] No parameter specs for {domain_name}")
        return []
    
    searcher = ParameterSearcher(domain_path)
    
    # Calculate samples per tier
    tiers = difficulty_config["tiers"]
    tier_counts = {}
    for tier_name, tier_cfg in tiers.items():
        tier_counts[tier_name] = int(target_count * tier_cfg["ratio"])
    
    # Adjust to match exact target
    total_assigned = sum(tier_counts.values())
    if total_assigned < target_count:
        # Add remainder to medium tier
        tier_counts["medium"] = tier_counts.get("medium", 0) + (target_count - total_assigned)
    
    samples = []
    sample_id = 0
    
    for tier_name, count in tier_counts.items():
        if count == 0:
            continue
            
        tier_cfg = tiers[tier_name]
        score_min, score_max = tier_cfg["total_score_range"]
        
        print(f"    Generating {count} {tier_name} samples (score {score_min}-{score_max})...")
        
        pbar = tqdm(total=count, desc=f"      {tier_name}", unit="sample", leave=False)
        attempts = 0
        max_attempts = count * 20  # Allow many attempts for rejection sampling
        
        while len([s for s in samples if s.difficulty_tier == tier_name]) < count and attempts < max_attempts:
            attempts += 1
            seed = base_seed + sample_id * 1000 + attempts
            
            # Sample a target score within range
            target_score = random.uniform(score_min, score_max)
            
            # Search for parameters
            try:
                result = searcher.search(
                    generator_fn=generator_fn,
                    param_specs=param_specs,
                    target_score=target_score,
                    tolerance=difficulty_config["search"]["tolerance"],
                    max_iterations=difficulty_config["search"]["max_iterations"],
                    seed=seed,
                )
            except Exception as e:
                continue
            
            if not result.success and result.total_score == 0:
                continue
            
            # Check if score is in range (even if search didn't perfectly converge)
            if not (score_min <= result.total_score <= score_max):
                continue
            
            # Try to solve
            plan, solve_time = solve_problem(
                domain_path,
                result.problem_pddl,
                solver=solver_config["name"],
                timeout=solver_config["timeout"],
            )
            
            if plan is None:
                continue
            
            # Valid sample!
            sample = Sample(
                domain=domain_name,
                problem_id=f"{domain_name}-{sample_id:06d}",
                problem_pddl=result.problem_pddl,
                plan=plan,
                schema_score=result.schema_score,
                instance_score=result.instance_score,
                total_score=result.total_score,
                difficulty_tier=tier_name,
                params=result.params,
                solve_time=solve_time,
            )
            samples.append(sample)
            sample_id += 1
            pbar.update(1)
        
        pbar.close()
    
    return samples


def main():
    parser = argparse.ArgumentParser(description="Generate SPAR-guided training dataset")
    parser.add_argument("--config", default="data_gen/domains_config.yaml")
    parser.add_argument("--domain", type=str, help="Single domain to generate")
    parser.add_argument("--all", action="store_true", help="Generate for all domains")
    parser.add_argument("--out", type=str, required=True, help="Output directory")
    parser.add_argument("--samples-per-domain", type=int, default=100, help="Samples per domain")
    parser.add_argument("--seed", type=int, default=42)
    
    args = parser.parse_args()
    
    config = load_config(args.config)
    output_dir = Path(args.out)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    difficulty_config = config.get("difficulty_gradient", {
        "tiers": {
            "easy": {"ratio": 0.3, "total_score_range": [20, 40]},
            "medium": {"ratio": 0.4, "total_score_range": [40, 70]},
            "hard": {"ratio": 0.3, "total_score_range": [70, 120]},
        },
        "search": {"tolerance": 2.0, "max_iterations": 50},
        "solver": {"name": "up-builtin", "timeout": 30},
    })
    
    solver_config = difficulty_config.get("solver", {"name": "up-builtin", "timeout": 30})
    
    # Determine which domains to generate
    if args.all:
        domains_to_gen = [d["name"] for d in config["domains"]]
    elif args.domain:
        domains_to_gen = [args.domain]
    else:
        parser.error("Must specify --domain or --all")
        return
    
    all_samples = []
    
    print("="*70)
    print("SPAR-Guided Dataset Generation")
    print("="*70)
    print(f"Output: {output_dir}")
    print(f"Samples per domain: {args.samples_per_domain}")
    print(f"Domains: {len(domains_to_gen)}")
    print()
    
    for domain_name in domains_to_gen:
        # Find domain config
        domain_cfg = None
        for d in config["domains"]:
            if d["name"] == domain_name:
                domain_cfg = d
                break
        
        if domain_cfg is None:
            print(f"[skip] Domain '{domain_name}' not in config")
            continue
        
        domain_path = domain_cfg["path"]
        
        # Get generator function
        gen_fn = generators.get_generator(domain_name)
        if gen_fn is None:
            print(f"[skip] No generator for '{domain_name}'")
            continue
        
        print(f"\n[{domain_name}]")
        print(f"  Domain path: {domain_path}")
        print(f"  Stage: {domain_cfg['stage']}, Schema score: {domain_cfg['norm_score']:.2f}")
        
        samples = generate_for_domain(
            domain_name=domain_name,
            domain_path=domain_path,
            generator_fn=gen_fn,
            target_count=args.samples_per_domain,
            difficulty_config=difficulty_config,
            solver_config=solver_config,
            output_dir=output_dir,
            base_seed=args.seed,
        )
        
        print(f"  Generated: {len(samples)} samples")
        
        # Summary by tier
        for tier in ["easy", "medium", "hard"]:
            tier_samples = [s for s in samples if s.difficulty_tier == tier]
            if tier_samples:
                avg_score = sum(s.total_score for s in tier_samples) / len(tier_samples)
                avg_plan_len = sum(len(s.plan) for s in tier_samples) / len(tier_samples)
                print(f"    {tier}: {len(tier_samples)} samples, avg_score={avg_score:.1f}, avg_plan_len={avg_plan_len:.1f}")
        
        all_samples.extend(samples)
        
        # Save domain samples
        domain_out = output_dir / domain_name
        domain_out.mkdir(exist_ok=True)
        
        with open(domain_out / "samples.jsonl", "w") as f:
            for s in samples:
                f.write(json.dumps(asdict(s)) + "\n")
    
    # Save combined dataset
    print("\n" + "="*70)
    print(f"Total samples: {len(all_samples)}")
    
    with open(output_dir / "all_samples.jsonl", "w") as f:
        for s in all_samples:
            f.write(json.dumps(asdict(s)) + "\n")
    
    # Save metadata
    meta = {
        "total_samples": len(all_samples),
        "domains": list(set(s.domain for s in all_samples)),
        "difficulty_tiers": {
            tier: len([s for s in all_samples if s.difficulty_tier == tier])
            for tier in ["easy", "medium", "hard"]
        },
        "config": {
            "samples_per_domain": args.samples_per_domain,
            "seed": args.seed,
            "difficulty_gradient": difficulty_config,
        }
    }
    
    with open(output_dir / "metadata.json", "w") as f:
        json.dump(meta, f, indent=2)
    
    print(f"\nSaved to: {output_dir}")
    print("  - all_samples.jsonl")
    print("  - metadata.json")
    print("  - <domain>/samples.jsonl")


if __name__ == "__main__":
    main()
