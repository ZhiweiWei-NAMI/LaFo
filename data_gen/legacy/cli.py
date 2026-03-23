"""SPAR-Guided PDDL Data Generation CLI.

Pipeline:
1. Python 随机生成 PDDL Problem
2. 计算 SPAR 复杂度分数 (rejection sampling)
3. 调用求解器生成 Plan (ground truth)
"""
import argparse
import os
from typing import List, Optional

from data_gen.problem_gen.generator import (
    TierConfig,
    GeneratorConfig,
    generate_training_data,
)
from data_gen.problem_gen.domains import get_generator, GENERATORS


def cmd_generate(args):
    """Generate training data for a domain using SPAR-guided sampling."""
    
    # Get generator for domain
    try:
        generator = get_generator(args.domain, args.domain_path)
    except ValueError as e:
        print(f"Error: {e}")
        print(f"Available domains: {list(GENERATORS.keys())}")
        return
    
    # Build tier configs
    tiers = []
    if args.tier1 > 0:
        tiers.append(TierConfig(
            name="Tier1_Semantic",
            min_score=0.0,
            max_score=5.0,
            target_count=args.tier1,
        ))
    if args.tier2 > 0:
        tiers.append(TierConfig(
            name="Tier2_Constraint", 
            min_score=5.0,
            max_score=10.0,
            target_count=args.tier2,
        ))
    if args.tier3 > 0:
        tiers.append(TierConfig(
            name="Tier3_Coupling",
            min_score=10.0,
            max_score=100.0,
            target_count=args.tier3,
        ))
    
    if not tiers:
        print("Error: At least one tier must have target_count > 0")
        return
    
    config = GeneratorConfig(
        solver=args.solver,
        solver_timeout=args.timeout,
        max_attempts_per_sample=args.max_attempts,
    )
    
    generate_training_data(
        generator=generator,
        tiers=tiers,
        config=config,
        output_dir=os.path.abspath(args.out),
    )


def cmd_list_domains(args):
    """List available domain generators."""
    print("Available domain generators:")
    for name in sorted(GENERATORS.keys()):
        print(f"  - {name}")


def cmd_test_generator(args):
    """Test a generator by generating a few problems."""
    generator = get_generator(args.domain, args.domain_path)
    
    print(f"Testing generator for: {args.domain}")
    print(f"Domain path: {args.domain_path}")
    print()
    
    for seed in range(3):
        print(f"--- Problem {seed} ---")
        problem_pddl, params, metrics, score = generator.generate_with_complexity(seed)
        print(f"Params: {params}")
        print(f"Complexity Score: {score:.2f}")
        print(f"PDDL:\n{problem_pddl[:500]}...")
        print()


def main():
    p = argparse.ArgumentParser(
        description="SPAR-Guided PDDL Data Generation"
    )
    sub = p.add_subparsers(dest="cmd", required=True)
    
    # Generate training data
    gen = sub.add_parser(
        "generate",
        help="Generate training data using SPAR-guided sampling"
    )
    gen.add_argument(
        "--domain",
        type=str,
        required=True,
        help="Domain name (e.g., ferry, gripper, zenotravel)"
    )
    gen.add_argument(
        "--domain-path",
        type=str,
        required=True,
        help="Path to domain.pddl file"
    )
    gen.add_argument(
        "--out",
        type=str,
        required=True,
        help="Output directory"
    )
    gen.add_argument(
        "--tier1",
        type=int,
        default=0,
        help="Target samples for Tier 1 (score < 5.0)"
    )
    gen.add_argument(
        "--tier2",
        type=int,
        default=0,
        help="Target samples for Tier 2 (5.0 <= score <= 10.0)"
    )
    gen.add_argument(
        "--tier3",
        type=int,
        default=0,
        help="Target samples for Tier 3 (score > 10.0)"
    )
    gen.add_argument(
        "--solver",
        type=str,
        choices=["up-builtin", "fast-downward", "enhsp"],
        default="up-builtin",
        help="Solver to use for plan generation"
    )
    gen.add_argument(
        "--timeout",
        type=int,
        default=30,
        help="Solver timeout in seconds"
    )
    gen.add_argument(
        "--max-attempts",
        type=int,
        default=100,
        help="Max attempts per sample (rejection sampling)"
    )
    gen.set_defaults(func=cmd_generate)
    
    # List available domains
    list_cmd = sub.add_parser(
        "list",
        help="List available domain generators"
    )
    list_cmd.set_defaults(func=cmd_list_domains)
    
    # Test a generator
    test = sub.add_parser(
        "test",
        help="Test a generator by generating sample problems"
    )
    test.add_argument(
        "--domain",
        type=str,
        required=True,
        help="Domain name"
    )
    test.add_argument(
        "--domain-path",
        type=str,
        required=True,
        help="Path to domain.pddl"
    )
    test.set_defaults(func=cmd_test_generator)
    
    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
