#!/usr/bin/env python3
"""
Domain Difficulty Analysis Plotting Script for PlanGFM.

Generates publication-ready figures showing the relationship between
domain difficulty and model NSP loss performance.

Usage:
    python -m scripts.plot_complexity_analysis \
      --eval-results results/per_domain_eval.json \
      --domains-config data_gen/domains_config.yaml \
      --output plots/complexity/
"""
import argparse
import glob
import os
import sys

# Add project root to path so this script works both with
# `python -m scripts.plot_complexity_analysis` and direct execution.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from plots.loss_analysis import generate_all_loss_outputs


def main():
    parser = argparse.ArgumentParser(description="Domain Difficulty Analysis Plotting")
    parser.add_argument("--eval-results", type=str, required=True, 
                       help="Path to evaluation results JSON")
    parser.add_argument("--domains-config", type=str, 
                       default="data_gen/domains_config.yaml",
                       help="Path to domains configuration")
    parser.add_argument("--output", type=str, default="plots/complexity/",
                       help="Output directory for plots")
    args = parser.parse_args()

    if not os.path.exists(args.eval_results):
        print(f"[Error] eval-results not found: {args.eval_results}")
        candidates = sorted(glob.glob("results/per_domain_eval*.json"))
        if candidates:
            print("Available per-domain eval files:")
            for p in candidates:
                print(f"  - {p}")
        return 1

    outputs = generate_all_loss_outputs(
        eval_results_path=args.eval_results,
        domains_config_path=args.domains_config,
        output_dir=args.output,
    )
    if outputs:
        print(f"\nAll plots saved to: {args.output}")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
