#!/usr/bin/env python3
"""
Planning Evaluation Plotting Script.

Thin script wrapper; plotting implementation lives in plots/planning_analysis.py.

Usage:
    python -m scripts.plot_planning_analysis \
      --eval-results results/planning/eval_results_canonical.json \
      --output plots/planning/
"""

import argparse
import os
import sys

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from plots.config import load_config
from plots.planning_analysis import generate_all_planning_plots


def main():
    parser = argparse.ArgumentParser(description="Planning Evaluation Plotting")
    parser.add_argument(
        "--eval-results",
        type=str,
        default="results/planning/eval_results_canonical.json",
        help="Path to planning evaluation results JSON",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="plots/planning",
        help="Output directory for planning figures",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Optional YAML config path (plots/config.py PlotConfig fields)",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=180,
        help="Figure DPI",
    )
    parser.add_argument(
        "--format",
        type=str,
        default="png",
        choices=["png", "pdf", "svg"],
        help="Figure file format",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    cfg.output_dir = args.output
    cfg.figure_dpi = args.dpi
    cfg.figure_format = args.format

    out_dir = cfg.resolve_path(cfg.output_dir)
    os.makedirs(out_dir, exist_ok=True)

    print(f"Loading planning results from: {args.eval_results}")
    outputs = generate_all_planning_plots(args.eval_results, cfg, out_dir)

    if not outputs:
        print("No planning figures generated.")
        return

    print("\nGenerated files:")
    for p in outputs:
        print(f"  - {p}")


if __name__ == "__main__":
    main()
