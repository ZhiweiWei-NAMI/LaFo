#!/usr/bin/env python3
"""Unified single-experiment runner.

Examples:
  python scripts/run_experiment.py --list
  python scripts/run_experiment.py --stage train --exp-id baseline_gpt2 --device cuda:0
  python scripts/run_experiment.py --stage eval --exp-id planning_canonical --run-id smoke --dry-run
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from datetime import datetime
from typing import Dict, List

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, PROJECT_ROOT)

from scripts.experiment_registry import REGISTRY


def _format_paths(paths: List[str], run_suffix: str) -> List[str]:
    return [p.format(run_suffix=run_suffix) for p in paths]


def _print_registry() -> None:
    print("Available experiments:")
    for stage in ["train", "eval", "plot"]:
        print(f"\n[{stage}]")
        for exp_id in sorted(REGISTRY.get(stage, {}).keys()):
            desc = REGISTRY[stage][exp_id].get("description", "")
            print(f"  - {exp_id}: {desc}")


def _check_overwrite(outputs: List[str]) -> List[str]:
    existing = []
    for path in outputs:
        if os.path.exists(path):
            existing.append(path)
    return existing


def _run_commands(commands: List[str], cwd: str, dry_run: bool) -> int:
    for idx, cmd in enumerate(commands, start=1):
        print(f"\n[{idx}/{len(commands)}] {cmd}")
        if dry_run:
            continue
        proc = subprocess.run(cmd, shell=True, cwd=cwd)
        if proc.returncode != 0:
            print(f"Command failed with exit code {proc.returncode}")
            return proc.returncode
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Unified single-experiment runner")
    parser.add_argument("--stage", choices=["train", "eval", "plot"], help="Experiment stage")
    parser.add_argument("--exp-id", type=str, help="Experiment ID (single run)")
    parser.add_argument("--device", type=str, default="cuda:0", help="Device string for commands")
    parser.add_argument(
        "--run-id",
        type=str,
        default="canonical",
        help="Run identifier; non-canonical values append _<run_id> to output file templates",
    )
    parser.add_argument("--resume", action="store_true", help="Enable resume mode for train commands")
    parser.add_argument("--dry-run", action="store_true", help="Print resolved commands and outputs")
    parser.add_argument(
        "--no-overwrite",
        dest="no_overwrite",
        action="store_true",
        default=True,
        help="Do not overwrite existing outputs (default true)",
    )
    parser.add_argument(
        "--overwrite",
        dest="no_overwrite",
        action="store_false",
        help="Allow overwriting existing outputs",
    )
    parser.add_argument("--list", action="store_true", help="List all stage/exp-id pairs")
    args = parser.parse_args()

    project_root = PROJECT_ROOT

    if args.list:
        _print_registry()
        return 0

    if not args.stage or not args.exp_id:
        parser.error("--stage and --exp-id are required unless --list is used")

    stage_bucket: Dict[str, Dict[str, object]] = REGISTRY.get(args.stage, {})
    if args.exp_id not in stage_bucket:
        available = ", ".join(sorted(stage_bucket.keys()))
        raise SystemExit(f"Unknown exp-id '{args.exp_id}' for stage '{args.stage}'. Available: {available}")

    spec = stage_bucket[args.exp_id]
    run_suffix = "" if args.run_id in ("", "canonical") else f"_{args.run_id}"
    resume_flag = "--resume" if args.resume else ""

    fmt_ctx = {
        "python": sys.executable,
        "project_root": project_root,
        "device": args.device,
        "run_id": args.run_id,
        "run_suffix": run_suffix,
        "resume_flag": resume_flag,
        "timestamp": datetime.now().strftime("%Y%m%d_%H%M%S"),
    }

    outputs = _format_paths(spec.get("outputs", []), run_suffix=run_suffix)
    commands = [c.format(**fmt_ctx).strip() for c in spec.get("commands", [])]

    print(f"Stage: {args.stage}")
    print(f"Experiment: {args.exp_id}")
    print(f"Description: {spec.get('description', '')}")
    print(f"Run ID: {args.run_id}")
    print(f"Device: {args.device}")
    print(f"No-overwrite: {args.no_overwrite}")

    if outputs:
        print("\nExpected outputs:")
        for p in outputs:
            print(f"  - {p}")

    existing = _check_overwrite(outputs)
    if existing and args.no_overwrite and not args.resume:
        print("\nRefusing to overwrite existing outputs:")
        for p in existing:
            print(f"  - {p}")
        print("Use --overwrite or set a different --run-id.")
        return 2

    print("\nResolved commands:")
    for c in commands:
        print(f"  {c}")

    return _run_commands(commands, cwd=project_root, dry_run=args.dry_run)


if __name__ == "__main__":
    raise SystemExit(main())
