#!/usr/bin/env python3
"""Safe repository cleanup utility.

Default mode is dry-run and prints grouped deletion candidates.
Use --apply to execute deletions.
"""

from __future__ import annotations

import argparse
import glob
import os
from collections import OrderedDict
from typing import Dict, Iterable, List, Set


PROTECTED_PREFIXES = (
    "UniGraph/",
    "manuscript/",
)


def _is_protected(rel_path: str) -> bool:
    norm = rel_path.replace("\\", "/")
    return any(norm.startswith(prefix) for prefix in PROTECTED_PREFIXES)


def _safe_rel(path: str, root: str) -> str:
    return os.path.relpath(path, root).replace("\\", "/")


def _glob_files(root: str, pattern: str) -> List[str]:
    abs_pattern = os.path.join(root, pattern)
    out = []
    for path in glob.glob(abs_pattern, recursive=True):
        if os.path.isfile(path):
            out.append(_safe_rel(path, root))
    return out


def _sum_size(root: str, rel_paths: Iterable[str]) -> int:
    total = 0
    for rel in rel_paths:
        abs_path = os.path.join(root, rel)
        if os.path.exists(abs_path):
            total += os.path.getsize(abs_path)
    return total


def _human_size(size_bytes: int) -> str:
    units = ["B", "KB", "MB", "GB", "TB"]
    x = float(size_bytes)
    for unit in units:
        if x < 1024 or unit == units[-1]:
            return f"{x:.2f}{unit}"
        x /= 1024
    return f"{size_bytes}B"


def collect_cleanup_candidates(root: str) -> Dict[str, List[str]]:
    groups: Dict[str, List[str]] = OrderedDict()

    groups["obsolete_source"] = [
        rel
        for rel in ["pretrain/baselines/action_lm.py"]
        if os.path.isfile(os.path.join(root, rel))
    ]

    groups["junk_root_files"] = [
        rel
        for rel in ["gmon.out", "output.log"]
        if os.path.isfile(os.path.join(root, rel))
    ]

    groups["tmp_files"] = _glob_files(root, "tmp/**/*")

    groups["python_cache"] = _glob_files(root, "**/__pycache__/*.pyc")

    groups["logs_and_stdout"] = sorted(
        set(_glob_files(root, "logs/**/*.log"))
        | set(_glob_files(root, "logs/**/*.out"))
        | set(_glob_files(root, "results/**/logs/**/*.log"))
        | set(_glob_files(root, "results/**/logs/**/*.out"))
        | set(_glob_files(root, "results/**/*.log"))
        | set(_glob_files(root, "results/**/*.out"))
    )

    groups["tensorboard_runs"] = _glob_files(root, "runs/**/events.out.tfevents.*")

    # Keep only final checkpoints, remove intermediate step checkpoints.
    step_ckpts = sorted(
        set(_glob_files(root, "results/scaling/ckpts/**/step-*.pt"))
        | set(_glob_files(root, "results/ablations/ckpts/**/step-*.pt"))
        | set(_glob_files(root, "ckpts/**/step-*.pt"))
    )
    groups["intermediate_step_checkpoints"] = step_ckpts

    # Remove duplicated legacy checkpoint names after final naming is available.
    legacy_ckpts = [
        "results/gpt2_planner/gpt2_planner.pt",
        "results/strips_hgn/strips_hgn_nsp.pt",
        "results/gnn_baseline/gnn_baseline.pt",
        "results/fair_baselines/gnn_baseline/gnn_baseline.pt",
        "results/unigraph_style_nsp/unigraph_style_nsp.pt",
        "results/unigraph_style_pretrain/unigraph_style_pretrain.pt",
    ]
    groups["legacy_named_checkpoints"] = [
        rel for rel in legacy_ckpts if os.path.isfile(os.path.join(root, rel))
    ]

    deduped_groups: Dict[str, List[str]] = OrderedDict()
    seen: Set[str] = set()
    for group, rel_paths in groups.items():
        cleaned = []
        for rel in rel_paths:
            rel_norm = rel.replace("\\", "/")
            if rel_norm in seen:
                continue
            if _is_protected(rel_norm):
                continue
            if not os.path.isfile(os.path.join(root, rel_norm)):
                continue
            cleaned.append(rel_norm)
            seen.add(rel_norm)
        deduped_groups[group] = sorted(cleaned)

    return deduped_groups


def remove_files(root: str, rel_paths: Iterable[str]) -> int:
    removed = 0
    for rel in rel_paths:
        abs_path = os.path.join(root, rel)
        if os.path.exists(abs_path) and os.path.isfile(abs_path):
            os.remove(abs_path)
            removed += 1
    return removed


def prune_empty_dirs(root: str, start_dirs: Iterable[str]) -> int:
    removed = 0
    for rel in start_dirs:
        abs_dir = os.path.join(root, rel)
        if not os.path.isdir(abs_dir):
            continue
        for dirpath, dirnames, filenames in os.walk(abs_dir, topdown=False):
            if dirnames or filenames:
                continue
            try:
                os.rmdir(dirpath)
                removed += 1
            except OSError:
                pass
    return removed


def main() -> int:
    parser = argparse.ArgumentParser(description="Safe cleanup script (default dry-run)")
    parser.add_argument("--apply", action="store_true", help="Actually delete listed files")
    parser.add_argument(
        "--group",
        type=str,
        default="",
        help="Optional comma-separated subset of groups to include",
    )
    args = parser.parse_args()

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    groups = collect_cleanup_candidates(root)

    selected = [g.strip() for g in args.group.split(",") if g.strip()] if args.group else list(groups.keys())
    unknown = sorted(set(selected) - set(groups.keys()))
    if unknown:
        print(f"Unknown groups: {', '.join(unknown)}")
        return 2

    total_files = 0
    total_bytes = 0
    print("Cleanup candidates (grouped):")
    for group in selected:
        files = groups[group]
        size = _sum_size(root, files)
        total_files += len(files)
        total_bytes += size
        print(f"\n[{group}] count={len(files)} size={_human_size(size)}")
        for rel in files[:40]:
            print(f"  - {rel}")
        if len(files) > 40:
            print(f"  ... ({len(files) - 40} more)")

    print(f"\nTotal candidates: {total_files} files, {_human_size(total_bytes)}")

    if not args.apply:
        print("\nDry-run only. Re-run with --apply to delete listed files.")
        return 0

    removed = 0
    for group in selected:
        removed += remove_files(root, groups[group])

    removed_dirs = prune_empty_dirs(root, ["logs", "results", "runs", "ckpts", "tmp", "pretrain"])

    print(f"\nDeleted files: {removed}")
    print(f"Pruned empty dirs: {removed_dirs}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
