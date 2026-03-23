#!/usr/bin/env python3
"""Checkpoint path helpers with final-first fallback semantics."""

from __future__ import annotations

import glob
import os
import re
from typing import Iterable, List, Optional, Sequence


def _step_from_name(path: str) -> int:
    base = os.path.basename(path)
    m = re.search(r"(?:final-step|step)-(\d+)\.pt$", base)
    if m:
        return int(m.group(1))
    if base == "final.pt":
        return 10**18
    return -1


def _existing(paths: Iterable[str]) -> List[str]:
    return [p for p in paths if p and os.path.exists(p)]


def resolve_checkpoint(primary: str, legacy_candidates: Optional[Sequence[str]] = None) -> str:
    """Resolve checkpoint path with deterministic fallback.

    Returns the first existing path among [primary] + legacy_candidates.
    If none exist, returns primary unchanged.
    """
    candidates = [primary]
    if legacy_candidates:
        candidates.extend(list(legacy_candidates))
    existing = _existing(candidates)
    return existing[0] if existing else primary


def resolve_project_checkpoint(
    project_root: str,
    primary: str,
    legacy_candidates: Optional[Sequence[str]] = None,
) -> str:
    """Resolve a project-relative checkpoint path and return absolute path."""
    def _to_abs(path: str) -> str:
        return path if os.path.isabs(path) else os.path.join(project_root, path)

    abs_primary = _to_abs(primary)
    abs_legacy = [_to_abs(p) for p in (legacy_candidates or [])]
    return resolve_checkpoint(abs_primary, abs_legacy)


def find_latest_checkpoint(
    ckpt_dir: str,
    *,
    prefer_final_pt: bool = True,
    allow_final_step: bool = True,
    allow_step: bool = True,
) -> str:
    """Find latest checkpoint in a directory with final-first behavior."""
    if not ckpt_dir or not os.path.isdir(ckpt_dir):
        return ""

    candidates: List[str] = []

    if prefer_final_pt:
        final_pt = os.path.join(ckpt_dir, "final.pt")
        if os.path.exists(final_pt):
            return final_pt

    if allow_final_step:
        candidates.extend(glob.glob(os.path.join(ckpt_dir, "final-step-*.pt")))
    if allow_step:
        candidates.extend(glob.glob(os.path.join(ckpt_dir, "step-*.pt")))

    if not candidates:
        return ""

    candidates.sort(key=lambda p: (_step_from_name(p), p))
    return candidates[-1]


def ensure_final_alias(src: str, dst: str) -> None:
    """Create dst by copying src if dst does not already exist."""
    if not src or not os.path.exists(src):
        raise FileNotFoundError(src)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.exists(dst):
        return
    with open(src, "rb") as fi, open(dst, "wb") as fo:
        while True:
            chunk = fi.read(1024 * 1024)
            if not chunk:
                break
            fo.write(chunk)
