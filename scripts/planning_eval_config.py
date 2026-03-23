#!/usr/bin/env python3
"""Shared planning-evaluation presets and merge metadata helpers."""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Dict, Iterable, List, Optional


DEFAULT_BUDGET_PRESET = "default"
FAIR_HIGHEST_REGIME_BUDGET_PRESET = "fair_highest_regime"

PLANNING_BUDGET_PRESETS: Dict[str, Dict[str, float]] = {
    DEFAULT_BUDGET_PRESET: {},
    FAIR_HIGHEST_REGIME_BUDGET_PRESET: {
        "timeout": 60.0,
        "prepare_timeout": 70.0,
        "plan_graph_timeout": 30.0,
        "trajectory_timeout": 35.0,
    },
}

FAIR_HIGHEST_REGIME_TARGETS: Dict[str, List[str]] = {
    "canonical": ["uav_large"],
    "shared": ["uav_large_shared"],
    "online_shift": ["uav_extreme"],
    "schema_versioning": ["uav_extreme"],
}


def add_budget_preset_arg(parser) -> None:
    parser.add_argument(
        "--budget-preset",
        type=str,
        default=DEFAULT_BUDGET_PRESET,
        choices=sorted(PLANNING_BUDGET_PRESETS.keys()),
        help="Named planning-budget preset. Non-default presets override timeout-related flags.",
    )


def apply_budget_preset_to_args(args) -> Dict[str, float]:
    preset_name = getattr(args, "budget_preset", DEFAULT_BUDGET_PRESET)
    preset = dict(PLANNING_BUDGET_PRESETS.get(preset_name, {}))
    for key, value in preset.items():
        if hasattr(args, key):
            setattr(args, key, value)
    return preset


def extract_budget_config(args) -> Dict[str, Any]:
    config: Dict[str, Any] = {
        "budget_preset": getattr(args, "budget_preset", DEFAULT_BUDGET_PRESET),
    }
    for key in ("timeout", "prepare_timeout", "plan_graph_timeout", "trajectory_timeout"):
        if hasattr(args, key):
            config[key] = getattr(args, key)
    return config


def _normalize_domains(domains: Optional[Iterable[str]]) -> List[str]:
    if domains is None:
        return []
    return [str(item) for item in domains]


def attach_partial_rerun_metadata(
    config: Dict[str, Any],
    metadata_tag: str,
    partial_config: Dict[str, Any],
    domains: Optional[Iterable[str]] = None,
) -> Dict[str, Any]:
    merged = deepcopy(config)
    partial_reruns = deepcopy(merged.get("partial_reruns", {}))
    payload = deepcopy(partial_config)
    normalized_domains = _normalize_domains(domains)
    if normalized_domains:
        payload["domains"] = normalized_domains
    partial_reruns[metadata_tag] = payload
    merged["partial_reruns"] = partial_reruns
    return merged
