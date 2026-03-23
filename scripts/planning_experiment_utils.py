#!/usr/bin/env python3
"""Shared helpers for revision-planning experiments."""

import os
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import torch

from pretrain.planning.heuristics import GoalCountHeuristic, PlanGFMHeuristic, PlanGraphNSPHeuristic
from pretrain.planning.planner import GraphGuidedPlanner
from scripts.eval_planning import load_plangfm_model
from scripts.checkpoint_utils import resolve_checkpoint
from scripts.planning_eval_config import add_budget_preset_arg


DEFAULT_HEURISTICS = ["goalcount", "strips_hgn_pg", "gpt2_nsp_pg", "unigraph_style_nsp_pg", "plangfm"]
HEURISTIC_LABELS = {
    "goalcount": "A* + Goal Count",
    "gpt2_nsp_pg": "A* + GPT2 NSP (PlanGraph)",
    "strips_hgn_pg": "A* + STRIPS-HGN NSP (PlanGraph)",
    "unigraph_style_nsp_pg": "A* + UniGraph-style NSP (PlanGraph)",
    "plangfm": "A* + PlanGFM (base)",
}


def add_shared_planning_args(parser) -> None:
    add_budget_preset_arg(parser)
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="results/scaling/ckpts/scale_base/final-step-0030000.pt",
        help="Path to PlanGFM checkpoint",
    )
    parser.add_argument(
        "--schema-cache",
        type=str,
        default="pretrain/cache/schema_embeddings_BAAI_bge-m3+output_lora_planning_shared.pt",
        help="Schema cache path for PlanGFM (shared-aware planning cache)",
    )
    parser.add_argument(
        "--gpt2-nsp-checkpoint",
        type=str,
        default="results/gpt2_planner/final.pt",
        help="Path to GPT2 NSP baseline checkpoint",
    )
    parser.add_argument(
        "--strips-hgn-checkpoint",
        type=str,
        default="results/strips_hgn/final.pt",
        help="Path to STRIPS-HGN NSP baseline checkpoint",
    )
    parser.add_argument(
        "--unigraph-style-nsp-checkpoint",
        type=str,
        default="results/unigraph_style_nsp/final.pt",
        help="Path to UniGraph-style NSP baseline checkpoint",
    )
    parser.add_argument("--device", type=str, default="cuda:0", help="Model device")
    parser.add_argument("--nsp-neg-sample-ratio", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--neural-scoring-mode",
        type=str,
        default="mixed",
        choices=["pg_only", "pg_traj_min", "mixed"],
        help="Scoring mode for neural plan-graph heuristics",
    )
    parser.add_argument("--plangfm-n-trajectories", type=int, default=25)
    parser.add_argument("--plangfm-max-rollout-steps", type=int, default=100)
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
        "--heuristics",
        type=str,
        default=",".join(DEFAULT_HEURISTICS),
        help="Comma-separated heuristic keys",
    )


def parse_heuristic_keys(spec: str, allowed: Optional[Sequence[str]] = None) -> List[str]:
    keys = [item.strip() for item in spec.split(",") if item.strip()]
    if allowed is not None:
        disallowed = sorted(set(keys) - set(allowed))
        if disallowed:
            raise ValueError(f"Unsupported heuristics: {', '.join(disallowed)}")
    return keys


def build_heuristics(args, allowed: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    keys = parse_heuristic_keys(args.heuristics, allowed=allowed)
    heuristics: Dict[str, Any] = {}

    gpt2_model = None
    strips_hgn_model = None
    plangfm_model = None
    text_encoder = None
    use_state_cache = not args.disable_cross_problem_state_cache

    if "goalcount" in keys:
        heuristics[HEURISTIC_LABELS["goalcount"]] = GoalCountHeuristic()

    if "gpt2_nsp_pg" in keys:
        if not args.gpt2_nsp_checkpoint:
            raise ValueError("--gpt2-nsp-checkpoint is required for gpt2_nsp_pg")
        from pretrain.baselines.gpt2_planner import GPT2PlannerSimple

        gpt2_ckpt = resolve_checkpoint(
            args.gpt2_nsp_checkpoint,
            ["results/gpt2_planner/gpt2_planner.pt"],
        )
        checkpoint = torch.load(gpt2_ckpt, map_location=args.device)
        config = checkpoint.get("config", {})
        gpt2_model = GPT2PlannerSimple(
            model_name=config.get("model_name", "gpt2"),
            hidden_dim=config.get("hidden_dim", 256),
            freeze_backbone=True,
        ).to(args.device)
        gpt2_model.load_state_dict(checkpoint["model_state_dict"], strict=False)
        gpt2_model.eval()
        heuristics[HEURISTIC_LABELS["gpt2_nsp_pg"]] = PlanGraphNSPHeuristic(
            gpt2_model,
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

    if "strips_hgn_pg" in keys:
        if not args.strips_hgn_checkpoint:
            raise ValueError("--strips-hgn-checkpoint is required for strips_hgn_pg")
        from pretrain.baselines.strips_hgn_nsp import STRIPSHGNforNSP

        strips_ckpt = resolve_checkpoint(
            args.strips_hgn_checkpoint,
            ["results/strips_hgn/strips_hgn_nsp.pt"],
        )
        checkpoint = torch.load(strips_ckpt, map_location=args.device)
        config = checkpoint.get("config", {})
        strips_hgn_model = STRIPSHGNforNSP(
            hidden_dim=config.get("hidden_dim", 128),
            num_message_passing_steps=config.get("num_message_passing_steps", 5),
        ).to(args.device)
        strips_hgn_model.load_state_dict(checkpoint["model_state_dict"])
        strips_hgn_model.eval()
        heuristics[HEURISTIC_LABELS["strips_hgn_pg"]] = PlanGraphNSPHeuristic(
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

    if "unigraph_style_nsp_pg" in keys:
        if not args.unigraph_style_nsp_checkpoint:
            raise ValueError("--unigraph-style-nsp-checkpoint is required for unigraph_style_nsp_pg")
        from pretrain.baselines.unigraph_style_nsp import load_unigraph_style_nsp_model

        unigraph_ckpt = resolve_checkpoint(
            args.unigraph_style_nsp_checkpoint,
            ["results/unigraph_style_nsp/unigraph_style_nsp.pt"],
        )
        unigraph_style_model = load_unigraph_style_nsp_model(
            unigraph_ckpt,
            device=args.device,
        )
        heuristics[HEURISTIC_LABELS["unigraph_style_nsp_pg"]] = PlanGraphNSPHeuristic(
            unigraph_style_model,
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

    if "plangfm" in keys:
        if not args.checkpoint:
            raise ValueError("--checkpoint is required for plangfm")
        plangfm_ckpt = resolve_checkpoint(
            args.checkpoint,
            ["results/scaling/ckpts/scale_base/step-0028000.pt"],
        )
        plangfm_model, text_encoder = load_plangfm_model(
            plangfm_ckpt,
            args.device,
            schema_cache_path=args.schema_cache,
        )
        heuristics[HEURISTIC_LABELS["plangfm"]] = PlanGFMHeuristic(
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

    return heuristics


def run_planner(domain_file: str, problem_file: str, heuristic: Any, timeout: float, max_nodes: int = 50000) -> Dict[str, Any]:
    planner = GraphGuidedPlanner(heuristic=heuristic, timeout=timeout, max_nodes=max_nodes)
    result = planner.solve(domain_file, problem_file)
    return {
        "problem": os.path.basename(problem_file),
        "success": bool(result.success),
        "plan": list(result.plan),
        "plan_length": int(result.plan_length),
        "nodes_expanded": int(result.nodes_expanded),
        "nodes_generated": int(result.nodes_generated),
        "parse_time": float(result.parse_time),
        "prep_time": float(result.prep_time),
        "search_time": float(result.search_time),
        "wall_time": float(result.wall_time),
        "heuristic_calls": int(result.heuristic_calls),
        "state_cache_hit": bool(result.state_cache_hit),
        "prep_details": dict(result.prep_details),
        "error": result.error,
    }


def aggregate_runs(details: Iterable[Dict[str, Any]]) -> Dict[str, float]:
    rows = list(details)
    total = len(rows)
    successes = [row for row in rows if row.get("success")]
    success_count = len(successes)
    total_nodes = sum(float(row.get("nodes_expanded", 0.0)) for row in rows)
    total_parse = sum(float(row.get("parse_time", 0.0)) for row in rows)
    total_prep = sum(float(row.get("prep_time", 0.0)) for row in rows)
    total_time = sum(float(row.get("search_time", 0.0)) for row in rows)
    total_wall = sum(float(row.get("wall_time", 0.0)) for row in rows)
    total_length = sum(float(row.get("plan_length", 0.0)) for row in successes)
    state_cache_hits = sum(int(bool(row.get("state_cache_hit", False))) for row in rows)
    return {
        "n_problems": total,
        "total_successes": success_count,
        "success_rate": success_count / total if total else 0.0,
        "avg_nodes_expanded": total_nodes / total if total else 0.0,
        "avg_parse_time": total_parse / total if total else 0.0,
        "avg_prep_time": total_prep / total if total else 0.0,
        "avg_search_time": total_time / total if total else 0.0,
        "avg_wall_time": total_wall / total if total else 0.0,
        "avg_plan_length": total_length / success_count if success_count else 0.0,
        "state_cache_hit_problems": state_cache_hits,
        "state_cache_hit_rate": state_cache_hits / total if total else 0.0,
    }


def resolve_problem_files(problems_dir: str, n_problems: Optional[int] = None) -> List[str]:
    files = sorted(
        os.path.join(problems_dir, name)
        for name in os.listdir(problems_dir)
        if name.endswith(".pddl")
    )
    if n_problems is not None:
        files = files[:n_problems]
    return files
