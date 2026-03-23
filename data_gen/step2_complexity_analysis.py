#!/usr/bin/env python3
"""Step 2: Compute complexity scores and assign stages.

Uses your original 9-dim metrics with specified weights.
Applies log normalization to get scores in [0, ~20] range.

Output: data_gen/step2_complexity_report.txt
"""
import os
import sys
import math
import tempfile
from typing import Dict, List, Tuple, Any
from dataclasses import dataclass

from unified_planning.io import PDDLReader
from unified_planning.model import Problem, FNode


# ============================================================================
# Your original 9-dim weights (from task description)
# ============================================================================
WEIGHTS = {
    "N_actions": 1.0,
    "N_types": 0.5,
    "N_predicates": 0.5,
    "N_functions": 1.0,
    "Avg_Preconditions": 1.2,
    "Avg_Effects": 1.2,
    "Interdependency_Score": 2.0,
    "Action_Coupling": 2.5,
    "Numeric_Usage": 3.0,
}


@dataclass
class Metrics:
    n_actions: int
    n_types: int
    n_predicates: int
    n_functions: int
    avg_preconditions: float
    avg_effects: float
    interdependency_score: float
    action_coupling: int
    numeric_usage: int


# Low-altitude mappings (kept for reference)
LOW_ALTITUDE_MAPPING = {
    "zenotravel": "UAV hub-to-hub transport with fuel management",
    "rovers": "Inspection missions with sensor operations",
    "logistics00": "Multi-tier delivery network (feeder-last mile)",
    "logistics98": "Multi-tier delivery network (feeder-last mile)",
    "transport-opt11-strips": "Capacity-limited logistics UAVs",
    "transport-sat11-strips": "Capacity-limited logistics UAVs",
    "driverlog": "Operator-UAV binding and control station link",
    "depot": "Vertiport cargo sorting and loading",
    "elevators-opt11-strips": "Layered airspace altitude transitions",
    "elevators-sat11-strips": "Layered airspace altitude transitions",
    "tpp": "Emergency resource collection missions",
    "visitall-opt11-strips": "Agricultural coverage / survey missions",
    "visitall-sat11-strips": "Agricultural coverage / survey missions",
    "mprime": "Extreme range planning with tight resources",
    "satellite": "Observation window scheduling",
    "parking-opt11-strips": "Dense vertiport parking slot scheduling",
    "parking-sat11-strips": "Dense vertiport parking slot scheduling",
    "floortile-opt11-strips": "Multi-UAV formation operations",
    "floortile-sat11-strips": "Multi-UAV formation operations",
    "storage": "Landing pad storage area management",
    "ferry": "Simple point-to-point UAV transport",
    "gripper": "Cargo pickup/release operations",
    "blocks": "Sequential task planning basics",
    "grid": "Grid-based navigation",
    "hanoi": "Sequential constraint reasoning",
}


def load_usable_domains_from_step1(step1_file: str) -> List[Tuple[str, str, str]]:
    """Read usable domains from step1 scan results."""
    usable = []
    in_usable_section = False
    
    with open(step1_file, "r", encoding="utf-8") as f:
        for line in f:
            raw_line = line  # Keep original for checking indentation
            if "USABLE DOMAINS" in line:
                in_usable_section = True
                continue
            if in_usable_section:
                # Skip separator lines
                if line.strip().startswith("-") or line.strip().startswith("="):
                    continue
                # Check for indented domain lines (start with spaces)
                if raw_line.startswith("  ") and line.strip():
                    parts = line.split()
                    if len(parts) >= 2:
                        name = parts[0]
                        path = parts[1]
                        mapping = LOW_ALTITUDE_MAPPING.get(name, "Unknown")
                        usable.append((name, path, mapping))
    
    return usable


def parse_domain(domain_path: str) -> Problem:
    """Parse domain with minimal problem."""
    problem_pddl = """(define (problem minimal)
  (:domain dummy)
  (:objects )
  (:init )
  (:goal (and ))
)"""
    with tempfile.NamedTemporaryFile("w", suffix=".pddl", delete=False) as tf:
        tf.write(problem_pddl)
        tf.flush()
        tmp_path = tf.name
    
    try:
        reader = PDDLReader()
        problem = reader.parse_problem(domain_path, tmp_path)
    finally:
        os.unlink(tmp_path)
    
    return problem


def compute_metrics(problem: Problem) -> Metrics:
    """Compute 9-dim metrics for a problem/domain."""
    # Get actions
    acts_attr = getattr(problem, "actions", None)
    if callable(acts_attr):
        actions = list(acts_attr())
    elif acts_attr is not None:
        actions = list(acts_attr)
    else:
        actions = []
    
    n_actions = len(actions)
    
    # Get fluents
    fluents = getattr(problem, "fluents", None)
    if fluents is None:
        fluents = []
    elif isinstance(fluents, dict):
        fluents = list(fluents.values())
    else:
        try:
            fluents = list(fluents)
        except:
            fluents = []
    
    # Count predicates vs functions
    n_predicates = 0
    n_functions = 0
    for fl in fluents:
        ftype = getattr(fl, "type", None) or getattr(fl, "value_type", None)
        is_bool = getattr(ftype, "is_bool_type", None)
        if callable(is_bool) and is_bool():
            n_predicates += 1
        else:
            n_functions += 1
    
    numeric_usage = 1 if n_functions > 0 else 0
    
    # Count types
    types_attr = getattr(problem, "user_types", None)
    if types_attr is None:
        types_attr = getattr(problem, "types", None)
    n_types = len(list(types_attr)) if types_attr else 0
    
    # Analyze actions for preconditions, effects, predicate usage
    total_pre = 0
    total_eff = 0
    total_pred_uses = 0
    
    precond_preds_by_action = {}
    effect_preds_by_action = {}
    
    for a in actions:
        # Preconditions
        pres = getattr(a, "preconditions", None)
        if pres is None:
            pre_single = getattr(a, "precondition", None)
            pres = [pre_single] if pre_single else []
        else:
            pres = list(pres) if hasattr(pres, "__iter__") else []
        
        pre_preds = set()
        for expr in pres:
            count, preds = _count_atoms(expr)
            total_pre += count
            total_pred_uses += count
            pre_preds.update(preds)
        precond_preds_by_action[a.name] = pre_preds
        
        # Effects
        effs = getattr(a, "effects", None)
        eff_preds = set()
        if effs:
            try:
                eff_list = list(effs)
                total_eff += len(eff_list)
                for eff in eff_list:
                    fluent_exp = getattr(eff, "fluent", None)
                    if isinstance(fluent_exp, FNode) and fluent_exp.is_fluent_exp():
                        fl = fluent_exp.fluent()
                        ftype = getattr(fl, "type", None) or getattr(fl, "value_type", None)
                        is_bool = getattr(ftype, "is_bool_type", None)
                        if callable(is_bool) and is_bool():
                            eff_preds.add(fl.name)
                            total_pred_uses += 1
            except:
                pass
        effect_preds_by_action[a.name] = eff_preds
    
    avg_pre = total_pre / n_actions if n_actions > 0 else 0.0
    avg_eff = total_eff / n_actions if n_actions > 0 else 0.0
    interdep = total_pred_uses / n_predicates if n_predicates > 0 else 0.0
    
    # Action coupling
    coupling = 0
    for a_name, eff_preds in effect_preds_by_action.items():
        if not eff_preds:
            continue
        for b_name, pre_preds in precond_preds_by_action.items():
            if a_name != b_name and eff_preds & pre_preds:
                coupling += 1
    
    return Metrics(
        n_actions=n_actions,
        n_types=n_types,
        n_predicates=n_predicates,
        n_functions=n_functions,
        avg_preconditions=avg_pre,
        avg_effects=avg_eff,
        interdependency_score=interdep,
        action_coupling=coupling,
        numeric_usage=numeric_usage,
    )


def _count_atoms(expr) -> Tuple[int, set]:
    """Count boolean atoms in expression and collect predicate names."""
    if not isinstance(expr, FNode):
        return 0, set()
    
    count = 0
    preds = set()
    stack = [expr]
    
    while stack:
        node = stack.pop()
        if not isinstance(node, FNode):
            continue
        
        if node.is_fluent_exp():
            fl = node.fluent()
            ftype = getattr(fl, "type", None) or getattr(fl, "value_type", None)
            is_bool = getattr(ftype, "is_bool_type", None)
            if callable(is_bool) and is_bool():
                count += 1
                preds.add(fl.name)
            continue
        
        for child in node.args:
            stack.append(child)
    
    return count, preds


def compute_raw_score(m: Metrics) -> float:
    """Compute raw weighted score."""
    return (
        WEIGHTS["N_actions"] * m.n_actions +
        WEIGHTS["N_types"] * m.n_types +
        WEIGHTS["N_predicates"] * m.n_predicates +
        WEIGHTS["N_functions"] * m.n_functions +
        WEIGHTS["Avg_Preconditions"] * m.avg_preconditions +
        WEIGHTS["Avg_Effects"] * m.avg_effects +
        WEIGHTS["Interdependency_Score"] * m.interdependency_score +
        WEIGHTS["Action_Coupling"] * m.action_coupling +
        WEIGHTS["Numeric_Usage"] * m.numeric_usage
    )


def normalize_score(raw: float, min_raw: float, max_raw: float) -> float:
    """Normalize score using linear mapping to [2, 15] range.
    
    Maps min_raw -> 2.0, max_raw -> 15.0
    This ensures reasonable distribution across stages.
    """
    if max_raw == min_raw:
        return 8.0  # middle of range
    return 2.0 + (raw - min_raw) / (max_raw - min_raw) * 13.0


def assign_stage(score_norm: float, has_numeric: bool) -> int:
    """Assign curriculum stage based on normalized score.
    
    Stage 1 (Semantic Alignment): score < 5.0, no numeric
    Stage 2 (Constraint Reasoning): 5.0 <= score <= 10.0, or has numeric
    Stage 3 (Deep Coupling): score > 10.0
    """
    if score_norm < 5.0:
        return 1
    elif score_norm <= 10.0:
        return 2
    else:
        return 3


def assign_instances(stage: int) -> int:
    """Assign instance count by stage."""
    if stage == 1:
        return 150
    elif stage == 2:
        return 120
    else:
        return 80


def main():
    step1_file = "data_gen/step1_domain_scan.txt"
    output_file = "data_gen/step2_complexity_report.txt"
    
    # Load usable domains from step1 results
    print("Loading usable domains from step1 results...")
    usable_domains = load_usable_domains_from_step1(step1_file)
    print(f"Found {len(usable_domains)} usable domains\n")
    
    # First pass: compute raw scores
    print("Step 2: Computing complexity scores...")
    print()
    
    raw_results = []
    for name, path, mapping in usable_domains:
        print(f"  Analyzing {name}...", end=" ", flush=True)
        try:
            problem = parse_domain(path)
            metrics = compute_metrics(problem)
            raw_score = compute_raw_score(metrics)
            raw_results.append({
                "name": name,
                "path": path,
                "mapping": mapping,
                "metrics": metrics,
                "raw_score": raw_score,
            })
            print(f"✓ raw={raw_score:.1f}")
        except Exception as e:
            print(f"✗ {e}")
    
    # Compute min/max for normalization
    raw_scores = [r["raw_score"] for r in raw_results]
    min_raw = min(raw_scores)
    max_raw = max(raw_scores)
    
    print(f"\nRaw score range: [{min_raw:.1f}, {max_raw:.1f}]")
    
    # Second pass: normalize and assign stages
    results = []
    for r in raw_results:
        norm_score = normalize_score(r["raw_score"], min_raw, max_raw)
        stage = assign_stage(norm_score, r["metrics"].numeric_usage == 1)
        instances = assign_instances(stage)
        
        results.append({
            **r,
            "norm_score": norm_score,
            "stage": stage,
            "instances": instances,
        })
        print(f"  {r['name']}: norm={norm_score:.2f}, Stage={stage}")
    
    # Sort by stage, then by norm_score
    results.sort(key=lambda r: (r["stage"], r["norm_score"]))
    
    # Write report
    with open(output_file, "w", encoding="utf-8") as f:
        f.write("=" * 120 + "\n")
        f.write("STEP 2: COMPLEXITY ANALYSIS REPORT\n")
        f.write("=" * 120 + "\n\n")
        
        f.write("WEIGHTS USED (from task description):\n")
        for k, v in WEIGHTS.items():
            f.write(f"  {k}: {v}\n")
        f.write("\n")
        f.write(f"NORMALIZATION: linear mapping [{min_raw:.1f}, {max_raw:.1f}] -> [2.0, 15.0]\n")
        f.write("STAGE THRESHOLDS: <5.0 = Stage1, 5.0-10.0 = Stage2, >10.0 = Stage3\n")
        f.write("\n")
        
        # By stage
        for stage in [1, 2, 3]:
            stage_results = [r for r in results if r["stage"] == stage]
            if not stage_results:
                continue
            
            stage_names = {
                1: "Stage 1: Semantic Alignment (Score < 5.0)",
                2: "Stage 2: Constraint Reasoning (5.0 <= Score <= 10.0)",
                3: "Stage 3: Deep Coupling (Score > 10.0)",
            }
            
            f.write(f"\n{stage_names[stage]}\n")
            f.write("-" * 120 + "\n")
            f.write(f"{'Domain':<25} {'Raw':>8} {'Norm':>8} {'Actions':>8} {'Preds':>8} {'Coupling':>10} {'Numeric':>8} {'Inst':>8}\n")
            f.write("-" * 120 + "\n")
            
            for r in stage_results:
                m = r["metrics"]
                num_str = "YES" if m.numeric_usage else "NO"
                f.write(f"{r['name']:<25} {r['raw_score']:>8.1f} {r['norm_score']:>8.2f} "
                        f"{m.n_actions:>8} {m.n_predicates:>8} {m.action_coupling:>10} "
                        f"{num_str:>8} {r['instances']:>8}\n")
            
            total_inst = sum(r["instances"] for r in stage_results)
            f.write("-" * 120 + "\n")
            f.write(f"{'Subtotal':<25} {'':<8} {'':<8} {'':<8} {'':<8} {'':<10} {'':<8} {total_inst:>8}\n")
        
        f.write("\n" + "=" * 120 + "\n")
        f.write("SUMMARY\n")
        f.write("-" * 120 + "\n")
        
        for stage in [1, 2, 3]:
            stage_results = [r for r in results if r["stage"] == stage]
            total_inst = sum(r["instances"] for r in stage_results)
            domains = ", ".join(r["name"] for r in stage_results)
            f.write(f"Stage {stage}: {len(stage_results)} domains, {total_inst} instances\n")
            f.write(f"         Domains: {domains}\n")
        
        total_domains = len(results)
        total_instances = sum(r["instances"] for r in results)
        total_transitions = total_instances * 10 * 50  # traj_per_inst * steps_per_traj
        
        f.write(f"\nTotal: {total_domains} domains, {total_instances} instances\n")
        f.write(f"Estimated transitions: {total_transitions:,} (10 traj/inst × 50 steps)\n")
        
        f.write("\n" + "=" * 120 + "\n")
        f.write("DETAILED METRICS\n")
        f.write("-" * 120 + "\n")
        
        for r in results:
            m = r["metrics"]
            f.write(f"\n{r['name']}:\n")
            f.write(f"  Low-altitude mapping: {r['mapping']}\n")
            f.write(f"  N_actions={m.n_actions}, N_types={m.n_types}, N_predicates={m.n_predicates}, N_functions={m.n_functions}\n")
            f.write(f"  Avg_Preconditions={m.avg_preconditions:.2f}, Avg_Effects={m.avg_effects:.2f}\n")
            f.write(f"  Interdependency_Score={m.interdependency_score:.2f}, Action_Coupling={m.action_coupling}\n")
            f.write(f"  Numeric_Usage={m.numeric_usage}\n")
            f.write(f"  Raw Score={r['raw_score']:.1f}, Normalized={r['norm_score']:.2f}, Stage={r['stage']}\n")
    
    # Print to console
    with open(output_file, "r") as f:
        print(f.read())
    
    print(f"\nReport saved to: {output_file}")
    
    return results


if __name__ == "__main__":
    main()
