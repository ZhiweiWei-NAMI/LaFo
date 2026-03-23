"""Parameter Search for Target Complexity Score.

实现自动化参数搜索，生成符合目标复杂度分数的 Problem 实例。

核心逻辑：
1. 设定目标分数区间 [target - tolerance, target + tolerance]
2. 初始化 generator 参数
3. 生成 Problem → 计算 C_total
4. 根据偏差自动调整参数（类 PID 控制）
5. 循环直到分数落在目标区间或达到最大迭代次数

公式: C_total = C_schema * log(1 + C_instance)
其中 C_instance 与对象数量正相关，通过调整 generator 参数来控制。
"""
from __future__ import annotations

import tempfile
import os
from dataclasses import dataclass, field
from typing import Dict, Any, Optional, Callable, List, Tuple
from pathlib import Path

from unified_planning.io import PDDLReader

from data_gen.complexity import ComplexityCalculator, ComplexityMetrics, InstanceMetrics


@dataclass
class SearchResult:
    """Result of a parameter search."""
    success: bool
    problem_pddl: str
    params: Dict[str, Any]
    schema_score: float
    instance_score: float
    total_score: float
    iterations: int
    history: List[Dict[str, Any]] = field(default_factory=list)


@dataclass
class ParamSpec:
    """Specification for a tunable parameter."""
    name: str
    min_val: int
    max_val: int
    default: int
    step: int = 1  # adjustment step size


class ParameterSearcher:
    """Search for generator parameters that produce target complexity score."""
    
    def __init__(self, domain_path: str):
        """Initialize with path to domain.pddl."""
        self.domain_path = domain_path
        self.calc = ComplexityCalculator()
        self.reader = PDDLReader()
    
    def evaluate(
        self,
        generator_fn: Callable[..., str],
        params: Dict[str, Any],
    ) -> Tuple[str, float, float, float]:
        """Generate problem and compute complexity scores.
        
        Returns: (problem_pddl, schema_score, instance_score, total_score)
        """
        # Generate PDDL
        problem_pddl = generator_fn(**params)
        
        # Parse and compute
        with tempfile.NamedTemporaryFile('w', suffix='.pddl', delete=False) as f:
            f.write(problem_pddl)
            prob_path = f.name
        
        try:
            problem = self.reader.parse_problem(self.domain_path, prob_path)
            _, schema_s, _, inst_s, total_s = self.calc.compute_full(problem)
            return problem_pddl, schema_s, inst_s, total_s
        finally:
            os.unlink(prob_path)
    
    def search(
        self,
        generator_fn: Callable[..., str],
        param_specs: List[ParamSpec],
        target_score: float,
        tolerance: float = 0.5,
        max_iterations: int = 50,
        seed: int = 42,
    ) -> SearchResult:
        """Search for parameters that produce target complexity score.
        
        Uses a simple gradient-like approach:
        - If score too low → increase parameters
        - If score too high → decrease parameters
        
        Args:
            generator_fn: Generator function (e.g., generate_ferry)
            param_specs: List of tunable parameter specifications
            target_score: Target C_total score
            tolerance: Acceptable deviation from target
            max_iterations: Maximum search iterations
            seed: Random seed for generator
        
        Returns:
            SearchResult with best found parameters
        """
        # Initialize parameters to defaults
        params = {spec.name: spec.default for spec in param_specs}
        params['seed'] = seed
        
        best_result: Optional[SearchResult] = None
        best_gap = float('inf')
        history = []
        
        for iteration in range(max_iterations):
            # Evaluate current parameters
            try:
                pddl, schema_s, inst_s, total_s = self.evaluate(generator_fn, params)
            except Exception as e:
                # Invalid parameters, adjust and continue
                history.append({
                    'iteration': iteration,
                    'params': dict(params),
                    'error': str(e),
                })
                # Reduce parameters if error
                for spec in param_specs:
                    if params[spec.name] > spec.min_val:
                        params[spec.name] = max(spec.min_val, params[spec.name] - spec.step)
                continue
            
            gap = abs(total_s - target_score)
            history.append({
                'iteration': iteration,
                'params': dict(params),
                'schema_score': schema_s,
                'instance_score': inst_s,
                'total_score': total_s,
                'gap': gap,
            })
            
            # Check if within tolerance
            if gap <= tolerance:
                return SearchResult(
                    success=True,
                    problem_pddl=pddl,
                    params=dict(params),
                    schema_score=schema_s,
                    instance_score=inst_s,
                    total_score=total_s,
                    iterations=iteration + 1,
                    history=history,
                )
            
            # Track best
            if gap < best_gap:
                best_gap = gap
                best_result = SearchResult(
                    success=False,
                    problem_pddl=pddl,
                    params=dict(params),
                    schema_score=schema_s,
                    instance_score=inst_s,
                    total_score=total_s,
                    iterations=iteration + 1,
                    history=history,
                )
            
            # Adjust parameters based on score difference
            # C_instance is positively correlated with object count
            # total_score = schema_score * log(1 + instance_score)
            if total_s < target_score:
                # Score too low → increase parameters
                self._adjust_params(params, param_specs, direction=+1)
            else:
                # Score too high → decrease parameters
                self._adjust_params(params, param_specs, direction=-1)
        
        # Return best found
        if best_result is not None:
            best_result.history = history
            return best_result
        
        # Fallback
        return SearchResult(
            success=False,
            problem_pddl="",
            params=params,
            schema_score=0.0,
            instance_score=0.0,
            total_score=0.0,
            iterations=max_iterations,
            history=history,
        )
    
    def _adjust_params(
        self,
        params: Dict[str, Any],
        specs: List[ParamSpec],
        direction: int,
    ) -> None:
        """Adjust parameters in given direction (+1 = increase, -1 = decrease)."""
        for spec in specs:
            current = params[spec.name]
            new_val = current + direction * spec.step
            params[spec.name] = max(spec.min_val, min(spec.max_val, new_val))
    
    def search_batch(
        self,
        generator_fn: Callable[..., str],
        param_specs: List[ParamSpec],
        target_scores: List[float],
        tolerance: float = 0.5,
        max_iterations: int = 50,
        base_seed: int = 42,
    ) -> List[SearchResult]:
        """Search for multiple target scores.
        
        Returns list of SearchResult, one per target score.
        """
        results = []
        for i, target in enumerate(target_scores):
            result = self.search(
                generator_fn=generator_fn,
                param_specs=param_specs,
                target_score=target,
                tolerance=tolerance,
                max_iterations=max_iterations,
                seed=base_seed + i * 1000,
            )
            results.append(result)
        return results


# =============================================================================
# Predefined Parameter Specs for Each Domain
# =============================================================================

PARAM_SPECS: Dict[str, List[ParamSpec]] = {
    "ferry": [
        ParamSpec("locations", min_val=3, max_val=50, default=5, step=2),
        ParamSpec("cars", min_val=2, max_val=30, default=3, step=1),
    ],
    "gripper": [
        ParamSpec("n_balls", min_val=2, max_val=50, default=5, step=2),
    ],
    "logistics": [
        ParamSpec("airplanes", min_val=1, max_val=10, default=2, step=1),
        ParamSpec("cities", min_val=2, max_val=10, default=3, step=1),
        ParamSpec("city_size", min_val=2, max_val=8, default=2, step=1),
        ParamSpec("packages", min_val=2, max_val=20, default=4, step=2),
    ],
    "zenotravel": [
        ParamSpec("cities", min_val=3, max_val=30, default=5, step=2),
        ParamSpec("planes", min_val=1, max_val=10, default=2, step=1),
        ParamSpec("people", min_val=2, max_val=30, default=5, step=2),
    ],
    "rovers": [
        ParamSpec("rovers", min_val=1, max_val=10, default=2, step=1),
        ParamSpec("waypoints", min_val=3, max_val=30, default=6, step=2),
        ParamSpec("objectives", min_val=2, max_val=15, default=3, step=1),
        ParamSpec("cameras", min_val=1, max_val=10, default=2, step=1),
        ParamSpec("goals", min_val=2, max_val=20, default=4, step=2),
    ],
    "satellite": [
        ParamSpec("satellites", min_val=1, max_val=10, default=2, step=1),
        ParamSpec("instruments", min_val=2, max_val=6, default=3, step=1),
        ParamSpec("modes", min_val=2, max_val=10, default=3, step=1),
        ParamSpec("targets", min_val=3, max_val=30, default=8, step=2),
        ParamSpec("observations", min_val=2, max_val=20, default=5, step=2),
    ],
    "blocksworld": [
        ParamSpec("num_blocks", min_val=3, max_val=50, default=8, step=2),
    ],
    "hanoi": [
        ParamSpec("n_discs", min_val=3, max_val=15, default=4, step=1),
    ],
    "visitall": [
        ParamSpec("size", min_val=3, max_val=20, default=5, step=1),
        ParamSpec("ratio", min_val=50, max_val=100, default=100, step=10),
    ],
    "mprime": [
        ParamSpec("locations", min_val=3, max_val=20, default=5, step=2),
        ParamSpec("max_fuel", min_val=3, max_val=20, default=8, step=2),
        ParamSpec("max_space", min_val=2, max_val=10, default=4, step=1),
        ParamSpec("vehicles", min_val=1, max_val=8, default=2, step=1),
        ParamSpec("cargos", min_val=2, max_val=15, default=4, step=2),
    ],
    "driverlog": [
        ParamSpec("junctions", min_val=3, max_val=20, default=6, step=2),
        ParamSpec("drivers", min_val=1, max_val=8, default=2, step=1),
        ParamSpec("packages", min_val=2, max_val=15, default=4, step=2),
        ParamSpec("trucks", min_val=1, max_val=8, default=2, step=1),
    ],
}


def get_param_specs(domain_name: str) -> List[ParamSpec]:
    """Get parameter specs for a domain."""
    # Handle IPC variants
    base_name = domain_name.split('-')[0].replace('98', '')
    if base_name in PARAM_SPECS:
        return PARAM_SPECS[base_name]
    raise ValueError(f"No param specs for domain '{domain_name}'")
