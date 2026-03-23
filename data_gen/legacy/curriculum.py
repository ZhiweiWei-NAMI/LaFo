"""Curriculum-based PDDL problem generator for low-altitude planning.

This module does NOT modify existing ZenoTravel generators. Instead it
provides a parallel pipeline that:

- Parses domain PDDL with unified-planning
- Uses :class:`ComplexityCalculator` to evaluate complexity
- Iteratively adjusts problem parameters to match a target score

The generated PDDL problems can then be fed into a separate simulator
(random-walk, solver rollouts, etc.) to produce transition data that is
compatible with the existing pretraining pipeline.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Dict, Tuple, Optional, List, Callable
import os
import random
import tempfile

from unified_planning.shortcuts import Problem, Fluent, Object, FNode  # type: ignore
from unified_planning.io import PDDLReader, PDDLWriter  # type: ignore

from data_gen.complexity import ComplexityCalculator, ComplexityMetrics


# ---------------------------------------------------------------------------
# Stage configuration & problem parameterization
# ---------------------------------------------------------------------------


@dataclass
class ProblemParameters:
    """High-level knobs used to synthesize problems for a given domain.

    The meaning of each field is domain-specific. The CurriculumGenerator
    only assumes that ``builder`` knows how to map these parameters to a
    concrete UP Problem.
    """

    n_agents: int = 1
    n_locations: int = 5
    n_tasks: int = 3
    resource_scale: float = 1.0  # 1.0 = neutral, <1.0 = scarce, >1.0 = abundant
    coupling_scale: float = 0.0  # 0.0 = independent, 1.0+ = highly coupled
    seed: int = 0


@dataclass
class StageConfig:
    """Configuration for a single curriculum stage."""

    name: str
    min_score: float
    max_score: float
    require_numeric: bool
    # Domain names are free-form, bound to builders in CurriculumGenerator
    domains: List[str]


class CurriculumGenerator:
    """Curriculum-aware PDDL problem generator.

    Usage pattern (conceptual):

    .. code-block:: python

        gen = CurriculumGenerator(domain_builders)
        problem, metrics, score = gen.generate_for_stage(
            stage_cfg, domain="Navigation", target_score=3.0
        )
    """

    def __init__(
        self,
        domain_builders: Dict[str, Callable[[ProblemParameters], Problem]],
    ) -> None:
        """Create a new CurriculumGenerator.

        Parameters
        ----------
        domain_builders:
            Mapping from domain logical name to a callable that takes
            :class:`ProblemParameters` and returns a UP :class:`Problem`.
            The builder is responsible for:

            - Asserting pre-defined PDDL domain semantics
            - Populating objects, fluents, actions, initial state, and goal
        """

        self._builders = domain_builders
        self._calc = ComplexityCalculator()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def generate_for_stage(
        self,
        stage: StageConfig,
        domain: str,
        target_score: float,
        max_iters: int = 32,
        init_params: Optional[ProblemParameters] = None,
    ) -> Tuple[Problem, ComplexityMetrics, float, ProblemParameters]:
        """Generate a UP Problem for a given curriculum stage.

        The generator performs a simple parameter search around
        ``target_score`` with the following constraints:

        - score must be within [stage.min_score, stage.max_score]
        - if ``stage.require_numeric`` is True, the resulting problem must
          have ``numeric_usage == 1`` in the metrics
        """

        if domain not in self._builders:
            raise ValueError(f"Unknown domain '{domain}', available: {list(self._builders.keys())}")

        builder = self._builders[domain]

        # Initialize problem parameters with a simple heuristic
        if init_params is None:
            init_params = self._default_params_for_stage(stage, target_score)

        best_problem: Optional[Problem] = None
        best_metrics: Optional[ComplexityMetrics] = None
        best_score: Optional[float] = None
        best_params: Optional[ProblemParameters] = None
        best_score_gap: float = 1e9

        params = init_params
        for it in range(max_iters):
            problem = builder(params)
            metrics, score = self._calc.compute(problem)

            # Stage constraints
            if not (stage.min_score <= score <= stage.max_score):
                # Adjust parameters and continue
                params = self._tune_params(params, score, target_score, stage)
                continue
            if stage.require_numeric and metrics.numeric_usage == 0:
                # Enforce numeric usage by shrinking resources etc.
                params = self._force_numeric(params, stage)
                continue

            gap = abs(score - target_score)
            if gap < best_score_gap:
                best_problem, best_metrics, best_score, best_params = (
                    problem,
                    metrics,
                    score,
                    params,
                )
                best_score_gap = gap

            # Small enough gap: early stop
            if gap < 0.5:
                break

            # Otherwise adjust parameters and continue search
            params = self._tune_params(params, score, target_score, stage)

        if best_problem is None or best_metrics is None or best_score is None or best_params is None:
            raise RuntimeError(f"Failed to synthesize problem for stage {stage.name} in {max_iters} iters")

        return best_problem, best_metrics, best_score, best_params

    # ------------------------------------------------------------------
    # Heuristics for parameter initialization & tuning
    # ------------------------------------------------------------------

    def _default_params_for_stage(
        self, stage: StageConfig, target_score: float
    ) -> ProblemParameters:
        # Very simple heuristics; can be refined per-domain later.
        if stage.name.lower().startswith("semantic"):
            # Stage 1: keep everything small, no numeric
            return ProblemParameters(
                n_agents=1,
                n_locations=4,
                n_tasks=2,
                resource_scale=1.0,
                coupling_scale=0.0,
                seed=random.randint(0, 10_000),
            )
        if stage.name.lower().startswith("constraint"):
            # Stage 2: enable numeric, moderate size
            return ProblemParameters(
                n_agents=1,
                n_locations=6,
                n_tasks=3,
                resource_scale=0.7,  # slightly scarce resources
                coupling_scale=0.3,
                seed=random.randint(0, 10_000),
            )
        # Stage 3: deep coupling
        return ProblemParameters(
            n_agents=2,
            n_locations=8,
            n_tasks=4,
            resource_scale=0.8,
            coupling_scale=1.0,
            seed=random.randint(0, 10_000),
        )

    def _tune_params(
        self,
        params: ProblemParameters,
        current_score: float,
        target_score: float,
        stage: StageConfig,
    ) -> ProblemParameters:
        """Heuristic update of ProblemParameters to move score towards target."""

        delta = target_score - current_score
        # If score too low: increase size/complexity
        if delta > 0.5:
            return replace(
                params,
                n_locations=min(params.n_locations + 1, params.n_locations + 3),
                n_tasks=min(params.n_tasks + 1, params.n_tasks + 2),
                coupling_scale=min(params.coupling_scale + 0.2, 2.0),
            )
        # If score too high: reduce size/complexity
        if delta < -0.5:
            return replace(
                params,
                n_locations=max(2, params.n_locations - 1),
                n_tasks=max(1, params.n_tasks - 1),
                coupling_scale=max(0.0, params.coupling_scale - 0.2),
            )
        # Otherwise small random jitter to explore
        return replace(
            params,
            seed=params.seed + 1,
        )

    def _force_numeric(
        self, params: ProblemParameters, stage: StageConfig
    ) -> ProblemParameters:
        """Heuristic to encourage numeric usage.

        For now we simply shrink ``resource_scale`` to force scarcity,
        which domain builders are expected to translate into numeric
        constraints (battery, fuel, time windows, etc.).
        """

        # push resources to a scarcer regime
        return replace(params, resource_scale=max(0.3, params.resource_scale * 0.7))


# ---------------------------------------------------------------------------
# Convenience factory for the three curriculum stages
# ---------------------------------------------------------------------------


def default_stages() -> List[StageConfig]:
    """Return the three-stage curriculum configuration.

    This wires your textual description into a concrete config structure.
    Domain names are symbolic; they must exist in the ``domain_builders``
    mapping passed to :class:`CurriculumGenerator`.
    """

    return [
        StageConfig(
            name="Stage1_SemanticAlignment",
            min_score=0.0,
            max_score=5.0,
            require_numeric=False,
            domains=["Navigation", "SimpleTransport"],
        ),
        StageConfig(
            name="Stage2_ConstraintReasoning",
            min_score=5.0,
            max_score=10.0,
            require_numeric=True,
            domains=["Transport", "AerialOps"],
        ),
        StageConfig(
            name="Stage3_DeepCoupling",
            min_score=10.0,
            max_score=100.0,
            require_numeric=True,
            domains=["MultiUAV", "ForestFire", "MovableObs"],
        ),
    ]
