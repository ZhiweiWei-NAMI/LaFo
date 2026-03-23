#!/usr/bin/env python3
"""
A* Planner with pluggable heuristics.

Uses pyperplan for PDDL parsing and grounding, implements custom A* search
that can use neural network-based heuristics.
"""
import heapq
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

from .heuristics import Heuristic, BlindHeuristic


@dataclass
class SearchNode:
    """Node in the search tree."""
    state: frozenset  # Current state (frozen for hashing)
    g: float  # Cost from start
    h: float  # Heuristic estimate to goal
    parent: Optional['SearchNode'] = None
    action: Optional[str] = None
    
    @property
    def f(self) -> float:
        return self.g + self.h
    
    def __lt__(self, other: 'SearchNode') -> bool:
        # For heap ordering
        return self.f < other.f
    
    def __hash__(self):
        return hash(self.state)
    
    def __eq__(self, other):
        return self.state == other.state


@dataclass
class PlanningResult:
    """Result of a planning attempt."""
    success: bool
    plan: List[str] = field(default_factory=list)
    plan_length: int = 0
    nodes_expanded: int = 0
    nodes_generated: int = 0
    parse_time: float = 0.0
    prep_time: float = 0.0
    search_time: float = 0.0
    wall_time: float = 0.0
    heuristic_calls: int = 0
    state_cache_hit: bool = False
    prep_details: Dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None


class GraphGuidedPlanner:
    """A* planner with neural network heuristic guidance.
    
    Uses pyperplan for PDDL parsing and grounding, implements A* search
    with pluggable heuristics (including PlanGFM-based).
    """
    
    def __init__(
        self,
        heuristic: Heuristic = None,
        timeout: float = 60.0,
        max_nodes: int = 100000,
        heuristic_batch_size: Optional[int] = 32,
    ):
        """
        Args:
            heuristic: Heuristic function to use (default: blind)
            timeout: Maximum search time in seconds
            max_nodes: Maximum nodes to expand
        """
        self.heuristic = heuristic or BlindHeuristic()
        self.timeout = timeout
        self.max_nodes = max_nodes
        self.heuristic_batch_size = heuristic_batch_size
        
        # Will be set by parse_problem
        self._domain = None
        self._problem = None
        self._task = None
        self._domain_file: Optional[str] = None
        self._problem_file: Optional[str] = None
    
    def parse_problem(self, domain_file: str, problem_file: str) -> bool:
        """Parse PDDL domain and problem files.
        
        Uses pyperplan for parsing and grounding.
        
        Returns:
            True if parsing successful
        """
        try:
            from pyperplan.pddl.parser import Parser
            from pyperplan.grounding import ground
            
            # Parse domain and problem
            self._domain_file = domain_file
            self._problem_file = problem_file
            parser = Parser(domain_file, problem_file)
            self._domain = parser.parse_domain()
            self._problem = parser.parse_problem(self._domain)
            
            # Ground the task
            self._task = ground(self._problem)

            # Bind classical heuristic to grounded task if supported
            if hasattr(self.heuristic, "set_task"):
                self.heuristic.set_task(self._task)

            # Provide object -> type mapping for type-aware PDDL parsing
            if hasattr(self.heuristic, "set_object_types") and hasattr(self._problem, "objects"):
                try:
                    object_types = {
                        name: getattr(obj_type, "name", str(obj_type))
                        for name, obj_type in self._problem.objects.items()
                    }
                    self.heuristic.set_object_types(object_types)
                except Exception:
                    pass

            return True
            
        except ImportError:
            print("Warning: pyperplan not installed. Using fallback parser.")
            return self._parse_fallback(domain_file, problem_file)
        except Exception as e:
            print(f"Error parsing PDDL: {e}")
            return False
    
    def _parse_fallback(self, domain_file: str, problem_file: str) -> bool:
        """Fallback parser when pyperplan is not available."""
        # Simple regex-based parser for basic PDDL
        import re
        
        with open(problem_file, 'r') as f:
            problem_text = f.read()
        
        # Extract init
        init_match = re.search(r'\(:init\s*(.*?)\s*\)', problem_text, re.DOTALL)
        if init_match:
            init_str = init_match.group(1)
            self._init_state = set(re.findall(r'\([^)]+\)', init_str))
        else:
            self._init_state = set()
        
        # Extract goal
        goal_match = re.search(r'\(:goal\s*\(and\s*(.*?)\s*\)\s*\)', problem_text, re.DOTALL)
        if goal_match:
            goal_str = goal_match.group(1)
            self._goal_state = set(re.findall(r'\([^)]+\)', goal_str))
        else:
            self._goal_state = set()
        
        # For fallback, we can't ground actions, so planning won't work
        self._task = None
        return len(self._init_state) > 0 and len(self._goal_state) > 0
    
    def get_initial_state(self) -> Set[str]:
        """Get initial state as set of ground predicates."""
        if self._task is not None:
            return set(str(f) for f in self._task.initial_state)
        return self._init_state
    
    def get_goal(self) -> Set[str]:
        """Get goal as set of ground predicates."""
        if self._task is not None:
            return set(str(f) for f in self._task.goals)
        return self._goal_state
    
    def get_successors(self, state: Set[str]) -> List[Tuple[str, Set[str]]]:
        """Get successor states from current state.
        
        Args:
            state: Current state as set of predicates
            
        Returns:
            List of (action_name, successor_state) pairs
        """
        if self._task is None:
            return []
        
        successors = []
        state_frozen = frozenset(state)
        
        for op in self._task.operators:
            # Check if preconditions are satisfied
            precond_strs = set(str(p) for p in op.preconditions)
            if precond_strs.issubset(state):
                # Apply effects
                add_strs = set(str(e) for e in op.add_effects)
                del_strs = set(str(e) for e in op.del_effects)
                
                new_state = (state - del_strs) | add_strs
                successors.append((op.name, new_state))
        
        return successors
    
    def is_goal(self, state: Set[str], goal: Set[str]) -> bool:
        """Check if state satisfies goal."""
        return goal.issubset(state)
    
    def solve(self, domain_file: str = None, problem_file: str = None) -> PlanningResult:
        """Solve planning problem using A* search.
        
        Args:
            domain_file: Path to domain PDDL (optional if already parsed)
            problem_file: Path to problem PDDL (optional if already parsed)
            
        Returns:
            PlanningResult with plan and statistics
        """
        overall_start = time.time()
        parse_time = 0.0

        # Parse if files provided
        if domain_file and problem_file:
            parse_start = time.time()
            if not self.parse_problem(domain_file, problem_file):
                return PlanningResult(
                    success=False,
                    parse_time=time.time() - parse_start,
                    wall_time=time.time() - overall_start,
                    error="Failed to parse PDDL files",
                )
            parse_time = time.time() - parse_start
        else:
            domain_file = domain_file or self._domain_file
            problem_file = problem_file or self._problem_file
        
        if self._task is None:
            return PlanningResult(
                success=False,
                parse_time=parse_time,
                wall_time=time.time() - overall_start,
                error="No task loaded (pyperplan may not be installed)",
            )
        
        # Reset heuristic
        self.heuristic.reset()
        
        # Initialize search
        init_state = self.get_initial_state()
        goal = self.get_goal()
        
        # Set goal for heuristics that need it
        prep_start = time.time()
        prep_info: Dict[str, Any] = {}
        if hasattr(self.heuristic, 'set_goal'):
            self.heuristic.set_goal(goal)
        if hasattr(self.heuristic, 'prepare'):
            try:
                prep_info = self.heuristic.prepare(
                    init_state,
                    goal,
                    self.get_successors,
                    task=self._task,
                    domain_file=domain_file,
                    problem_file=problem_file,
                ) or {}
            except Exception as exc:
                prep_info = {"prepare_error": str(exc)}
        else:
            # Legacy preparation path for heuristics without the unified hook.
            if hasattr(self.heuristic, 'build_plan_graph'):
                try:
                    self.heuristic.build_plan_graph(
                        init_state, goal, self.get_successors,
                        task=self._task,
                    )
                except Exception:
                    pass  # non-fatal: heuristic still works without plan-graph

            if hasattr(self.heuristic, 'rollout_trajectories'):
                try:
                    self.heuristic.rollout_trajectories(
                        init_state, goal, self.get_successors,
                        task=self._task,
                    )
                except Exception:
                    pass  # non-fatal: heuristic still works without trajectories
        prep_time = time.time() - prep_start

        def _finalize_prep_info(base_info: Dict[str, Any]) -> Dict[str, Any]:
            info = dict(base_info or {})
            if hasattr(self.heuristic, "get_runtime_details"):
                try:
                    runtime_info = self.heuristic.get_runtime_details() or {}
                    if isinstance(runtime_info, dict):
                        info.update(runtime_info)
                except Exception:
                    pass
            return info
        
        start_time = time.time()
        h_calls = 0
        
        # Compute initial heuristic
        h0 = self.heuristic(init_state, goal)
        h_calls += 1
        
        start_node = SearchNode(
            state=frozenset(init_state),
            g=0.0,
            h=h0,
        )
        
        # Priority queue (min-heap by f-value)
        open_list = [start_node]
        heapq.heapify(open_list)
        
        # Closed set
        closed_set: Set[frozenset] = set()
        
        # Best g-value for each state
        best_g: Dict[frozenset, float] = {start_node.state: 0.0}
        
        nodes_expanded = 0
        nodes_generated = 1
        
        while open_list:
            # Check timeout
            elapsed = time.time() - start_time
            if elapsed > self.timeout:
                final_prep_info = _finalize_prep_info(prep_info)
                return PlanningResult(
                    success=False,
                    nodes_expanded=nodes_expanded,
                    nodes_generated=nodes_generated,
                    parse_time=parse_time,
                    prep_time=prep_time,
                    search_time=elapsed,
                    wall_time=time.time() - overall_start,
                    heuristic_calls=h_calls,
                    state_cache_hit=bool(final_prep_info.get("state_cache_hit", False)),
                    prep_details=final_prep_info,
                    error=f"Timeout after {elapsed:.1f}s",
                )
            
            # Check node limit
            if nodes_expanded >= self.max_nodes:
                final_prep_info = _finalize_prep_info(prep_info)
                return PlanningResult(
                    success=False,
                    nodes_expanded=nodes_expanded,
                    nodes_generated=nodes_generated,
                    parse_time=parse_time,
                    prep_time=prep_time,
                    search_time=elapsed,
                    wall_time=time.time() - overall_start,
                    heuristic_calls=h_calls,
                    state_cache_hit=bool(final_prep_info.get("state_cache_hit", False)),
                    prep_details=final_prep_info,
                    error=f"Node limit reached ({self.max_nodes})",
                )
            
            # Pop best node
            current = heapq.heappop(open_list)
            
            # Skip if already expanded with better cost
            if current.state in closed_set:
                continue
            
            closed_set.add(current.state)
            nodes_expanded += 1
            
            # Check goal
            if self.is_goal(set(current.state), goal):
                # Reconstruct plan
                plan = []
                node = current
                while node.parent is not None:
                    plan.append(node.action)
                    node = node.parent
                plan.reverse()
                final_prep_info = _finalize_prep_info(prep_info)
                
                return PlanningResult(
                    success=True,
                    plan=plan,
                    plan_length=len(plan),
                    nodes_expanded=nodes_expanded,
                    nodes_generated=nodes_generated,
                    parse_time=parse_time,
                    prep_time=prep_time,
                    search_time=time.time() - start_time,
                    wall_time=time.time() - overall_start,
                    heuristic_calls=h_calls,
                    state_cache_hit=bool(final_prep_info.get("state_cache_hit", False)),
                    prep_details=final_prep_info,
                )
            
            # Add to history for PlanGFM heuristic
            if hasattr(self.heuristic, 'add_to_history'):
                self.heuristic.add_to_history(set(current.state))
            
            # Expand successors
            succ_candidates: List[Tuple[str, Set[str], frozenset, float]] = []
            for action, succ_state in self.get_successors(set(current.state)):
                succ_frozen = frozenset(succ_state)

                # Skip if already expanded
                if succ_frozen in closed_set:
                    continue

                new_g = current.g + 1.0  # Unit cost

                # Skip if we have a better path
                if succ_frozen in best_g and best_g[succ_frozen] <= new_g:
                    continue

                best_g[succ_frozen] = new_g
                succ_candidates.append((action, succ_state, succ_frozen, new_g))

            if not succ_candidates:
                continue

            # Batch heuristic evaluation (chunked for memory safety)
            states_batch = [s for _, s, _, _ in succ_candidates]
            h_values: List[float] = []
            batch_size = self.heuristic_batch_size

            def _eval_chunk(chunk_states: List[Set[str]]) -> List[float]:
                try:
                    vals = self.heuristic.batch(chunk_states, goal)
                    if len(vals) != len(chunk_states):
                        raise RuntimeError("Heuristic batch returned wrong length")
                    return vals
                except Exception:
                    return [self.heuristic(s, goal) for s in chunk_states]

            if batch_size is not None and len(states_batch) > batch_size:
                for i in range(0, len(states_batch), batch_size):
                    chunk = states_batch[i:i + batch_size]
                    h_values.extend(_eval_chunk(chunk))
                    h_calls += len(chunk)
            else:
                h_values = _eval_chunk(states_batch)
                h_calls += len(states_batch)

            for (action, succ_state, succ_frozen, new_g), h in zip(succ_candidates, h_values):
                succ_node = SearchNode(
                    state=succ_frozen,
                    g=new_g,
                    h=h,
                    parent=current,
                    action=action,
                )

                heapq.heappush(open_list, succ_node)
                nodes_generated += 1
        
        # No solution found
        final_prep_info = _finalize_prep_info(prep_info)
        return PlanningResult(
            success=False,
            nodes_expanded=nodes_expanded,
            nodes_generated=nodes_generated,
            parse_time=parse_time,
            prep_time=prep_time,
            search_time=time.time() - start_time,
            wall_time=time.time() - overall_start,
            heuristic_calls=h_calls,
            state_cache_hit=bool(final_prep_info.get("state_cache_hit", False)),
            prep_details=final_prep_info,
            error="No solution found (exhausted search space)",
        )
    
    def solve_with_repetition_check(
        self, 
        domain_file: str, 
        problem_file: str,
        max_repeats: int = 3,
    ) -> PlanningResult:
        """Solve with additional check for repeated states in plan.
        
        This is useful for detecting loops in the plan.
        """
        result = self.solve(domain_file, problem_file)
        
        if not result.success:
            return result
        
        # Check for repeated states in plan execution
        state = self.get_initial_state()
        seen_states = {frozenset(state)}
        repeat_count = 0
        
        for action in result.plan:
            # Find matching operator
            for op in self._task.operators:
                if op.name == action:
                    # Apply effects
                    add_strs = set(str(e) for e in op.add_effects)
                    del_strs = set(str(e) for e in op.del_effects)
                    state = (state - del_strs) | add_strs
                    break
            
            state_frozen = frozenset(state)
            if state_frozen in seen_states:
                repeat_count += 1
                if repeat_count >= max_repeats:
                    result.error = f"Plan contains {repeat_count} repeated states"
                    break
            seen_states.add(state_frozen)
        
        return result
