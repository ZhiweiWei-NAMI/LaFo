"""Trace-as-Goal Generation (HER-style).

核心思想：先随机走 -> 走到哪就把哪设为目标

搜索体积复杂度: C_problem = C_domain × log(N_objects) × L_step
"""
from __future__ import annotations

import os
import random
import tempfile
from dataclasses import dataclass
from typing import Dict, Any, List, Optional, Set, FrozenSet
from pathlib import Path

from unified_planning.io import PDDLReader
from unified_planning.model import Problem, State

from data_gen.complexity import compute_search_volume
from data_gen.walker import self_avoiding_walk, get_state_hash, fast_setup


def extract_active_literals(state: State) -> FrozenSet[str]:
    """只提取为 True 的 predicates，用于存储稀疏状态表示."""
    if not hasattr(state, '_values'):
        raise RuntimeError(f"UPState 缺少 _values 属性。State type: {type(state)}")
    
    active_literals: Set[str] = set()
    for fluent_exp, value in state._values.items():
        if value.is_true():
            active_literals.add(str(fluent_exp))
    
    return frozenset(active_literals)


@dataclass
class Transition:
    """A single transition (s, a, s') with goal information."""
    state_literals: List[str]      # s_t
    action: str                    # a_t
    next_state_literals: List[str] # s_{t+1}
    goal_literals: List[str]       # goal state
    goal_distance: int             # remaining steps to goal
    step_idx: int                  # step index in trace
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "state_literals": self.state_literals,
            "action": self.action,
            "next_state_literals": self.next_state_literals,
            "goal_literals": self.goal_literals,
            "goal_distance": self.goal_distance,
            "step_idx": self.step_idx,
        }


@dataclass
class TraceSample:
    """A complete training sample with all transitions."""
    domain: str
    sample_id: str
    plan: List[str]
    transitions: List[Transition]  # All (s, a, s', goal, distance) tuples
    initial_literals: List[str]
    goal_literals: List[str]
    domain_score: float
    n_objects: int
    trace_length: int
    search_volume: float
    generator_params: Dict[str, Any]
    seed: int = 0
    tier: str = ""
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "domain": self.domain,
            "sample_id": self.sample_id,
            "plan": self.plan,
            "transitions": [t.to_dict() for t in self.transitions],
            "initial_literals": self.initial_literals,
            "goal_literals": self.goal_literals,
            "domain_score": self.domain_score,
            "n_objects": self.n_objects,
            "trace_length": self.trace_length,
            "search_volume": self.search_volume,
            "generator_params": self.generator_params,
            "seed": self.seed,
            "tier": self.tier,
        }


class TraceGenerator:
    """Generate planning traces using forward exploration."""
    
    def __init__(
        self,
        domain_path: str,
        generator_fn,
        domain_score: float,
    ):
        self.domain_path = domain_path
        self.generator_fn = generator_fn
        self.domain_score = domain_score
        self.reader = PDDLReader()
        
        # 缓存 domain 内容
        with open(domain_path, 'r') as f:
            self._domain_str = f.read()
    
    def generate_trace(
        self,
        min_steps: int,
        max_steps: int,
        generator_params: Dict[str, Any],
        seed: int,
    ) -> Optional[TraceSample]:
        """Generate a single trace sample using unified walker."""
        random.seed(seed)
        
        # 1. Generate problem PDDL
        problem_pddl = self.generator_fn(seed=seed, **generator_params)
        if not problem_pddl:
            return None
        
        # 2. Parse (使用 parse_problem_string 避免 IO)
        problem = self.reader.parse_problem_string(self._domain_str, problem_pddl)
        
        # 3 & 4. 锚点采样模拟器 + 使用统一的 walker 进行探索
        # 使用 return_all_states=True 获取所有中间状态
        target_steps = random.randint(min_steps, max_steps)
        with fast_setup(problem) as (sim, sampler):
            actions, final_state, _, state_history = self_avoiding_walk(
                sim,
                target_steps,
                seed=seed,
                sampler=sampler,
                min_steps=min_steps,
                return_all_states=True,  # 获取所有中间状态
            )
        
        # 5. 检查轨迹长度
        trace_length = len(actions)
        if trace_length < min_steps:
            return None
        
        # 6. 格式化动作字符串
        trace_actions = []
        for act, prm in actions:
            action_name = act.name
            param_str = " ".join(str(p) for p in prm) if prm else ""
            action_str = f"({action_name} {param_str})" if param_str else f"({action_name})"
            trace_actions.append(action_str)
        
        # 7. 获取目标状态（最终状态）
        goal_literals_set = extract_active_literals(final_state)
        goal_literals = list(goal_literals_set)
        
        # 8. 构建所有 transitions
        # state_history: [s0, s1, s2, ..., sN] 其中 len(state_history) = trace_length + 1
        transitions: List[Transition] = []
        for step_idx, (action_str, (act, prm)) in enumerate(zip(trace_actions, actions)):
            s_t = state_history[step_idx]
            s_t_next = state_history[step_idx + 1]
            
            transitions.append(Transition(
                state_literals=list(extract_active_literals(s_t)),
                action=action_str,
                next_state_literals=list(extract_active_literals(s_t_next)),
                goal_literals=goal_literals,
                goal_distance=trace_length - step_idx,  # 剩余步数
                step_idx=step_idx,
            ))
        
        n_objects = len(list(problem.all_objects))
        search_volume = compute_search_volume(self.domain_score, n_objects, trace_length)
        
        return TraceSample(
            domain=Path(self.domain_path).parent.name,
            sample_id=f"{seed:08d}",
            plan=trace_actions,
            transitions=transitions,
            initial_literals=list(extract_active_literals(state_history[0])),
            goal_literals=goal_literals,
            domain_score=self.domain_score,
            n_objects=n_objects,
            trace_length=trace_length,
            search_volume=search_volume,
            generator_params=generator_params,
            seed=seed,
        )
