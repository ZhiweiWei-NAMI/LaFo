"""统一的状态空间探索逻辑 (Anchor-Based Partial Instantiation).

核心思想：
- 不做 full grounding，而是基于当前状态做蒙特卡洛采样
- 从当前状态中提取"锚点"（满足 precondition 的事实）
- 固定 N-1 个参数，遍历剩下 1 个参数的所有可能性
- 复杂度从 O(对象数^参数数) 降到 O(对象数)
"""
from __future__ import annotations

import random
import time
from typing import List, Tuple, Set, Optional, Any, Dict, Iterator
from contextlib import contextmanager
from collections import defaultdict

from unified_planning.shortcuts import SequentialSimulator
from unified_planning.model import Problem, State, Action, Object, FNode
from unified_planning.model.operators import OperatorKind


def get_state_hash(state: State) -> int:
    """高性能状态哈希."""
    try:
        return hash(state)
    except TypeError:
        pass
        
    if hasattr(state, "_values"):
        return hash(frozenset(state._values.items()))
        
    return hash(str(state))


class StateLUT:
    """状态查找表：维护 Predicate -> List[Tuple[Objects]] 的映射."""
    
    def __init__(self):
        self.facts: Dict[str, List[Tuple[Object, ...]]] = defaultdict(list)
    
    def update_from_state(self, state: State):
        """从 UP State 中提取所有为真的 fluent facts."""
        self.facts.clear()
        
        if not hasattr(state, "_values"):
            return
            
        for fnode, val in state._values.items():
            # 只关心 bool 类型且为真的事实
            if not val.is_bool_constant():
                continue
            if not val.bool_constant_value():
                continue
                
            fluent = fnode.fluent()
            pred_name = fluent.name
            
            # 提取参数对象
            args = fnode.args
            obj_args = []
            for a in args:
                if a.is_object_exp():
                    obj_args.append(a.object())
                else:
                    # 可能是常量等，跳过
                    break
            else:
                # 所有参数都成功提取
                self.facts[pred_name].append(tuple(obj_args))
    
    def get(self, pred_name: str) -> List[Tuple[Object, ...]]:
        return self.facts.get(pred_name, [])
    
    def all_facts(self) -> List[Tuple[str, Tuple[Object, ...]]]:
        result = []
        for pred_name, args_list in self.facts.items():
            for args in args_list:
                result.append((pred_name, args))
        return result


class SmartPartialSampler:
    """基于锚点的部分实例化采样器.
    
    核心策略：
    1. 随机选一个 Action Schema
    2. 从当前状态中找到满足某个 Precondition 的事实作为"锚点"
    3. 用锚点固定部分参数
    4. 遍历剩余参数的所有可能性
    5. 对每个组合调用 is_applicable 检查
    
    支持两种类型系统：
    - PDDL types（如 `:types truck location`）
    - Unary predicates（如 `(TRUCK ?t)`, `(LOCATION ?l)`）
    """
    
    def __init__(self, problem: Problem, sim: SequentialSimulator):
        self.problem = problem
        self.sim = sim
        self.lut = StateLUT()
        
        # 预构建类型索引：Type -> List[Object]
        self.objects_by_type: Dict[Any, List[Object]] = defaultdict(list)
        for obj in problem.all_objects:
            t = obj.type
            self.objects_by_type[t].append(obj)
            # 处理父类继承
            parent = t.father if hasattr(t, 'father') else None
            while parent is not None:
                self.objects_by_type[parent].append(obj)
                parent = parent.father if hasattr(parent, 'father') else None
        
        # 预解析每个 Action 的 Precondition 中用到的 predicate
        # 格式：{action_name: [(pred_name, [param_indices])]}
        self.action_precond_preds = self._parse_action_preconditions()
        
        # 解析每个 Action 的 unary type predicates（用于 untyped domains）
        # 格式：{action_name: {param_idx: pred_name}}
        self.action_unary_types = self._parse_unary_type_predicates()
        
        # 所有 unary type predicate 名称集合（用于锚点优先级排序）
        self.unary_type_pred_names: Set[str] = set()
        for unary_map in self.action_unary_types.values():
            self.unary_type_pred_names.update(unary_map.values())
    
    def _parse_action_preconditions(self) -> Dict[str, List[Tuple[str, List[int]]]]:
        """解析每个 Action 的 preconditions，提取用到的 predicates 和参数索引."""
        result = {}
        
        for action in self.problem.actions:
            pred_list = []
            param_names = [p.name for p in action.parameters]
            
            # 遍历 preconditions
            for precond in action.preconditions:
                extracted = self._extract_predicates_from_expr(precond, param_names)
                pred_list.extend(extracted)
            
            result[action.name] = pred_list
        
        return result
    
    def _parse_unary_type_predicates(self) -> Dict[str, Dict[int, str]]:
        """解析每个 Action 的 unary type predicates.
        
        识别形如 (TRUCK ?t) 的 unary predicates，用于 untyped domains 的类型约束。
        返回：{action_name: {param_idx: pred_name}}
        """
        result = {}
        
        for action in self.problem.actions:
            unary_types = {}
            
            for pred_name, param_indices in self.action_precond_preds.get(action.name, []):
                # Unary predicate: 只有一个参数，且该参数映射到 action 的某个参数
                if len(param_indices) == 1 and param_indices[0] >= 0:
                    param_idx = param_indices[0]
                    # 存储这个参数的 "predicate type"
                    unary_types[param_idx] = pred_name
            
            result[action.name] = unary_types
        
        return result
    
    def _extract_predicates_from_expr(
        self, expr: FNode, param_names: List[str]
    ) -> List[Tuple[str, List[int]]]:
        """从表达式中提取 predicate 和参数索引映射.
        
        返回: [(pred_name, [param_idx_or_-1, ...])]
        -1 表示该位置是常量而非变量
        """
        result = []
        
        # 如果是 fluent 表达式
        if expr.is_fluent_exp():
            fluent = expr.fluent()
            pred_name = fluent.name
            
            param_indices = []
            for arg in expr.args:
                if arg.is_parameter_exp():
                    pname = arg.parameter().name
                    if pname in param_names:
                        param_indices.append(param_names.index(pname))
                    else:
                        param_indices.append(-1)
                elif arg.is_object_exp():
                    # 常量对象，用特殊标记
                    param_indices.append(-1)
                else:
                    param_indices.append(-1)
            
            result.append((pred_name, param_indices))
        
        # 递归处理子表达式
        for child in expr.args:
            if hasattr(child, 'args'):
                result.extend(self._extract_predicates_from_expr(child, param_names))
        
        return result
    
    def _get_objects(self, type_obj) -> List[Object]:
        return self.objects_by_type.get(type_obj, [])
    
    def _get_param_candidates(self, action: Action, param_index: int) -> List[Object]:
        """获取某个参数在当前状态下的候选对象集合.

        优先使用 PDDL types；在 untyped 域中，结合 unary predicates 进行过滤：
        例如 logistics 里的 (TRUCK ?t)、(LOCATION ?l)。
        """
        # 基于类型的初始候选
        param = action.parameters[param_index]
        type_obj = param.type
        base = list(self.objects_by_type.get(type_obj, []))
        if not base:
            return base

        # 尝试使用 unary type predicates 进一步过滤
        unary_pred_map = self.action_unary_types.get(action.name, {})
        pred_name = unary_pred_map.get(param_index)
        if not pred_name:
            return base

        # 从当前状态 LUT 中获取该 unary predicate 的所有对象
        facts = self.lut.get(pred_name)
        if not facts:
            return base

        allowed: Set[Object] = set()
        for args in facts:
            # 只考虑一元谓词 (P ?x)
            if len(args) == 1:
                allowed.add(args[0])

        if not allowed:
            return base

        filtered = [o for o in base if o in allowed]
        # 如果过滤后为空，则退回到原始集合，避免过度收缩导致死路
        return filtered or base
    
    def update_state(self, state: State):
        """更新状态查找表."""
        self.lut.update_from_state(state)
    
    def explore_one_action(
        self, 
        state: State, 
        action: Action,
        max_residual_tries: int = 50
    ) -> Optional[Tuple[Action, Tuple[Object, ...]]]:
        """对单个 Action Schema 进行锚点采样.
        
        策略：
        1. 尝试从当前状态的事实中找到锚点来固定部分参数
        2. 遍历剩余参数（通常只剩 1 个）
        3. 调用 is_applicable 验证
        """
        params = list(action.parameters)
        n_params = len(params)
        
        # 无参数动作：直接验证
        if n_params == 0:
            if self.sim.is_applicable(state, action, ()):
                return (action, ())
            return None
        
        # 尝试多个锚点，直到找到可行的参数组合
        for anchor_attempt in range(max_residual_tries):
            bindings = self._try_anchor_binding(action, params)
            
            if bindings is None:
                # 没有找到任何锚点，退到 N-1 策略
                break
            
            # 锚点成功：部分参数已绑定
            bound_indices = set(bindings.keys())
            unbound_indices = [i for i in range(n_params) if i not in bound_indices]
            
            if not unbound_indices:
                # 所有参数都已绑定，直接验证
                args = tuple(bindings[i] for i in range(n_params))
                if self.sim.is_applicable(state, action, args):
                    return (action, args)
                # 不可行，继续尝试其他锚点
                continue
            
            # 遍历未绑定的参数组合
            result = self._traverse_unbound(
                state, action, params, bindings, unbound_indices, max(1, max_residual_tries // 10)
            )
            if result is not None:
                return result
            # 这个锚点不行，继续尝试其他锚点
        
        # 所有锚点都失败，退到 N-1 随机 + 1 遍历
        return self._fallback_n_minus_1(state, action, params, max_residual_tries)
    
    def _try_anchor_binding(
        self, action: Action, params: List
    ) -> Optional[Dict[int, Object]]:
        """尝试用当前状态的事实作为锚点来绑定参数.
        
        优先使用"关系谓词"（非 unary type 谓词）作为锚点，
        这样能更好地沿着状态图结构前进，而不是在类型集合里乱跳。
        """
        action_preds = self.action_precond_preds.get(action.name, [])
        if not action_preds:
            return None
        
        # 分离：关系谓词（优先）vs 类型谓词
        relation_preds = []
        type_preds = []
        for pred_name, param_indices in action_preds:
            # 关系谓词：多参数，或者不在 unary_type_pred_names 里
            if len(param_indices) > 1 or pred_name not in self.unary_type_pred_names:
                relation_preds.append((pred_name, param_indices))
            else:
                type_preds.append((pred_name, param_indices))
        
        # 优先用关系谓词，然后才用类型谓词
        random.shuffle(relation_preds)
        random.shuffle(type_preds)
        preds_ordered = relation_preds + type_preds
        
        for pred_name, param_indices in preds_ordered:
            # 从 LUT 中获取该 predicate 的所有真实事实
            facts = self.lut.get(pred_name)
            if not facts:
                continue
            
            # 随机选一个事实作为锚点
            random.shuffle(facts)
            
            for fact_args in facts:
                if len(fact_args) != len(param_indices):
                    continue
                
                # 尝试绑定
                bindings = {}
                valid = True
                
                for arg_idx, param_idx in enumerate(param_indices):
                    if param_idx < 0:
                        continue  # 常量位置，跳过
                    
                    obj = fact_args[arg_idx]
                    expected_type = params[param_idx].type
                    
                    # 类型检查
                    if not self._type_compatible(obj.type, expected_type):
                        valid = False
                        break
                    
                    # 检查是否与已有绑定冲突
                    if param_idx in bindings and bindings[param_idx] != obj:
                        valid = False
                        break
                    
                    bindings[param_idx] = obj
                
                if valid and bindings:
                    return bindings
        
        return None
    
    def _type_compatible(self, obj_type, param_type) -> bool:
        """检查对象类型是否与参数类型兼容（包括继承）."""
        if obj_type == param_type:
            return True
        
        # 检查继承链
        current = obj_type
        while hasattr(current, 'father') and current.father is not None:
            current = current.father
            if current == param_type:
                return True
        
        return False
    
    def _traverse_unbound(
        self,
        state: State,
        action: Action,
        params: List,
        bindings: Dict[int, Object],
        unbound_indices: List[int],
        max_tries: int
    ) -> Optional[Tuple[Action, Tuple[Object, ...]]]:
        """遍历未绑定参数的所有组合."""
        
        n_params = len(params)
        
        # 如果只剩一个未绑定参数，直接遍历
        if len(unbound_indices) == 1:
            idx = unbound_indices[0]
            candidates = self._get_param_candidates(action, idx)
            random.shuffle(candidates)
            
            for cand in candidates[:max_tries]:
                args = [None] * n_params
                for i, obj in bindings.items():
                    args[i] = obj
                args[idx] = cand
                
                args_tuple = tuple(args)
                if self.sim.is_applicable(state, action, args_tuple):
                    return (action, args_tuple)
            
            return None
        
        # 多个未绑定参数：随机采样组合
        tries = 0
        while tries < max_tries:
            args = [None] * n_params
            for i, obj in bindings.items():
                args[i] = obj
            
            # 随机填充未绑定参数
            valid = True
            for idx in unbound_indices:
                candidates = self._get_param_candidates(action, idx)
                if not candidates:
                    valid = False
                    break
                args[idx] = random.choice(candidates)
            
            if not valid:
                break
            
            args_tuple = tuple(args)
            if self.sim.is_applicable(state, action, args_tuple):
                return (action, args_tuple)
            
            tries += 1
        
        return None
    
    def _fallback_n_minus_1(
        self,
        state: State,
        action: Action,
        params: List,
        max_tries: int
    ) -> Optional[Tuple[Action, Tuple[Object, ...]]]:
        """N-1 随机填充 + 1 遍历的回退策略."""
        
        n_params = len(params)
        
        # 选择遍历哪个参数（选候选对象最少的，减少遍历量）
        min_count = float('inf')
        target_idx = 0
        for i, p in enumerate(params):
            count = len(self._get_param_candidates(action, i))
            if 0 < count < min_count:
                min_count = count
                target_idx = i
        
        # 多次尝试不同的 N-1 随机组合
        for _ in range(max(1, max_tries // 10)):
            # 随机填充 N-1 个参数
            fixed_args = [None] * n_params
            valid = True
            
            for i, p in enumerate(params):
                if i == target_idx:
                    continue
                
                objs = self._get_param_candidates(action, i)
                if not objs:
                    valid = False
                    break
                fixed_args[i] = random.choice(objs)
            
            if not valid:
                continue
            
            # 遍历剩下的那个参数
            target_candidates = self._get_param_candidates(action, target_idx)
            random.shuffle(target_candidates)
            
            for cand in target_candidates[:max_tries]:
                fixed_args[target_idx] = cand
                args_tuple = tuple(fixed_args)
                
                if self.sim.is_applicable(state, action, args_tuple):
                    return (action, args_tuple)
        
        return None
    
    def smart_explore(
        self, 
        state: State, 
        max_action_tries: int = 10,
        max_residual_tries: int = 50
    ) -> Optional[Tuple[Action, Tuple[Object, ...]]]:
        """智能探索：尝试找到一个可行的 (action, params) 组合.
        
        Args:
            state: 当前状态
            max_action_tries: 最多尝试多少个不同的 action schema
            max_residual_tries: 每个 action 最多尝试多少个参数组合
        """
        # 更新状态查找表
        self.update_state(state)
        
        # 随机打乱 action 顺序
        actions = list(self.problem.actions)
        random.shuffle(actions)
        
        for action in actions[:max_action_tries]:
            result = self.explore_one_action(state, action, max_residual_tries)
            if result is not None:
                return result
        
        return None


@contextmanager
def fast_setup(problem: Problem):
    """创建模拟器和采样器（无 full grounding）.
    
    返回 (sim, sampler)，sampler 用于智能动作采样。
    """
    with SequentialSimulator(problem) as sim:
        sampler = SmartPartialSampler(problem, sim)
        yield sim, sampler


def _single_walk(
    sim: SequentialSimulator,
    sampler: SmartPartialSampler,
    max_steps: int,
    max_action_tries: int,
    max_residual_tries: int,
    per_state_retries: int,
    return_all_states: bool = False,
) -> Tuple[List[Tuple[Any, Any]], State, Set[int], float, float, List[State]]:
    """单次自回避游走（内部函数）.
    
    Returns:
        actions_taken, final_state, visited, explore_time, apply_time, state_history
    """
    state = sim.get_initial_state()
    visited = {get_state_hash(state)}
    actions_taken: List[Tuple[Any, Any]] = []
    state_history: List[State] = [state] if return_all_states else []
    
    total_explore_time = 0.0
    total_apply_time = 0.0
    
    for step in range(max_steps):
        found_new_state = False
        
        for retry in range(per_state_retries):
            t_explore_start = time.perf_counter()
            result = sampler.smart_explore(state, max_action_tries, max_residual_tries)
            t_explore_end = time.perf_counter()
            total_explore_time += (t_explore_end - t_explore_start)
            
            if result is None:
                break
            
            action, params = result
            
            t_apply_start = time.perf_counter()
            new_state = sim.apply(state, action, params)
            t_apply_end = time.perf_counter()
            total_apply_time += (t_apply_end - t_apply_start)
            
            if new_state is None:
                continue
            
            h = get_state_hash(new_state)
            if h in visited:
                continue
            
            visited.add(h)
            actions_taken.append((action, params))
            state = new_state
            if return_all_states:
                state_history.append(state)
            found_new_state = True
            break
        
        if not found_new_state:
            break
    
    return actions_taken, state, visited, total_explore_time, total_apply_time, state_history


def self_avoiding_walk(
    sim: SequentialSimulator,
    max_steps: int = 50,
    seed: Optional[int] = None,
    sampler: Optional[SmartPartialSampler] = None,
    problem: Optional[Problem] = None,
    max_action_tries: int = 50,
    max_residual_tries: int = 200,
    per_state_retries: int = 10,
    min_steps: int = 1,
    max_walk_retries: int = 5,
    debug: bool = False,
    return_all_states: bool = False,
) -> Tuple[List[Tuple[Any, Any]], State, Set[int], List[State]]:
    """执行自回避随机游走 (锚点采样版).
    
    Args:
        sim: UP SequentialSimulator
        max_steps: 最大步数
        seed: 随机种子
        sampler: SmartPartialSampler 实例（如果为 None 且提供了 problem，会自动创建）
        problem: UP Problem（用于创建 sampler）
        max_action_tries: 每步最多尝试多少个 action schema
        max_residual_tries: 每个 action 最多尝试多少个参数组合
        per_state_retries: 同一状态下最多尝试多少次不同动作来找到新状态
        min_steps: 最少要走的步数，如果达不到会用不同随机种子重试
        max_walk_retries: 为达到 min_steps 最多重试多少次整个 walk
        debug: 是否打印调试信息
        return_all_states: 是否返回所有中间状态（用于 transition 级别数据）
    
    Returns:
        actions, final_state, visited, state_history (if return_all_states=True)
    """
    if seed is not None:
        random.seed(seed)
    
    # 确保有 sampler
    if sampler is None:
        if problem is None:
            raise ValueError("Must provide either sampler or problem")
        sampler = SmartPartialSampler(problem, sim)
    
    best_actions: List[Tuple[Any, Any]] = []
    best_state = sim.get_initial_state()
    best_visited: Set[int] = {get_state_hash(best_state)}
    best_state_history: List[State] = [best_state] if return_all_states else []
    best_explore_time = 0.0
    best_apply_time = 0.0
    
    for attempt in range(max_walk_retries):
        # 每次重试用不同的随机状态
        if attempt > 0:
            random.seed((seed or 0) + attempt * 1000 + int(time.perf_counter() * 1000) % 10000)
        
        actions, state, visited, explore_time, apply_time, state_history = _single_walk(
            sim, sampler, max_steps, max_action_tries, max_residual_tries, per_state_retries,
            return_all_states=return_all_states
        )
        
        # 保留最好的结果
        if len(actions) > len(best_actions):
            best_actions = actions
            best_state = state
            best_visited = visited
            best_state_history = state_history
            best_explore_time = explore_time
            best_apply_time = apply_time
        
        # 达到 min_steps 就停止重试
        if len(best_actions) >= min_steps:
            break
    
    if debug or len(best_actions) > 0:
        print(f"      [WALK] steps={len(best_actions)} explore={best_explore_time:.2f}s apply={best_apply_time:.2f}s", flush=True)
    
    return best_actions, best_state, best_visited, best_state_history


def probe_max_steps(problem: Problem, max_probe_steps: int = 50, seed: int = 42) -> int:
    """探测问题的最大可行步数."""
    try:
        with SequentialSimulator(problem) as sim:
            sampler = SmartPartialSampler(problem, sim)
            actions, _, _, _ = self_avoiding_walk(
                sim, max_probe_steps, seed=seed, sampler=sampler
            )
            return len(actions)
    except Exception:
        return 0
