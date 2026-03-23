#!/usr/bin/env python3
"""
Heuristic functions for A* planning.

Implements various heuristics:
- BlindHeuristic: h=0 (BFS)
- GoalCountHeuristic: Count unsatisfied goal literals
- PlanGFMHeuristic: Use graph prediction similarity
- GPT2Heuristic: Use GPT2 sequence prediction
"""
import hashlib
import os
import random as _random
import re
import time
from abc import ABC, abstractmethod
from collections import Counter, OrderedDict
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import torch
import torch.nn.functional as F


def _hash_text(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def _hash_file(path: Optional[str]) -> Optional[str]:
    if not path or not os.path.exists(path):
        return None
    sha1 = hashlib.sha1()
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(65536)
            if not chunk:
                break
            sha1.update(chunk)
    return sha1.hexdigest()


def _hash_literals(literals: Set[str]) -> str:
    return _hash_text("\n".join(sorted(literals)))


def _deadline_from_timeout(start_time: float, timeout_s: Optional[float]) -> Optional[float]:
    if timeout_s is None or timeout_s <= 0:
        return None
    return start_time + float(timeout_s)


def _min_deadline(*deadlines: Optional[float]) -> Optional[float]:
    valid = [deadline for deadline in deadlines if deadline is not None]
    if not valid:
        return None
    return min(valid)


def _remaining_budget_s(deadline: Optional[float]) -> Optional[float]:
    if deadline is None:
        return None
    return max(0.0, deadline - time.time())


def _timeout_source(deadline: Optional[float], local_deadline: Optional[float]) -> Optional[str]:
    if deadline is not None and time.time() >= deadline:
        return "prepare_timeout"
    if local_deadline is not None and time.time() >= local_deadline:
        return "component_timeout"
    return None


def _hash_schema_literals(
    literals: Set[str],
    object_types: Optional[Dict[str, str]] = None,
) -> str:
    schemas = []
    for lit in literals:
        try:
            rel = parse_pddl_literal(lit, object_types)
            schemas.append(rel.get_schema_text())
        except Exception:
            schemas.append(pddl_to_literal(lit))
    return _hash_text("\n".join(sorted(schemas)))


def _literal_jaccard(a: Set[str], b: Set[str]) -> float:
    union = len(a | b)
    if union == 0:
        return 1.0
    return len(a & b) / union


def _schema_counter(
    literals: Set[str],
    object_types: Optional[Dict[str, str]] = None,
) -> Counter:
    counter: Counter = Counter()
    for lit in literals:
        try:
            rel = parse_pddl_literal(lit, object_types)
            counter[rel.get_schema_text()] += 1
        except Exception:
            counter[pddl_to_literal(lit)] += 1
    return counter


def _counter_jaccard(a: Counter, b: Counter) -> float:
    keys = set(a) | set(b)
    if not keys:
        return 1.0
    inter = sum(min(a.get(key, 0), b.get(key, 0)) for key in keys)
    union = sum(max(a.get(key, 0), b.get(key, 0)) for key in keys)
    if union == 0:
        return 1.0
    return inter / union


class CrossProblemStateCache:
    """In-memory cache shared across problems for one heuristic instance.

    Two things are cached:
    1. exact transition scores for ``(state, next_state, goal-schema)``
    2. state-value estimates for ``(state, goal-schema)``, with optional
       approximate retrieval via literal-overlap buckets
    """

    def __init__(
        self,
        enabled: bool = True,
        max_value_entries: int = 20000,
        max_value_entries_per_bucket: int = 256,
        max_transition_entries: int = 100000,
        approx_min_similarity: float = 0.9,
        max_approx_candidates: int = 64,
    ):
        self.enabled = enabled
        self.max_value_entries = max_value_entries
        self.max_value_entries_per_bucket = max_value_entries_per_bucket
        self.max_transition_entries = max_transition_entries
        self.approx_min_similarity = approx_min_similarity
        self.max_approx_candidates = max_approx_candidates
        self._value_exact: "OrderedDict[Tuple[str, str, str], Dict[str, Any]]" = OrderedDict()
        self._value_buckets: Dict[Tuple[str, str, int, int], "OrderedDict[str, Dict[str, Any]]"] = {}
        self._transition_exact: "OrderedDict[Tuple[str, str, str, str], float]" = OrderedDict()
        self._stats: Dict[str, int] = {
            "state_cache_transition_exact_hits": 0,
            "state_cache_value_exact_hits": 0,
            "state_cache_value_approx_hits": 0,
            "state_cache_transition_misses": 0,
            "state_cache_value_misses": 0,
            "state_cache_transition_writes": 0,
            "state_cache_value_writes": 0,
        }

    def snapshot_stats(self) -> Dict[str, int]:
        return dict(self._stats)

    def delta_stats(self, snapshot: Optional[Dict[str, int]]) -> Dict[str, int]:
        snap = snapshot or {}
        keys = set(self._stats) | set(snap)
        delta = {key: int(self._stats.get(key, 0) - snap.get(key, 0)) for key in keys}
        total_hits = (
            delta.get("state_cache_transition_exact_hits", 0)
            + delta.get("state_cache_value_exact_hits", 0)
            + delta.get("state_cache_value_approx_hits", 0)
        )
        delta["state_cache_hits"] = total_hits
        delta["state_cache_hit"] = int(total_hits > 0)
        delta["state_cache_value_entries"] = len(self._value_exact)
        delta["state_cache_transition_entries"] = len(self._transition_exact)
        return delta

    def _value_bucket_keys(
        self,
        domain_key: str,
        goal_schema_key: str,
        state: Set[str],
        goal: Set[str],
    ) -> List[Tuple[str, str, int, int]]:
        size_bin = len(state) // 4
        unsat = len(goal - state)
        keys = []
        for size_offset in (-1, 0, 1):
            for unsat_offset in (-1, 0, 1):
                keys.append((
                    domain_key,
                    goal_schema_key,
                    max(size_bin + size_offset, 0),
                    max(unsat + unsat_offset, 0),
                ))
        return keys

    def _primary_bucket_key(
        self,
        domain_key: str,
        goal_schema_key: str,
        state: Set[str],
        goal: Set[str],
    ) -> Tuple[str, str, int, int]:
        return self._value_bucket_keys(domain_key, goal_schema_key, state, goal)[4]

    def lookup_transition(
        self,
        domain_key: Optional[str],
        goal_schema_key: Optional[str],
        state: Set[str],
        next_state: Set[str],
        exclude_problem_index: Optional[int] = None,
    ) -> Optional[float]:
        if not self.enabled or not domain_key or not goal_schema_key:
            return None
        key = (
            domain_key,
            goal_schema_key,
            _hash_literals(state),
            _hash_literals(next_state),
        )
        entry = self._transition_exact.get(key)
        if entry is None:
            self._stats["state_cache_transition_misses"] += 1
            return None
        value, problem_index = entry
        if exclude_problem_index is not None and problem_index == exclude_problem_index:
            return None
        self._transition_exact.move_to_end(key)
        self._stats["state_cache_transition_exact_hits"] += 1
        return float(value)

    def store_transition(
        self,
        domain_key: Optional[str],
        goal_schema_key: Optional[str],
        state: Set[str],
        next_state: Set[str],
        value: float,
        problem_index: int = 0,
    ) -> None:
        if not self.enabled or not domain_key or not goal_schema_key:
            return
        key = (
            domain_key,
            goal_schema_key,
            _hash_literals(state),
            _hash_literals(next_state),
        )
        self._transition_exact[key] = (float(value), int(problem_index))
        self._transition_exact.move_to_end(key)
        while len(self._transition_exact) > self.max_transition_entries:
            self._transition_exact.popitem(last=False)
        self._stats["state_cache_transition_writes"] += 1

    def lookup_value(
        self,
        domain_key: Optional[str],
        goal_schema_key: Optional[str],
        state: Set[str],
        goal: Set[str],
        object_types: Optional[Dict[str, str]] = None,
        exclude_problem_index: Optional[int] = None,
    ) -> Optional[float]:
        if not self.enabled or not domain_key or not goal_schema_key:
            return None
        state_hash = _hash_literals(state)
        exact_key = (domain_key, goal_schema_key, state_hash)
        exact_entry = self._value_exact.get(exact_key)
        if exact_entry is not None and (
            exclude_problem_index is None
            or exact_entry.get("problem_index") != exclude_problem_index
        ):
            self._value_exact.move_to_end(exact_key)
            bucket = self._value_buckets.get(exact_entry["bucket_key"])
            if bucket is not None and state_hash in bucket:
                bucket.move_to_end(state_hash)
            self._stats["state_cache_value_exact_hits"] += 1
            return float(exact_entry["value"])

        state_fs = frozenset(state)
        state_schema_counter = _schema_counter(state, object_types)
        best_value = None
        best_similarity = 0.0
        for bucket_key in self._value_bucket_keys(domain_key, goal_schema_key, state, goal):
            bucket = self._value_buckets.get(bucket_key)
            if not bucket:
                continue
            entries = list(bucket.items())[-self.max_approx_candidates:]
            for entry_state_hash, entry in reversed(entries):
                if exclude_problem_index is not None and entry.get("problem_index") == exclude_problem_index:
                    continue
                sim_raw = _literal_jaccard(state_fs, entry["state"])
                sim_schema = _counter_jaccard(state_schema_counter, entry["schema_counter"])
                sim = 0.7 * sim_raw + 0.3 * sim_schema
                if sim > best_similarity:
                    best_similarity = sim
                    penalty = max(0.0, (1.0 - sim) * max(float(entry["value"]), 1.0))
                    best_value = float(entry["value"]) + penalty
                    if sim >= 0.999:
                        break
            if best_similarity >= 0.999:
                break

        if best_value is not None and best_similarity >= self.approx_min_similarity:
            self._stats["state_cache_value_approx_hits"] += 1
            return best_value

        self._stats["state_cache_value_misses"] += 1
        return None

    def store_value(
        self,
        domain_key: Optional[str],
        goal_schema_key: Optional[str],
        state: Set[str],
        goal: Set[str],
        value: float,
        source: str = "plan_graph",
        object_types: Optional[Dict[str, str]] = None,
        problem_index: int = 0,
    ) -> None:
        if not self.enabled or not domain_key or not goal_schema_key:
            return
        if value is None or not np.isfinite(value):
            return
        state_hash = _hash_literals(state)
        exact_key = (domain_key, goal_schema_key, state_hash)
        bucket_key = self._primary_bucket_key(domain_key, goal_schema_key, state, goal)
        entry = {
            "state": frozenset(state),
            "schema_counter": _schema_counter(state, object_types),
            "value": float(value),
            "source": source,
            "bucket_key": bucket_key,
            "problem_index": int(problem_index),
        }

        old_entry = self._value_exact.pop(exact_key, None)
        if old_entry is not None:
            old_bucket = self._value_buckets.get(old_entry["bucket_key"])
            if old_bucket is not None:
                old_bucket.pop(state_hash, None)
                if not old_bucket:
                    self._value_buckets.pop(old_entry["bucket_key"], None)

        self._value_exact[exact_key] = entry
        bucket = self._value_buckets.setdefault(bucket_key, OrderedDict())
        bucket[state_hash] = entry
        bucket.move_to_end(state_hash)

        while len(bucket) > self.max_value_entries_per_bucket:
            old_state_hash, _ = bucket.popitem(last=False)
            self._value_exact.pop((domain_key, goal_schema_key, old_state_hash), None)
        if not bucket:
            self._value_buckets.pop(bucket_key, None)

        while len(self._value_exact) > self.max_value_entries:
            old_exact_key, old_exact_entry = self._value_exact.popitem(last=False)
            old_bucket = self._value_buckets.get(old_exact_entry["bucket_key"])
            if old_bucket is not None:
                old_bucket.pop(old_exact_key[2], None)
                if not old_bucket:
                    self._value_buckets.pop(old_exact_entry["bucket_key"], None)

        self._stats["state_cache_value_writes"] += 1


def pddl_to_literal(pddl_str: str) -> str:
    """Convert pyperplan PDDL string to parse_literal format.

    '(at uav1 loc_1_2)' -> 'at(uav1,loc_1_2)'
    'at uav1 loc_1_2'   -> 'at(uav1,loc_1_2)'
    Already-converted strings like 'at(uav1,loc_1_2)' pass through.
    """
    s = pddl_str.strip()
    # Already in function-call format
    if '(' in s and ',' in s:
        return s
    # Strip outer PDDL parentheses
    if s.startswith('(') and s.endswith(')'):
        s = s[1:-1]
    parts = s.split()
    if len(parts) == 0:
        return pddl_str
    if len(parts) == 1:
        return parts[0]
    return f"{parts[0]}({','.join(parts[1:])})"


def _infer_type_from_name(name: str) -> str:
    match = re.match(r'^([a-zA-Z_]+)', name)
    if match:
        return match.group(1).lower()
    return "object"


def parse_pddl_literal(
    pddl_str: str,
    object_types: Optional[Dict[str, str]] = None,
):
    """Parse a PDDL literal into Relation with type-aware parameters.

    Supports both "(pred a b)" and "pred(a,b)" formats.
    If object_types is provided, it will be used to map arg -> type.
    """
    from pretrain.graph_build.hetero_graph import Relation

    s = pddl_str.strip()
    if s.startswith("(") and s.endswith(")"):
        s = s[1:-1]

    if "(" in s:
        pred, rest = s.split("(", 1)
        rest = rest.rstrip(")")
        args = [a.strip() for a in rest.split(",") if a.strip()]
    else:
        parts = s.split()
        if not parts:
            return Relation(pred=s, params=[])
        pred = parts[0]
        args = parts[1:]

    def _normalize_type(raw_type: Any) -> str:
        if isinstance(raw_type, (list, tuple)):
            if not raw_type:
                return "object"
            raw_type = raw_type[0]
        return getattr(raw_type, "name", str(raw_type))

    params = []
    for arg in args:
        arg_type = None
        if object_types is not None:
            arg_type = object_types.get(arg)
        if arg_type is None:
            arg_type = _infer_type_from_name(arg)
        else:
            arg_type = _normalize_type(arg_type)
        params.append((arg_type, arg))

    return Relation(pred=pred, params=params)


def build_state_graph_from_pddl_literals(
    literals: List[str],
    object_types: Optional[Dict[str, str]] = None,
):
    from pretrain.graph_build.hetero_graph import StateGraph, ObjSet

    relations = [parse_pddl_literal(lit, object_types) for lit in literals]
    by_type: Dict[str, List[str]] = {}
    seen = set()
    for rel in relations:
        for t, name in rel.params:
            if (t, name) not in seen:
                by_type.setdefault(t, []).append(name)
                seen.add((t, name))

    return StateGraph(objects=ObjSet(by_type=by_type), relations=relations)


class Heuristic(ABC):
    """Abstract base class for heuristics."""
    
    @abstractmethod
    def __call__(self, state: Set[str], goal: Set[str]) -> float:
        """Compute heuristic value for a state.
        
        Args:
            state: Current state as set of ground predicates
            goal: Goal state as set of ground predicates
            
        Returns:
            Heuristic value (lower = closer to goal)
        """
        pass
    
    def reset(self):
        """Reset any internal state (called at start of each problem)."""
        pass

    def set_object_types(self, object_types: Dict[str, str]):
        """Provide object -> type mapping for PDDL parsing."""
        self._object_types = object_types

    def batch(self, states: List[Set[str]], goal: Set[str]) -> List[float]:
        """Compute heuristic values for a batch of states (default: per-state calls)."""
        return [self(s, goal) for s in states]


class BlindHeuristic(Heuristic):
    """Blind heuristic h=0. Equivalent to Dijkstra/BFS."""
    
    def __call__(self, state: Set[str], goal: Set[str]) -> float:
        return 0.0


class GoalCountHeuristic(Heuristic):
    """Count number of unsatisfied goal literals."""
    
    def __call__(self, state: Set[str], goal: Set[str]) -> float:
        unsatisfied = goal - state
        return float(len(unsatisfied))


class StripsHeuristic(Heuristic):
    """Use a classical STRIPS heuristic from pyperplan (default: hFF)."""

    def __init__(self, heuristic_name: str = "hff"):
        self.heuristic_name = heuristic_name
        self._heuristic = None
        self._fact_lookup = None

    def set_task(self, task: Any):
        """Bind a grounded pyperplan task to this heuristic."""
        if task is None:
            return
        try:
            from pyperplan.heuristics.relaxation import (
                hFFHeuristic,
                hMaxHeuristic,
                hAddHeuristic,
            )
            from pyperplan.heuristics.lm_cut import LmCutHeuristic
        except Exception as e:
            print(f"Warning: pyperplan heuristics unavailable: {e}")
            return

        mapping = {
            "hff": hFFHeuristic,
            "hmax": hMaxHeuristic,
            "hadd": hAddHeuristic,
            "lmcut": LmCutHeuristic,
        }
        heuristic_cls = mapping.get(self.heuristic_name.lower(), hFFHeuristic)
        self._heuristic = heuristic_cls(task)
        # Map string facts to pyperplan fact objects
        self._fact_lookup = {str(f): f for f in task.facts}

    def __call__(self, state: Set[str], goal: Set[str]) -> float:
        if self._heuristic is None or self._fact_lookup is None:
            return float(len(goal - state))

        facts = {self._fact_lookup[s] for s in state if s in self._fact_lookup}

        class _Node:
            def __init__(self, node_state):
                self.state = node_state

        try:
            return float(self._heuristic(_Node(facts)))
        except Exception:
            return float(len(goal - state))


class RandomNSPHeuristic(Heuristic):
    """Random NSP baseline heuristic – random h per state."""

    def __init__(self, seed: int = 42):
        self._rng = _random.Random(seed)

    def __call__(self, state: Set[str], goal: Set[str]) -> float:
        unsatisfied = goal - state
        if not unsatisfied:
            return 0.0
        # Random score per unsatisfied goal → non-trivial tie-breaking
        score = sum(self._rng.random() for _ in unsatisfied)
        return max(float(len(unsatisfied)) - score, 0.0)


class FrequencyNSPHeuristic(Heuristic):
    """Frequency NSP baseline heuristic using predicate frequency priors."""

    def __init__(self, freq_baseline: Any):
        self.freq_baseline = freq_baseline

    def __call__(self, state: Set[str], goal: Set[str]) -> float:
        unsatisfied = list(goal - state)
        if not unsatisfied or self.freq_baseline is None:
            return float(len(goal - state))
        obj_types = getattr(self, "_object_types", None)
        preds = [parse_pddl_literal(lit, obj_types).pred for lit in unsatisfied]
        probs = self.freq_baseline.predict(preds)
        if probs is None:
            score = 0.0
        elif isinstance(probs, torch.Tensor):
            score = float(probs.sum().item())
        else:
            score = float(np.sum(probs))
        h = float(len(unsatisfied)) - score
        return max(h, 0.0)


class NSPModelHeuristic(Heuristic):
    """Use an NSP baseline model to score candidate relations for planning."""

    def __init__(
        self,
        model: Any,
        device: str = "cuda:0",
        neg_sample_ratio: float = 1.0,
        seed: int = 42,
    ):
        self.model = model
        self.device = device
        self.neg_sample_ratio = neg_sample_ratio
        self.seed = seed

        if self.model is not None:
            self.model.eval()

        self._prediction_cache: Dict[str, Dict[str, float]] = {}
        self._pred_by_pred_cache: Dict[str, Dict[str, float]] = {}

    def reset(self):
        self._prediction_cache = {}
        self._pred_by_pred_cache = {}

    def _state_to_graph(self, state: Set[str], goal: Set[str]):
        from pretrain.graph_build.pyg_builder import PygGraphBuilder
        obj_types = getattr(self, "_object_types", None)

        state_graph = build_state_graph_from_pddl_literals(list(state), obj_types)
        goal_graph = None
        if goal:
            goal_graph = build_state_graph_from_pddl_literals(list(goal), obj_types)

        builder = PygGraphBuilder(mask_ratio=0.0, neg_sample_ratio=self.neg_sample_ratio, seed=self.seed)
        # Use s_next = s to generate candidate relations (positives + negatives)
        return builder.build_state(state_graph, state_graph, goal_graph)

    def _build_prob_maps(self, states: List[Set[str]], goal: Set[str]) -> Tuple[Dict[str, Dict[str, float]], Dict[str, Dict[str, float]]]:
        if self.model is None:
            return {}, {}

        graphs = []
        missing_keys: List[str] = []
        for state in states:
            state_key = str(sorted(state))
            if state_key not in self._prediction_cache:
                graph = self._state_to_graph(state, goal)
                if graph is None:
                    self._prediction_cache[state_key] = {}
                    self._pred_by_pred_cache[state_key] = {}
                else:
                    graphs.append(graph)
                    missing_keys.append(state_key)

        if graphs:
            from torch_geometric.data import Batch
            batched = Batch.from_data_list(graphs).to(self.device)
            with torch.no_grad():
                outputs = self.model(batched)

            prob_by_schema: Dict[str, Dict[str, float]] = {}
            prob_by_pred: Dict[str, Dict[str, float]] = {}

            for ntype, logits in outputs.items():
                if not hasattr(batched[ntype], 'name'):
                    continue
                # PyG Batch.from_data_list wraps Python-list attrs into
                # nested lists (list-of-lists).  Flatten back to [str, ...].
                raw_names = batched[ntype].name
                names: List[str] = []
                for item in raw_names:
                    if isinstance(item, (list, tuple)):
                        names.extend(item)
                    else:
                        names.append(item)
                if not names:
                    continue
                probs = torch.sigmoid(logits.detach()).cpu().tolist()
                ptr = batched[ntype].ptr.tolist() if hasattr(batched[ntype], 'ptr') else [0, len(names)]
                for g_idx in range(len(ptr) - 1):
                    start, end = ptr[g_idx], ptr[g_idx + 1]
                    if start >= end:
                        continue
                    if g_idx >= len(missing_keys):
                        continue
                    state_key = missing_keys[g_idx]
                    schema_map = self._prediction_cache.get(state_key, {})
                    pred_map = self._pred_by_pred_cache.get(state_key, {})
                    for name, prob in zip(names[start:end], probs[start:end]):
                        schema_map[name] = max(schema_map.get(name, 0.0), prob)
                        pred = name.split('(')[0]
                        pred_map[pred] = max(pred_map.get(pred, 0.0), prob)
                    self._prediction_cache[state_key] = schema_map
                    self._pred_by_pred_cache[state_key] = pred_map

            for state_key in missing_keys:
                self._prediction_cache.setdefault(state_key, {})
                self._pred_by_pred_cache.setdefault(state_key, {})

        return self._prediction_cache, self._pred_by_pred_cache

    def __call__(self, state: Set[str], goal: Set[str]) -> float:
        if not goal:
            return 0.0

        state_key = str(sorted(state))
        if state_key not in self._prediction_cache:
            self._build_prob_maps([state], goal)

        schema_map = self._prediction_cache.get(state_key, {})
        pred_map = self._pred_by_pred_cache.get(state_key, {})

        if not schema_map and not pred_map:
            return float(len(goal - state))

        unsatisfied = goal - state
        score = 0.0
        obj_types = getattr(self, "_object_types", None)
        for lit in unsatisfied:
            rel = parse_pddl_literal(lit, obj_types)
            schema = rel.get_schema_text()
            if schema in schema_map:
                score += schema_map[schema]
            else:
                score += pred_map.get(rel.pred, 0.0)

        h = float(len(unsatisfied)) - score
        return max(h, 0.0)

    def batch(self, states: List[Set[str]], goal: Set[str]) -> List[float]:
        if not goal:
            return [0.0 for _ in states]

        self._build_prob_maps(states, goal)

        h_values = []
        for state in states:
            state_key = str(sorted(state))
            schema_map = self._prediction_cache.get(state_key, {})
            pred_map = self._pred_by_pred_cache.get(state_key, {})
            if not schema_map and not pred_map:
                h_values.append(float(len(goal - state)))
                continue
            unsatisfied = goal - state
            score = 0.0
            obj_types = getattr(self, "_object_types", None)
            for lit in unsatisfied:
                rel = parse_pddl_literal(lit, obj_types)
                schema = rel.get_schema_text()
                if schema in schema_map:
                    score += schema_map[schema]
                else:
                    score += pred_map.get(rel.pred, 0.0)
            h = float(len(unsatisfied)) - score
            h_values.append(max(h, 0.0))
        return h_values


class PlanGraphNSPHeuristic(NSPModelHeuristic):
    """Plan-graph heuristic using NSP baseline models.

    Builds a probability-guided plan graph by scoring transitions with
    NSP logits during ``prepare()``, then estimates distances via
    multi-source Dijkstra. Search-time scoring only uses the prepared
    plan graph plus optional hFF fallback.
    """

    def __init__(
        self,
        model: Any,
        device: str = "cuda:0",
        neg_sample_ratio: float = 1.0,
        seed: int = 42,
        max_nodes: int = 80,
        beam_width: int = 3,
        max_depth: int = 20,
        goal_threshold: int = 0,
        scoring_mode: str = "mixed",
        prepare_timeout_s: Optional[float] = 30.0,
        plan_graph_timeout_s: Optional[float] = 20.0,
        use_cross_problem_state_cache: bool = True,
        state_cache_max_entries: int = 20000,
        state_cache_max_transition_entries: int = 100000,
        state_cache_approx_min_similarity: float = 0.9,
    ):
        super().__init__(model, device=device, neg_sample_ratio=neg_sample_ratio, seed=seed)
        self.pg_max_nodes = max_nodes
        self.pg_beam_width = beam_width
        self.pg_max_depth = max_depth
        self.pg_goal_threshold = goal_threshold
        self.scoring_mode = scoring_mode
        self.prepare_timeout_s = prepare_timeout_s
        self.plan_graph_timeout_s = plan_graph_timeout_s

        self._plan_graph_adj: Dict[frozenset, List[frozenset]] = {}
        self._plan_graph_dist: Dict[frozenset, float] = {}
        self._transition_cache: Dict[Tuple[str, str], float] = {}
        self._cross_problem_state_cache = CrossProblemStateCache(
            enabled=use_cross_problem_state_cache,
            max_value_entries=state_cache_max_entries,
            max_transition_entries=state_cache_max_transition_entries,
            approx_min_similarity=state_cache_approx_min_similarity,
        )
        self._problem_index = 0
        self._current_domain_key: Optional[str] = None
        self._current_goal_schema_key: Optional[str] = None
        self._problem_cache_snapshot: Dict[str, int] = self._cross_problem_state_cache.snapshot_stats()
        self._hff = None
        self._hff_fact_lookup: Optional[Dict[str, Any]] = None
        self._hff_node_cls = None
        self._last_prepare_info: Dict[str, Any] = {}

    def reset(self):
        super().reset()
        self._plan_graph_adj = {}
        self._plan_graph_dist = {}
        self._transition_cache = {}
        self._problem_index += 1
        self._current_domain_key = None
        self._current_goal_schema_key = None
        self._problem_cache_snapshot = self._cross_problem_state_cache.snapshot_stats()
        self._last_prepare_info = {}

    def _set_problem_keys(self, goal: Set[str], domain_file: Optional[str]) -> None:
        obj_types = getattr(self, "_object_types", None)
        self._current_domain_key = _hash_file(domain_file) or (domain_file or "unknown-domain")
        self._current_goal_schema_key = _hash_schema_literals(goal, obj_types) if goal else None

    def _store_plan_graph_values(self, goal: Set[str]) -> None:
        obj_types = getattr(self, "_object_types", None)
        for state_fs, dist in self._plan_graph_dist.items():
            self._cross_problem_state_cache.store_value(
                self._current_domain_key,
                self._current_goal_schema_key,
                set(state_fs),
                goal,
                float(dist),
                source="plan_graph",
                object_types=obj_types,
                problem_index=self._problem_index,
            )

    def get_runtime_details(self) -> Dict[str, Any]:
        return self._cross_problem_state_cache.delta_stats(self._problem_cache_snapshot)

    def prepare(
        self,
        init_state: Set[str],
        goal: Set[str],
        get_successors,
        task: Any = None,
        domain_file: Optional[str] = None,
        problem_file: Optional[str] = None,
    ) -> Dict[str, Any]:
        prepare_started_at = time.time()
        prepare_deadline = _deadline_from_timeout(prepare_started_at, self.prepare_timeout_s)
        self._set_problem_keys(goal, domain_file)
        info: Dict[str, Any] = {
            "state_cache_enabled": self._cross_problem_state_cache.enabled,
            "prepare_timeout_s": self.prepare_timeout_s,
            "plan_graph_timeout_s": self.plan_graph_timeout_s,
        }

        plan_graph_info = self.build_plan_graph(
            init_state,
            goal,
            get_successors,
            task=task,
            deadline=prepare_deadline,
        )
        info.update(plan_graph_info)
        self._store_plan_graph_values(goal)
        info["prepare_elapsed_s"] = time.time() - prepare_started_at
        info["prepare_timeout_hit"] = bool(
            info.get("plan_graph_timeout_hit")
            and info.get("plan_graph_timeout_source") == "prepare_timeout"
        )
        self._last_prepare_info = info
        return info

    def set_task(self, task: Any):
        """Bind a grounded pyperplan task to enable hFF scoring."""
        if task is None:
            return
        try:
            from pyperplan.heuristics.relaxation import hFFHeuristic
        except Exception:
            return
        try:
            self._hff = hFFHeuristic(task)
            self._hff_fact_lookup = {str(f): f for f in task.facts}

            class _Node:
                __slots__ = ("state",)
                def __init__(self, s):
                    self.state = s

            self._hff_node_cls = _Node
        except Exception:
            self._hff = None
            self._hff_fact_lookup = None
            self._hff_node_cls = None

    def _h_ff(self, state: Set[str]) -> Optional[float]:
        """Compute hFF for *state* if available."""
        if self._hff is None or self._hff_fact_lookup is None or self._hff_node_cls is None:
            return None
        facts = {self._hff_fact_lookup[s] for s in state if s in self._hff_fact_lookup}
        try:
            return float(self._hff(self._hff_node_cls(facts)))
        except Exception:
            return None

    def _state_to_transition_graph(
        self,
        state: Set[str],
        next_state: Set[str],
        goal: Optional[Set[str]] = None,
    ) -> Any:
        """Build a graph for scoring transition s -> s' with NSP labels."""
        from pretrain.graph_build.pyg_builder import PygGraphBuilder

        obj_types = getattr(self, "_object_types", None)
        state_graph = build_state_graph_from_pddl_literals(list(state), obj_types)
        next_graph = build_state_graph_from_pddl_literals(list(next_state), obj_types)
        goal_graph = None
        if goal:
            goal_graph = build_state_graph_from_pddl_literals(list(goal), obj_types)

        builder = PygGraphBuilder(mask_ratio=0.0, neg_sample_ratio=self.neg_sample_ratio, seed=self.seed)
        return builder.build_state(state_graph, next_graph, goal_graph)

    def _score_transitions_batch(
        self,
        state: Set[str],
        successors: List[Set[str]],
        goal: Set[str],
    ) -> List[float]:
        """Batch-score multiple transitions from *state* at once."""
        state_key = str(sorted(state))
        results: List[Optional[float]] = [None] * len(successors)
        to_infer: List[int] = []  # indices needing inference
        graphs = []

        for i, s_next in enumerate(successors):
            next_key = str(sorted(s_next))
            cached = self._transition_cache.get((state_key, next_key))
            if cached is not None:
                results[i] = cached
            else:
                cross_cached = self._cross_problem_state_cache.lookup_transition(
                    self._current_domain_key,
                    self._current_goal_schema_key,
                    state,
                    s_next,
                    exclude_problem_index=self._problem_index,
                )
                if cross_cached is not None:
                    results[i] = cross_cached
                    self._transition_cache[(state_key, next_key)] = cross_cached
                else:
                    g = self._state_to_transition_graph(state, s_next, goal)
                    if g is None:
                        results[i] = 0.0
                        self._transition_cache[(state_key, next_key)] = 0.0
                    else:
                        to_infer.append(i)
                        graphs.append(g)

        if graphs:
            from torch_geometric.data import Batch
            batched = Batch.from_data_list(graphs).to(self.device)
            B = len(graphs)
            with torch.no_grad():
                outputs = self.model(batched)

            # Per-graph loss accumulation
            losses = [0.0] * B
            counts = [0] * B
            for ntype, logits in outputs.items():
                if 'y_exist' not in batched[ntype]:
                    continue
                targets = batched[ntype]['y_exist'].float().to(logits.device)
                if targets.numel() == 0:
                    continue
                logits_flat = logits.view(-1)
                targets_flat = targets.view(-1)
                per_elem = F.binary_cross_entropy_with_logits(
                    logits_flat, targets_flat, reduction='none',
                )
                ptr = batched[ntype].ptr.tolist() if hasattr(batched[ntype], 'ptr') else [0, len(targets_flat)]
                for g_idx in range(min(len(ptr) - 1, B)):
                    s, e = ptr[g_idx], ptr[g_idx + 1]
                    if s < e:
                        losses[g_idx] += float(per_elem[s:e].sum().cpu())
                        counts[g_idx] += e - s

            for j, orig_idx in enumerate(to_infer):
                score = (losses[j] / counts[j]) if counts[j] > 0 else 0.0
                results[orig_idx] = score
                next_key = str(sorted(successors[orig_idx]))
                self._transition_cache[(state_key, next_key)] = score
                self._cross_problem_state_cache.store_transition(
                    self._current_domain_key,
                    self._current_goal_schema_key,
                    state,
                    successors[orig_idx],
                    score,
                    problem_index=self._problem_index,
                )

        return [r if r is not None else 0.0 for r in results]

    def build_plan_graph(
        self,
        init_state: Set[str],
        goal: Set[str],
        get_successors,
        task: Any = None,
        deadline: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Build a probability-guided plan graph and Dijkstra distances.

        Uses hFF to pre-filter successors (only top-2×beam_width scored
        by NSP) and batched NSP scoring for speed.
        """
        started_at = time.time()
        local_deadline = _deadline_from_timeout(started_at, self.plan_graph_timeout_s)
        effective_deadline = _min_deadline(deadline, local_deadline)
        max_nodes = self.pg_max_nodes
        beam_width = self.pg_beam_width
        max_depth = self.pg_max_depth
        goal_threshold = self.pg_goal_threshold

        # Goal-distance scorer (hFF when task provided)
        _goal_dist_fn = None
        if task is not None:
            try:
                from pyperplan.heuristics.relaxation import hFFHeuristic
                _hff = hFFHeuristic(task)
                _fl = {str(f): f for f in task.facts}

                class _N:
                    __slots__ = ("state",)
                    def __init__(self, s):
                        self.state = s

                def _goal_dist_fn(ss: Set[str]) -> float:
                    facts = {_fl[s] for s in ss if s in _fl}
                    try:
                        return float(_hff(_N(facts)))
                    except Exception:
                        return float(len(goal - ss))
            except Exception:
                pass

        if _goal_dist_fn is None:
            def _goal_dist_fn(ss: Set[str]) -> float:
                return float(len(goal - ss))

        start = frozenset(init_state)
        self._plan_graph_adj = {start: []}
        self._plan_graph_dist = {}

        best_state = start
        best_goal_dist = _goal_dist_fn(init_state)
        terminal: Set[frozenset] = set()

        import heapq
        pq: List[Tuple[float, int, frozenset]] = [(0.0, 0, start)]
        best_cost: Dict[frozenset, float] = {start: 0.0}
        pre_filter_k = beam_width * 2  # hFF pre-filter keeps top-k
        timeout_hit = False
        states_popped = 0
        successors_scored = 0
        timeout_source = None

        while pq and len(best_cost) < max_nodes:
            if effective_deadline is not None and time.time() >= effective_deadline:
                timeout_hit = True
                timeout_source = _timeout_source(deadline, local_deadline)
                break
            cost, depth, cur_fs = heapq.heappop(pq)
            states_popped += 1
            if depth > max_depth:
                continue

            cur_set = set(cur_fs)
            dist = _goal_dist_fn(cur_set)
            if dist < best_goal_dist:
                best_goal_dist = dist
                best_state = cur_fs
            if dist <= goal_threshold:
                terminal.add(cur_fs)
                if len(terminal) >= beam_width:
                    break

            succs = get_successors(cur_set)
            if not succs:
                continue

            # Pre-filter with cheap hFF to avoid expensive NSP on all succs
            succ_with_hff = []
            for action, s_next in succs:
                hff_val = _goal_dist_fn(s_next)
                succ_with_hff.append((hff_val, s_next))
            succ_with_hff.sort(key=lambda x: x[0])
            filtered = [s for _, s in succ_with_hff[:pre_filter_k]]
            successors_scored += len(filtered)

            # Batch NSP scoring
            if effective_deadline is not None and time.time() >= effective_deadline:
                timeout_hit = True
                timeout_source = _timeout_source(deadline, local_deadline)
                break
            scores = self._score_transitions_batch(cur_set, filtered, goal)

            scored = sorted(zip(scores, filtered), key=lambda x: x[0])
            for trans_cost, s_next in scored[:beam_width]:
                next_fs = frozenset(s_next)
                self._plan_graph_adj.setdefault(cur_fs, []).append(next_fs)
                new_cost = cost + trans_cost
                if next_fs not in best_cost or new_cost < best_cost[next_fs]:
                    best_cost[next_fs] = new_cost
                    heapq.heappush(pq, (new_cost, depth + 1, next_fs))

        if not terminal:
            terminal.add(best_state)

        # Multi-source Dijkstra (unit edge weight) from terminal states
        rev_adj: Dict[frozenset, List[frozenset]] = {}
        for src, nbrs in self._plan_graph_adj.items():
            for dst in nbrs:
                rev_adj.setdefault(dst, []).append(src)

        dist_map: Dict[frozenset, float] = {t: 0.0 for t in terminal}
        heap: List[Tuple[float, frozenset]] = [(0.0, t) for t in terminal]
        heapq.heapify(heap)
        while heap:
            if effective_deadline is not None and time.time() >= effective_deadline:
                timeout_hit = True
                timeout_source = _timeout_source(deadline, local_deadline)
                break
            d, node = heapq.heappop(heap)
            if d > dist_map.get(node, float("inf")):
                continue
            for prev in rev_adj.get(node, []):
                nd = d + 1.0
                if nd < dist_map.get(prev, float("inf")):
                    dist_map[prev] = nd
                    heapq.heappush(heap, (nd, prev))

        self._plan_graph_dist = dist_map
        return {
            "plan_graph_timeout_hit": timeout_hit,
            "plan_graph_timeout_source": timeout_source,
            "plan_graph_elapsed_s": time.time() - started_at,
            "plan_graph_nodes": len(best_cost),
            "plan_graph_edges": sum(len(v) for v in self._plan_graph_adj.values()),
            "plan_graph_states_popped": states_popped,
            "plan_graph_successors_scored": successors_scored,
            "plan_graph_terminal_count": len(terminal),
            "plan_graph_remaining_budget_s": _remaining_budget_s(effective_deadline),
        }

    def _h_plan_graph(self, state: Set[str], goal: Set[str]) -> float:
        """Look up or approximate distance from the plan graph."""
        if not self._plan_graph_dist:
            cross_value = self._cross_problem_state_cache.lookup_value(
                self._current_domain_key,
                self._current_goal_schema_key,
                state,
                goal,
                object_types=getattr(self, "_object_types", None),
                exclude_problem_index=self._problem_index,
            )
            return float(cross_value) if cross_value is not None else float("inf")
        fs = frozenset(state)
        dist = self._plan_graph_dist.get(fs)
        if dist is not None:
            return dist
        cross_value = self._cross_problem_state_cache.lookup_value(
            self._current_domain_key,
            self._current_goal_schema_key,
            state,
            goal,
            object_types=getattr(self, "_object_types", None),
            exclude_problem_index=self._problem_index,
        )
        best_extra = float("inf")
        best_d = float("inf")
        for gn, gd in self._plan_graph_dist.items():
            diff = len(fs ^ gn)
            if diff < best_extra or (diff == best_extra and gd < best_d):
                best_extra = diff
                best_d = gd
        local_value = best_d + 1.0 if best_d < float("inf") else float("inf")
        if cross_value is not None and local_value < float("inf"):
            return min(local_value, float(cross_value))
        if cross_value is not None:
            return float(cross_value)
        return local_value

    def __call__(self, state: Set[str], goal: Set[str]) -> float:
        if not goal:
            return 0.0
        unsatisfied = goal - state
        if not unsatisfied:
            return 0.0
        h_pg = self._h_plan_graph(state, goal)
        if self.scoring_mode in ("pg_only", "pg_traj_min"):
            if h_pg < float("inf"):
                return max(h_pg, 0.0)
            return float(len(unsatisfied))

        # mixed mode (aligned with PlanGFM): combine hFF with plan-graph distance
        h_ff = self._h_ff(state)
        h_base = h_ff if h_ff is not None else float(len(unsatisfied))
        if h_pg < float("inf"):
            return max(h_base, h_pg, 0.0)
        return max(h_base, 0.0)

    def batch(self, states: List[Set[str]], goal: Set[str]) -> List[float]:
        if not goal:
            return [0.0 for _ in states]
        return [self(s, goal) for s in states]


class PlanGFMHeuristic(Heuristic):
    """PlanGFM heuristic using transition-scored plan graphs and trajectory landmarks.

    The expensive neural work happens during ``prepare()``:
    1. Build a transition-scored plan graph from the initial state.
    2. Optionally roll out approximate trajectories as landmarks.

    During A* search, the heuristic itself only consults the prepared
    plan-graph distances, trajectory landmarks, and optional hFF scores.
    """

    def __init__(
        self,
        model: Any,
        text_encoder: Any,
        device: str = "cuda:0",
        neg_sample_ratio: float = 1.0,
        n_trajectories: int = 8,
        max_rollout_steps: int = 60,
        seed: int = 42,
        plan_graph_max_nodes: int = 80,
        plan_graph_beam_width: int = 3,
        plan_graph_max_depth: int = 20,
        plan_graph_goal_threshold: int = 0,
        scoring_mode: str = "mixed",
        prepare_timeout_s: Optional[float] = 30.0,
        plan_graph_timeout_s: Optional[float] = 20.0,
        trajectory_timeout_s: Optional[float] = 10.0,
        use_cross_problem_state_cache: bool = True,
        state_cache_max_entries: int = 20000,
        state_cache_max_transition_entries: int = 100000,
        state_cache_approx_min_similarity: float = 0.9,
    ):
        self.model = model
        self.text_encoder = text_encoder
        self.device = device
        self.neg_sample_ratio = neg_sample_ratio
        self.n_trajectories = n_trajectories
        self.max_rollout_steps = max_rollout_steps
        self.seed = seed
        self.plan_graph_max_nodes = plan_graph_max_nodes
        self.plan_graph_beam_width = plan_graph_beam_width
        self.plan_graph_max_depth = plan_graph_max_depth
        self.plan_graph_goal_threshold = plan_graph_goal_threshold
        # mixed: h = max(h_ff, h_pg), pg_only: h = h_pg (goal-count fallback)
        self.scoring_mode = scoring_mode
        self.prepare_timeout_s = prepare_timeout_s
        self.plan_graph_timeout_s = plan_graph_timeout_s
        self.trajectory_timeout_s = trajectory_timeout_s

        self.model.eval()

        self._goal_emb: Optional[torch.Tensor] = None
        self._goal_set: Set[str] = set()
        # Trajectory landmarks:  list of trajectories (each: list of frozensets)
        self._trajectories: List[List[frozenset]] = []
        self._traj_solved: bool = False

        # Plan-graph heuristic caches
        self._plan_graph_adj: Dict[frozenset, List[frozenset]] = {}
        self._plan_graph_dist: Dict[frozenset, float] = {}
        self._transition_cache: Dict[Tuple[str, str], float] = {}
        self._cross_problem_state_cache = CrossProblemStateCache(
            enabled=use_cross_problem_state_cache,
            max_value_entries=state_cache_max_entries,
            max_transition_entries=state_cache_max_transition_entries,
            approx_min_similarity=state_cache_approx_min_similarity,
        )
        self._problem_index = 0
        self._current_domain_key: Optional[str] = None
        self._current_goal_schema_key: Optional[str] = None
        self._problem_cache_snapshot: Dict[str, int] = self._cross_problem_state_cache.snapshot_stats()
        self._pool_cache: Dict[frozenset, torch.Tensor] = {}
        # hFF heuristic cache (optional)
        self._hff = None
        self._hff_fact_lookup: Optional[Dict[str, Any]] = None
        self._hff_node_cls = None
        self._last_prepare_info: Dict[str, Any] = {}

    # ------------------------------------------------------------------
    # lifecycle
    # ------------------------------------------------------------------
    def reset(self):
        self._goal_emb = None
        self._goal_set = set()
        self._trajectories = []
        self._traj_solved = False
        self._plan_graph_adj = {}
        self._plan_graph_dist = {}
        self._transition_cache = {}
        self._problem_index += 1
        self._current_domain_key = None
        self._current_goal_schema_key = None
        self._problem_cache_snapshot = self._cross_problem_state_cache.snapshot_stats()
        self._pool_cache = {}
        self._last_prepare_info = {}

    def _set_problem_keys(self, goal: Set[str], domain_file: Optional[str]) -> None:
        obj_types = getattr(self, "_object_types", None)
        self._current_domain_key = _hash_file(domain_file) or (domain_file or "unknown-domain")
        self._current_goal_schema_key = _hash_schema_literals(goal, obj_types) if goal else None

    def _store_plan_graph_values(self, goal: Set[str]) -> None:
        obj_types = getattr(self, "_object_types", None)
        for state_fs, dist in self._plan_graph_dist.items():
            self._cross_problem_state_cache.store_value(
                self._current_domain_key,
                self._current_goal_schema_key,
                set(state_fs),
                goal,
                float(dist),
                source="plan_graph",
                object_types=obj_types,
                problem_index=self._problem_index,
            )

    def get_runtime_details(self) -> Dict[str, Any]:
        return self._cross_problem_state_cache.delta_stats(self._problem_cache_snapshot)

    def prepare(
        self,
        init_state: Set[str],
        goal: Set[str],
        get_successors,
        task: Any = None,
        domain_file: Optional[str] = None,
        problem_file: Optional[str] = None,
    ) -> Dict[str, Any]:
        if self._goal_emb is None:
            self.set_goal(goal)

        prepare_started_at = time.time()
        prepare_deadline = _deadline_from_timeout(prepare_started_at, self.prepare_timeout_s)
        self._set_problem_keys(goal, domain_file)
        info: Dict[str, Any] = {
            "state_cache_enabled": self._cross_problem_state_cache.enabled,
            "prepare_timeout_s": self.prepare_timeout_s,
            "plan_graph_timeout_s": self.plan_graph_timeout_s,
            "trajectory_timeout_s": self.trajectory_timeout_s,
        }

        plan_graph_info = self.build_plan_graph(
            init_state,
            goal,
            get_successors,
            task=task,
            deadline=prepare_deadline,
        )
        info.update(plan_graph_info)
        self._store_plan_graph_values(goal)
        if self.n_trajectories > 0 and self.max_rollout_steps > 0:
            if prepare_deadline is not None and time.time() >= prepare_deadline:
                info.update({
                    "trajectory_timeout_hit": True,
                    "trajectory_timeout_source": "prepare_timeout_before_rollout",
                    "trajectory_elapsed_s": 0.0,
                    "trajectory_remaining_budget_s": 0.0,
                    "n_trajectories_generated": 0,
                })
            else:
                rollout_info = self.rollout_trajectories(
                    init_state,
                    goal,
                    get_successors,
                    task=task,
                    deadline=prepare_deadline,
                )
                info.update(rollout_info)
        info["prepare_elapsed_s"] = time.time() - prepare_started_at
        info["prepare_timeout_hit"] = bool(
            (info.get("plan_graph_timeout_hit") and info.get("plan_graph_timeout_source") == "prepare_timeout")
            or (
                info.get("trajectory_timeout_hit")
                and str(info.get("trajectory_timeout_source", "")).startswith("prepare_timeout")
            )
        )
        self._last_prepare_info = info
        return info

    def set_task(self, task: Any):
        """Bind a grounded pyperplan task to enable hFF scoring."""
        if task is None:
            return
        try:
            from pyperplan.heuristics.relaxation import hFFHeuristic
        except Exception:
            return
        try:
            self._hff = hFFHeuristic(task)
            self._hff_fact_lookup = {str(f): f for f in task.facts}

            class _Node:
                __slots__ = ("state",)
                def __init__(self, s):
                    self.state = s

            self._hff_node_cls = _Node
        except Exception:
            self._hff = None
            self._hff_fact_lookup = None
            self._hff_node_cls = None

    def set_goal(self, goal: Set[str]):
        """Compute and cache the goal embedding for transition scoring."""
        self._goal_set = set(goal)
        goal_text = ", ".join(sorted(list(goal))[:100])
        with torch.no_grad():
            self._goal_emb = self.text_encoder.encode([goal_text]).to(self.device)

    def _state_to_transition_graph(
        self,
        state: Set[str],
        next_state: Set[str],
        goal: Optional[Set[str]] = None,
    ) -> Any:
        """Build a graph for scoring transition s -> s' with NSP labels."""
        from pretrain.graph_build.pyg_builder import PygGraphBuilder
        obj_types = getattr(self, "_object_types", None)
        state_graph = build_state_graph_from_pddl_literals(list(state), obj_types)
        next_graph = build_state_graph_from_pddl_literals(list(next_state), obj_types)
        goal_graph = None
        if goal:
            goal_graph = build_state_graph_from_pddl_literals(list(goal), obj_types)
        builder = PygGraphBuilder(
            mask_ratio=0.0,
            neg_sample_ratio=self.neg_sample_ratio,
            seed=self.seed,
        )
        return builder.build_state(state_graph, next_graph, goal_graph)

    # ------------------------------------------------------------------
    # Trajectory-aware scoring  (temporal transformer over full path)
    # ------------------------------------------------------------------
    def _encode_state_pool(self, state: Set[str], goal: Optional[Set[str]] = None) -> torch.Tensor:
        """Encode a state graph and return its pool vector (cached).

        Uses a state-only graph (no NSP candidates) so the pool captures
        just the world state.  Result shape: ``[1, hidden]``.
        """
        fs = frozenset(state)
        if fs in self._pool_cache:
            return self._pool_cache[fs]

        from pretrain.graph_build.pyg_builder import PygGraphBuilder
        from torch_geometric.data import Batch

        obj_types = getattr(self, "_object_types", None)
        state_graph = build_state_graph_from_pddl_literals(list(state), obj_types)
        goal_graph = None
        if goal:
            goal_graph = build_state_graph_from_pddl_literals(list(goal), obj_types)

        builder = PygGraphBuilder(mask_ratio=0.0, neg_sample_ratio=0.0, seed=self.seed)
        pyg_data = builder.build_state(state_graph, None, goal_graph)

        if pyg_data is None:
            hidden = getattr(self.model.encoder, "hidden_dim", 512)
            pool = torch.zeros(1, hidden, device=self.device)
            self._pool_cache[fs] = pool
            return pool

        batched = Batch.from_data_list([pyg_data]).to(self.device)
        with torch.no_grad():
            x_dict = self.model.encoder(batched, return_masked_info=False)
            pool = self.model._pool_graph(x_dict, batched)  # [1, hidden]
        self._pool_cache[fs] = pool
        return pool

    def _score_successors_with_trajectory(
        self,
        path_fsets: List[frozenset],
        current_state: Set[str],
        successors: List[Set[str]],
        goal: Set[str],
    ) -> List[float]:
        """Score successors using full trajectory context through temporal transformer.

        Unlike ``_score_transitions_batch`` which feeds length-1 sequences,
        this method reconstructs the BFS path [s_0, …, s_current] and
        prepends those pool vectors so the temporal transformer gets a
        full trajectory of length L+1.  This is PlanGFM's unique advantage
        over single-step NSP baselines.

        Args:
            path_fsets: Frozensets from init to current (inclusive).
            current_state: The current state as a mutable set.
            successors: Candidate next states.
            goal: Goal predicate set.

        Returns:
            List of transition scores (lower = more likely), one per successor.
        """
        K = len(successors)
        if K == 0:
            return []

        # --- 1. Prefix pool vectors (cached, capped at last 8 steps) ---
        MAX_PREFIX = 8
        if len(path_fsets) > MAX_PREFIX:
            path_fsets = path_fsets[-MAX_PREFIX:]
        path_pools = [self._encode_state_pool(set(fs), goal) for fs in path_fsets]

        # --- 2. Build transition graphs for current → succ_i ---
        graphs = []
        valid_idx: List[int] = []
        for i, s_next in enumerate(successors):
            g = self._state_to_transition_graph(current_state, s_next, goal)
            if g is not None:
                graphs.append(g)
                valid_idx.append(i)

        if not graphs:
            return [0.0] * K

        V = len(graphs)

        # --- 3. Batch-encode transition graphs ---
        from torch_geometric.data import Batch
        batched = Batch.from_data_list(graphs).to(self.device)

        with torch.no_grad():
            x_dict = self.model.encoder(batched, return_masked_info=False)
            trans_pools = self.model._pool_graph(x_dict, batched)  # [V, hidden]

        # --- 4. Build trajectory sequences [prefix…, trans_i] ---
        L = len(path_pools)
        if L > 0:
            prefix = torch.cat(path_pools, dim=0)                  # [L, hidden]
            prefix_expanded = prefix.unsqueeze(0).expand(V, -1, -1)  # [V, L, hidden]
            trans_expanded = trans_pools.unsqueeze(1)                # [V, 1, hidden]
            graph_seq = torch.cat([prefix_expanded, trans_expanded], dim=1)  # [V, L+1, hidden]
        else:
            graph_seq = trans_pools.unsqueeze(1)                    # [V, 1, hidden]

        # --- 5. Temporal transformer with goal conditioning ---
        g_emb = self._goal_emb.expand(V, -1) if self._goal_emb is not None else None

        with torch.no_grad():
            refined_seq = self.model.temporal_transformer(graph_seq, goal_emb=g_emb)
            context = refined_seq[:, -1, :]  # [V, hidden] — last position

        # --- 6. Score NSP candidates ---
        losses = [0.0] * V
        counts = [0] * V
        nsp_routing_keys = None

        for ntype in batched.node_types:
            if not ntype.endswith("_cand"):
                continue
            if "y_exist" not in batched[ntype]:
                continue
            x = x_dict.get(ntype)
            if x is None or x.numel() == 0:
                continue
            if not hasattr(batched[ntype], "batch"):
                continue

            node_batch = batched[ntype].batch.to(self.device)
            context_broadcast = context[node_batch]

            if self.model.use_semantic_nsp:
                schema_emb = self.model._get_schema_embedding(ntype, self.device)
                logits = self.model.semantic_nsp_head(
                    x, context_broadcast, schema_emb, keys=nsp_routing_keys,
                )
            else:
                if ntype not in self.model.nsp_head:
                    continue
                combined = torch.cat([x, context_broadcast], dim=-1)
                logits = self.model.nsp_head[ntype](combined).squeeze(-1)

            target = batched[ntype]["y_exist"].to(self.device).float()
            if target.numel() == 0:
                continue
            per_elem = F.binary_cross_entropy_with_logits(
                logits, target, reduction='none',
            )
            ptr = batched[ntype].ptr.tolist() if hasattr(batched[ntype], "ptr") else [0, len(target)]
            for g_idx in range(min(len(ptr) - 1, V)):
                s, e = ptr[g_idx], ptr[g_idx + 1]
                if s < e:
                    losses[g_idx] += float(per_elem[s:e].sum().cpu())
                    counts[g_idx] += e - s

        # --- 7. Map back to original indices ---
        results = [0.0] * K
        for j, orig_idx in enumerate(valid_idx):
            results[orig_idx] = (losses[j] / counts[j]) if counts[j] > 0 else 0.0

        return results

    def _score_transitions_batch(
        self,
        state: Set[str],
        successors: List[Set[str]],
        goal: Set[str],
    ) -> List[float]:
        """Batch-score multiple transitions from *state* using PlanGFM."""
        state_key = str(sorted(state))
        results: List[Optional[float]] = [None] * len(successors)
        to_infer: List[int] = []
        graphs = []

        for i, s_next in enumerate(successors):
            next_key = str(sorted(s_next))
            cached = self._transition_cache.get((state_key, next_key))
            if cached is not None:
                results[i] = cached
            else:
                cross_cached = self._cross_problem_state_cache.lookup_transition(
                    self._current_domain_key,
                    self._current_goal_schema_key,
                    state,
                    s_next,
                    exclude_problem_index=self._problem_index,
                )
                if cross_cached is not None:
                    results[i] = cross_cached
                    self._transition_cache[(state_key, next_key)] = cross_cached
                else:
                    g = self._state_to_transition_graph(state, s_next, goal)
                    if g is None:
                        results[i] = 0.0
                        self._transition_cache[(state_key, next_key)] = 0.0
                    else:
                        to_infer.append(i)
                        graphs.append(g)

        if graphs:
            from torch_geometric.data import Batch
            batched = Batch.from_data_list(graphs).to(self.device)
            B = len(graphs)
            with torch.no_grad():
                x_dict = self.model.encoder(batched, return_masked_info=False)
                g_pool = self.model._pool_graph(x_dict, batched)
                graph_seq = g_pool.unsqueeze(1)
                # Expand goal_emb to match batch size
                g_emb = None
                if self._goal_emb is not None:
                    g_emb = self._goal_emb.expand(B, -1)
                refined_seq = self.model.temporal_transformer(
                    graph_seq,
                    goal_emb=g_emb,
                )
                context = refined_seq[:, 0, :]

                losses = [0.0] * B
                counts = [0] * B
                nsp_routing_keys = None

                for ntype in batched.node_types:
                    if not ntype.endswith("_cand"):
                        continue
                    if "y_exist" not in batched[ntype]:
                        continue
                    x = x_dict.get(ntype)
                    if x is None or x.numel() == 0:
                        continue
                    if not hasattr(batched[ntype], "batch"):
                        continue

                    node_batch = batched[ntype].batch.to(self.device)
                    context_broadcast = context[node_batch]
                    if self.model.use_semantic_nsp:
                        schema_emb = self.model._get_schema_embedding(ntype, self.device)
                        logits = self.model.semantic_nsp_head(
                            x, context_broadcast, schema_emb, keys=nsp_routing_keys,
                        )
                    else:
                        if ntype not in self.model.nsp_head:
                            continue
                        combined = torch.cat([x, context_broadcast], dim=-1)
                        logits = self.model.nsp_head[ntype](combined).squeeze(-1)

                    target = batched[ntype]["y_exist"].to(self.device).float()
                    if target.numel() == 0:
                        continue
                    per_elem = F.binary_cross_entropy_with_logits(
                        logits, target, reduction='none',
                    )
                    ptr = batched[ntype].ptr.tolist() if hasattr(batched[ntype], "ptr") else [0, len(target)]
                    for g_idx in range(min(len(ptr) - 1, B)):
                        s, e = ptr[g_idx], ptr[g_idx + 1]
                        if s < e:
                            losses[g_idx] += float(per_elem[s:e].sum().cpu())
                            counts[g_idx] += e - s

            for j, orig_idx in enumerate(to_infer):
                score = (losses[j] / counts[j]) if counts[j] > 0 else 0.0
                results[orig_idx] = score
                next_key = str(sorted(successors[orig_idx]))
                self._transition_cache[(state_key, next_key)] = score
                self._cross_problem_state_cache.store_transition(
                    self._current_domain_key,
                    self._current_goal_schema_key,
                    state,
                    successors[orig_idx],
                    score,
                    problem_index=self._problem_index,
                )

        return [r if r is not None else 0.0 for r in results]

    def _h_ff(self, state: Set[str]) -> Optional[float]:
        """Compute hFF for *state* if available."""
        if self._hff is None or self._hff_fact_lookup is None or self._hff_node_cls is None:
            return None
        facts = {self._hff_fact_lookup[s] for s in state if s in self._hff_fact_lookup}
        try:
            return float(self._hff(self._hff_node_cls(facts)))
        except Exception:
            return None

    # ------------------------------------------------------------------
    # trajectory rollout
    # ------------------------------------------------------------------
    def rollout_trajectories(
        self,
        init_state: Set[str],
        goal: Set[str],
        get_successors,
        task: Any = None,
        n_trajectories: Optional[int] = None,
        max_steps: Optional[int] = None,
        deadline: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Generate approximate trajectories from *init_state* toward *goal*.

        When a grounded pyperplan *task* is supplied the rollout uses the
        hFF (delete-relaxation) heuristic for scoring — this is critical
        for logistics-style domains where goal-count stays flat until the
        very last delivery step.  Without *task*, falls back to goal-count
        plus Jaccard tie-breaking.

        Args:
            init_state: Initial state predicate set.
            goal: Goal predicate set.
            get_successors: Callable(state) → List[(action, next_state)].
            task: Optional grounded pyperplan task (enables hFF scoring).
            n_trajectories: Number of trajectories to generate.
            max_steps: Maximum steps per trajectory.
        """
        if self._goal_emb is None:
            self.set_goal(goal)

        started_at = time.time()
        local_deadline = _deadline_from_timeout(started_at, self.trajectory_timeout_s)
        effective_deadline = _min_deadline(deadline, local_deadline)
        n_traj = self.n_trajectories if n_trajectories is None else n_trajectories
        max_s = self.max_rollout_steps if max_steps is None else max_steps
        if n_traj <= 0 or max_s <= 0:
            self._trajectories = []
            self._traj_solved = False
            return {
                "trajectory_timeout_hit": False,
                "trajectory_timeout_source": None,
                "trajectory_elapsed_s": 0.0,
                "trajectory_remaining_budget_s": _remaining_budget_s(effective_deadline),
                "n_trajectories_generated": 0,
            }
        rng = _random.Random(self.seed)
        trajectories: List[List[frozenset]] = []
        timeout_hit = False
        timeout_source = None

        # Build a fast hFF scorer when task is available
        _hff_score = None
        if task is not None:
            try:
                from pyperplan.heuristics.relaxation import hFFHeuristic
                _hff = hFFHeuristic(task)
                _fact_lookup = {str(f): f for f in task.facts}

                class _Node:
                    __slots__ = ("state",)
                    def __init__(self, s):
                        self.state = s

                def _hff_score(state_set):
                    facts = {_fact_lookup[s] for s in state_set if s in _fact_lookup}
                    try:
                        return float(_hff(_Node(facts)))
                    except Exception:
                        return float(len(goal - state_set))
            except Exception:
                pass

        for k in range(n_traj):
            if effective_deadline is not None and time.time() >= effective_deadline:
                timeout_hit = True
                timeout_source = _timeout_source(deadline, local_deadline)
                break
            traj: List[frozenset] = [frozenset(init_state)]
            current = set(init_state)
            visited: Set[frozenset] = {frozenset(current)}

            for step in range(max_s):
                if effective_deadline is not None and time.time() >= effective_deadline:
                    timeout_hit = True
                    timeout_source = _timeout_source(deadline, local_deadline)
                    break
                if goal <= current:
                    break
                succs = get_successors(current)
                if not succs:
                    break

                scored = []
                for action, s_next in succs:
                    fs = frozenset(s_next)
                    if fs in visited:
                        continue
                    if _hff_score is not None:
                        h = _hff_score(s_next)
                    else:
                        gc = len(goal - s_next)
                        jaccard = len(goal & s_next) / max(len(goal | s_next), 1)
                        h = gc - jaccard  # lower is better
                    scored.append((h, fs, s_next))

                if not scored:
                    break

                scored.sort(key=lambda x: x[0])
                top_k = min(3, len(scored))
                pick = 0 if k == 0 else rng.randint(0, top_k - 1)
                _, fs, s_next = scored[pick]
                traj.append(fs)
                visited.add(fs)
                current = set(s_next)

            trajectories.append(traj)
            if timeout_hit:
                break

        self._trajectories = trajectories
        self._traj_solved = any(
            goal <= set(t[-1]) for t in trajectories if t
        )
        return {
            "trajectory_timeout_hit": timeout_hit,
            "trajectory_timeout_source": timeout_source,
            "trajectory_elapsed_s": time.time() - started_at,
            "trajectory_remaining_budget_s": _remaining_budget_s(effective_deadline),
            "n_trajectories_generated": len(trajectories),
            "trajectory_any_solved": bool(self._traj_solved),
        }

    def build_plan_graph(
        self,
        init_state: Set[str],
        goal: Set[str],
        get_successors,
        task: Any = None,
        max_nodes: Optional[int] = None,
        beam_width: Optional[int] = None,
        max_depth: Optional[int] = None,
        goal_threshold: Optional[int] = None,
        deadline: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Build a probabilistic plan-graph using PlanGFM transition scores.

        The graph is grown with a probability-guided BFS (priority queue over
        cumulative transition cost).  Terminal nodes are states whose relaxed
        distance to the goal is <= goal_threshold; if none are found, the
        closest state discovered is chosen as the terminal.
        """
        if self._goal_emb is None:
            self.set_goal(goal)

        started_at = time.time()
        local_deadline = _deadline_from_timeout(started_at, self.plan_graph_timeout_s)
        effective_deadline = _min_deadline(deadline, local_deadline)
        max_nodes = self.plan_graph_max_nodes if max_nodes is None else max_nodes
        beam_width = self.plan_graph_beam_width if beam_width is None else beam_width
        max_depth = self.plan_graph_max_depth if max_depth is None else max_depth
        goal_threshold = self.plan_graph_goal_threshold if goal_threshold is None else goal_threshold

        # Goal-distance scorer (hFF when task provided)
        goal_dist = None
        if task is not None:
            try:
                from pyperplan.heuristics.relaxation import hFFHeuristic
                hff = hFFHeuristic(task)
                fact_lookup = {str(f): f for f in task.facts}

                class _Node:
                    __slots__ = ("state",)
                    def __init__(self, s):
                        self.state = s

                def goal_dist(state_set: Set[str]) -> float:
                    facts = {fact_lookup[s] for s in state_set if s in fact_lookup}
                    try:
                        return float(hff(_Node(facts)))
                    except Exception:
                        return float(len(goal - state_set))
            except Exception:
                goal_dist = None

        if goal_dist is None:
            def goal_dist(state_set: Set[str]) -> float:
                return float(len(goal - state_set))

        start = frozenset(init_state)
        self._plan_graph_adj = {start: []}
        self._plan_graph_dist = {}

        best_state = start
        best_goal_dist = goal_dist(init_state)
        terminal: Set[frozenset] = set()

        # Parent pointers for trajectory reconstruction
        parent: Dict[frozenset, frozenset] = {}

        import heapq
        pq: List[Tuple[float, int, frozenset]] = [(0.0, 0, start)]
        best_cost: Dict[frozenset, float] = {start: 0.0}
        timeout_hit = False
        timeout_source = None
        states_popped = 0
        successors_scored = 0

        def _reconstruct_path(node_fs: frozenset) -> List[frozenset]:
            """Reconstruct path from root to *node_fs* via parent pointers."""
            path = [node_fs]
            while path[-1] in parent:
                path.append(parent[path[-1]])
            path.reverse()
            return path

        while pq and len(best_cost) < max_nodes:
            if effective_deadline is not None and time.time() >= effective_deadline:
                timeout_hit = True
                timeout_source = _timeout_source(deadline, local_deadline)
                break
            cost, depth, state = heapq.heappop(pq)
            states_popped += 1
            if depth > max_depth:
                continue

            state_set = set(state)
            dist = goal_dist(state_set)
            if dist < best_goal_dist:
                best_goal_dist = dist
                best_state = state
            if dist <= goal_threshold:
                terminal.add(state)
                if len(terminal) >= beam_width:
                    break

            succs = get_successors(state_set)
            if not succs:
                continue

            # Pre-filter with goal_dist, keep 2× beam_width candidates
            pre_filter_k = beam_width * 2
            succ_with_dist = []
            for action, s_next in succs:
                d = goal_dist(s_next)
                succ_with_dist.append((d, s_next))
            succ_with_dist.sort(key=lambda x: x[0])
            filtered = [s for _, s in succ_with_dist[:pre_filter_k]]
            successors_scored += len(filtered)

            # Fair comparison with other neural PlanGraph baselines:
            # score transitions (s -> s') directly with batched NSP loss.
            if effective_deadline is not None and time.time() >= effective_deadline:
                timeout_hit = True
                timeout_source = _timeout_source(deadline, local_deadline)
                break
            scores = self._score_transitions_batch(state_set, filtered, goal)

            scored = sorted(zip(scores, filtered), key=lambda x: x[0])
            for trans_cost, s_next in scored[:beam_width]:
                next_fs = frozenset(s_next)
                self._plan_graph_adj.setdefault(state, []).append(next_fs)
                if next_fs not in parent and next_fs != start:
                    parent[next_fs] = state
                new_cost = cost + trans_cost
                if next_fs not in best_cost or new_cost < best_cost[next_fs]:
                    best_cost[next_fs] = new_cost
                    heapq.heappush(pq, (new_cost, depth + 1, next_fs))

        if not terminal:
            terminal.add(best_state)

        # Multi-source Dijkstra (unit edge weight) from terminal states
        rev_adj: Dict[frozenset, List[frozenset]] = {}
        for src, nbrs in self._plan_graph_adj.items():
            for dst in nbrs:
                rev_adj.setdefault(dst, []).append(src)

        dist_map: Dict[frozenset, float] = {t: 0.0 for t in terminal}
        heap: List[Tuple[float, frozenset]] = [(0.0, t) for t in terminal]
        heapq.heapify(heap)
        while heap:
            if effective_deadline is not None and time.time() >= effective_deadline:
                timeout_hit = True
                timeout_source = _timeout_source(deadline, local_deadline)
                break
            d, node = heapq.heappop(heap)
            if d > dist_map.get(node, float("inf")):
                continue
            for prev in rev_adj.get(node, []):
                nd = d + 1.0
                if nd < dist_map.get(prev, float("inf")):
                    dist_map[prev] = nd
                    heapq.heappush(heap, (nd, prev))

        self._plan_graph_dist = dist_map
        return {
            "plan_graph_timeout_hit": timeout_hit,
            "plan_graph_timeout_source": timeout_source,
            "plan_graph_elapsed_s": time.time() - started_at,
            "plan_graph_nodes": len(best_cost),
            "plan_graph_edges": sum(len(v) for v in self._plan_graph_adj.values()),
            "plan_graph_states_popped": states_popped,
            "plan_graph_successors_scored": successors_scored,
            "plan_graph_terminal_count": len(terminal),
            "plan_graph_remaining_budget_s": _remaining_budget_s(effective_deadline),
        }

    def _h_traj(self, state: Set[str]) -> Optional[float]:
        """Estimate remaining steps from trajectory landmarks.

        Uses symmetric-difference distance to find the closest waypoint
        in each trajectory and returns the minimum remaining-step
        estimate across all trajectories.  Only trajectories that
        actually reached the goal are used for distance estimation;
        incomplete trajectories are ignored.
        """
        if not self._trajectories:
            return None
        fs = frozenset(state)
        best_h: Optional[float] = None
        for traj in self._trajectories:
            traj_len = len(traj) - 1
            if traj_len <= 0:
                continue
            # Only trust trajectories that reached the goal
            if not self._traj_solved:
                continue
            if not (self._goal_set <= set(traj[-1])):
                continue  # this trajectory didn't solve the problem
            best_idx = 0
            best_dist = float("inf")
            for i, wp in enumerate(traj):
                dist = len(fs ^ wp)  # symmetric difference
                if dist < best_dist:
                    best_dist = dist
                    best_idx = i
            remaining = traj_len - best_idx
            if best_h is None or remaining < best_h:
                best_h = remaining
        return best_h

    # ------------------------------------------------------------------
    # public interface
    # ------------------------------------------------------------------
    def _h_plan_graph(self, state: Set[str]) -> float:
        """Look up or approximate distance from the plan graph.

        If *state* is in the graph, return its Dijkstra distance directly.
        Otherwise find the closest graph node (by symmetric difference)
        and return its distance + 1 as an approximation.
        """
        if not self._plan_graph_dist:
            cross_value = self._cross_problem_state_cache.lookup_value(
                self._current_domain_key,
                self._current_goal_schema_key,
                state,
                self._goal_set,
                object_types=getattr(self, "_object_types", None),
                exclude_problem_index=self._problem_index,
            )
            return float(cross_value) if cross_value is not None else float("inf")
        fs = frozenset(state)
        dist = self._plan_graph_dist.get(fs)
        if dist is not None:
            return dist
        cross_value = self._cross_problem_state_cache.lookup_value(
            self._current_domain_key,
            self._current_goal_schema_key,
            state,
            self._goal_set,
            object_types=getattr(self, "_object_types", None),
            exclude_problem_index=self._problem_index,
        )
        # Approximate: nearest graph node by symmetric-difference
        best_extra = float("inf")
        best_d = float("inf")
        for gn, gd in self._plan_graph_dist.items():
            diff = len(fs ^ gn)
            if diff < best_extra or (diff == best_extra and gd < best_d):
                best_extra = diff
                best_d = gd
        local_value = best_d + 1.0 if best_d < float("inf") else float("inf")
        if cross_value is not None and local_value < float("inf"):
            return min(local_value, float(cross_value))
        if cross_value is not None:
            return float(cross_value)
        return local_value

    def _compute_h(self, state: Set[str], goal: Set[str]) -> float:
        unsatisfied = goal - state
        if not unsatisfied:
            return 0.0
        h_pg = self._h_plan_graph(state)
        h_traj = self._h_traj(state)

        if self.scoring_mode in ("pg_only", "pg_traj_min"):
            candidates: List[float] = []
            if h_pg < float("inf"):
                candidates.append(h_pg)
            if h_traj is not None:
                candidates.append(float(h_traj))
            if candidates:
                if self.scoring_mode == "pg_traj_min":
                    return max(min(candidates), 0.0)
                return max(*candidates, 0.0)
            return float(len(unsatisfied))

        # mixed mode (PlanGFM): combine hFF + plan-graph + trajectory landmarks
        h_ff = self._h_ff(state)
        h_base = h_ff if h_ff is not None else float(len(unsatisfied))
        candidates = [h_base]
        if h_pg < float("inf"):
            candidates.append(h_pg)
        if h_traj is not None:
            candidates.append(float(h_traj))
        return max(*candidates, 0.0)

    def __call__(self, state: Set[str], goal: Set[str]) -> float:
        if not goal:
            return 0.0
        if self._goal_emb is None:
            self.set_goal(goal)
        return self._compute_h(state, goal)

    def batch(self, states: List[Set[str]], goal: Set[str]) -> List[float]:
        if not goal:
            return [0.0] * len(states)
        if self._goal_emb is None:
            self.set_goal(goal)
        return [self._compute_h(s, goal) for s in states]


class GPT2Heuristic(Heuristic):
    """Use GPT2 sequence prediction as heuristic.
    
    Serializes state and goal, uses GPT2 to predict next state,
    then compares successors to prediction.
    """
    
    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        device: str = "cuda:0",
    ):
        """
        Args:
            model: Trained GPT2 model for planning
            tokenizer: GPT2 tokenizer
            device: Device for inference
        """
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        
        self.model.eval()
        self._goal: Set[str] = set()
        self._prediction_cache: Dict[str, str] = {}
    
    def reset(self):
        self._goal = set()
        self._prediction_cache = {}
    
    def set_goal(self, goal: Set[str]):
        self._goal = goal
    
    def _serialize_state(self, state: Set[str]) -> str:
        """Convert state to string for GPT2."""
        return " ; ".join(sorted(state))
    
    def _get_prediction(self, state: Set[str]) -> str:
        """Get GPT2 prediction for next state."""
        state_key = str(sorted(state))
        if state_key in self._prediction_cache:
            return self._prediction_cache[state_key]
        
        # Build prompt
        state_str = self._serialize_state(state)
        goal_str = self._serialize_state(self._goal)
        prompt = f"State: {state_str}\nGoal: {goal_str}\nNext state:"
        
        # Generate
        with torch.no_grad():
            inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=100,
                num_return_sequences=1,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )
            predicted = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # Extract predicted next state
        if "Next state:" in predicted:
            pred_state = predicted.split("Next state:")[-1].strip()
        else:
            pred_state = ""
        
        self._prediction_cache[state_key] = pred_state
        return pred_state
    
    def _compute_similarity(self, state: Set[str], prediction: str) -> float:
        """Compute similarity between state and prediction string."""
        state_str = self._serialize_state(state)
        
        # Simple character-level similarity
        state_set = set(state_str.split(" ; "))
        pred_set = set(prediction.split(" ; "))
        
        if not pred_set:
            return 0.0
        
        intersection = len(state_set & pred_set)
        union = len(state_set | pred_set)
        
        return intersection / max(union, 1)
    
    def __call__(self, state: Set[str], goal: Set[str]) -> float:
        """Compute heuristic using GPT2 prediction similarity."""
        if not self._goal:
            self.set_goal(goal)
        
        # Fallback to goal count if model not available
        try:
            prediction = self._get_prediction(state)
            similarity = self._compute_similarity(state, prediction)
            
            # Higher similarity to prediction = lower h (prioritized)
            # Combine with goal count for robustness
            goal_count = float(len(goal - state))
            
            # h = goal_count - similarity_bonus
            h = goal_count * (1.0 - 0.3 * similarity)
            return max(0.0, h)
            
        except Exception:
            return float(len(goal - state))
