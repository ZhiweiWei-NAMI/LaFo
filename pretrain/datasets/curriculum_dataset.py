"""Curriculum learning dataset for graph pretraining.

从 trace 数据中读取 transitions，支持 curriculum learning。

Usage:
    ds = CurriculumTransitionDataset("data/trace_smoke", total_steps=100000)
    for step, data in enumerate(ds):
        ds.set_progress(step)  # Update curriculum
"""
from __future__ import annotations

import copy
import json
import multiprocessing
import os
import random
import math
import re
import statistics
from collections import OrderedDict
from dataclasses import dataclass
from typing import Dict, Iterator, List, Optional

import torch
from torch.utils.data import IterableDataset
from torch_geometric.data import HeteroData

from pretrain.graph_build.pyg_builder import PygGraphBuilder
from pretrain.graph_build.hetero_graph import StateGraph, ObjSet, Relation


@dataclass
class TrajectoryWindow:
    """A window of states for Task E (MTM).
    
    Attributes:
        states: List of state literals (each state is a list of literals)
        goal_literals: Goal state literals
        mask_flags: Boolean list, True for masked states
        step_ids: Time step indices in original trace
        domain: Domain name
    """
    states: List[List[str]]
    goal_literals: List[str]
    mask_flags: List[bool]
    step_ids: List[int]
    domain: str


def parse_literal(lit: str) -> Relation:
    """Parse a literal string like 'at(person0,city1)' into a Relation."""
    lit = lit.strip()
    if "(" not in lit:
        return Relation(pred=lit, params=[])
    
    pred, rest = lit.split("(", 1)
    rest = rest.rstrip(")")
    
    if not rest:
        return Relation(pred=pred, params=[])
    
    args = [a.strip() for a in rest.split(",")]
    params = []
    for arg in args:
        match = re.match(r'^([a-zA-Z_]+)', arg)
        if match:
            inferred_type = match.group(1).lower()
        else:
            inferred_type = "object"
        params.append((inferred_type, arg))
    
    return Relation(pred=pred, params=params)


def literals_to_state_graph(literals: List[str]) -> StateGraph:
    """Convert a list of literal strings to a StateGraph."""
    relations = [parse_literal(lit) for lit in literals]
    
    by_type: Dict[str, List[str]] = {}
    seen = set()
    for rel in relations:
        for t, name in rel.params:
            if (t, name) not in seen:
                by_type.setdefault(t, []).append(name)
                seen.add((t, name))
    
    return StateGraph(
        objects=ObjSet(by_type=by_type),
        relations=relations,
    )


class CurriculumTransitionDataset(IterableDataset):
    """Curriculum learning dataset for graph pretraining.
    
    Supports:
    - Task E (MTM): Trajectory-level masked modeling
    - Unified NSP: Next state prediction across entire trajectories
    
    Curriculum controls:
    - Trace length: Start with short traces, gradually increase
    - Window size: Start with small windows, gradually increase
    - Difficulty: Start with traces ending near goal, gradually move to harder start positions
    
    Memory safety:
    - max_edges_per_state: Skip samples with too many edges to prevent OOM
    """
    
    # Default max edges per state (memory-safe value based on 24GB GPU)
    # Data distribution: mean=342, p50=280, p95=1156
    # Updated to 4000 for full coverage (Time for Space strategy)
    DEFAULT_MAX_EDGES = 4000

    def __init__(
        self,
        data_path: str,
        total_steps: int = 100000,
        mask_ratio: float = 0.15,
        seed: int = 42,
        curriculum_warmup: float = 0.3,
        min_trace_len: int = 5,
        max_trace_len: int = 50,
        shuffle_buffer: int = 10000,
        neg_sample_ratio: float = 1.0,
        shared_step: Optional[multiprocessing.Value] = None,
        split: str = 'train',  # 'train' or 'val'
        val_ratio: float = 0.2,
        traces_cache: Optional[Dict] = None,
        # Task E (MTM) parameters
        mode: str = 'transition',  # 'transition' or 'trajectory'
        min_window_size: int = 3,
        max_window_size: int = 16,
        trajectory_mask_ratio: float = 0.15,
        mask_strategy: str = 'random',  # 'random', 'center', 'span'
        max_edges_per_state: int = None,  # Skip samples with too many edges (OOM protection)
        graph_cache_dir: Optional[str] = None,
        graph_cache_max_entries: int = 32,
    ):
        super().__init__()
        
        if os.path.isdir(data_path):
            data_path = os.path.join(data_path, "all_samples.jsonl")
        self.data_path = data_path
        
        self.total_steps = total_steps
        self.mask_ratio = mask_ratio
        self.seed = seed
        self.curriculum_warmup = curriculum_warmup
        self.min_trace_len = min_trace_len
        self.max_trace_len = max_trace_len
        self.shuffle_buffer = shuffle_buffer
        self.neg_sample_ratio = neg_sample_ratio
        self.split = split
        self.val_ratio = val_ratio
        
        # Task E (MTM) parameters
        self.mode = mode
        self.min_window_size = min_window_size
        self.max_window_size = max_window_size
        self.trajectory_mask_ratio = trajectory_mask_ratio
        self.mask_strategy = mask_strategy
        self.max_edges_per_state = max_edges_per_state if max_edges_per_state else self.DEFAULT_MAX_EDGES
        self.graph_cache_dir = graph_cache_dir
        self.graph_cache_max_entries = max(1, int(graph_cache_max_entries))
        self._graph_cache_lru: OrderedDict[str, Dict] = OrderedDict()
        
        # Use shared memory value if provided (for multi-worker DataLoader)
        # Otherwise use local integer (single-process mode)
        self._shared_step = shared_step
        self._local_step = 0
        
        # 按 trace 长度组织
        self.traces_by_length: Dict[int, List[Dict]] = {}
        
        if traces_cache is not None:
            # Reuse preloaded traces
            self.traces_by_length = traces_cache['traces_by_length']
            self._all_traces = traces_cache['all_traces']
            self._search_volumes = traces_cache['search_volumes']
            self.min_search_volume = traces_cache.get('min_search_volume')
            self.max_search_volume = traces_cache.get('max_search_volume')
        else:
            self._load_traces()
        
        self.all_lengths = sorted(self.traces_by_length.keys())
        self.total_traces = sum(len(v) for v in self.traces_by_length.values())
        
        # Only print in main process or if verbose
        if traces_cache is None:
            print(f"[CurriculumDataset] Loaded {self.total_traces} traces ({self.split} split)")
            print(f"  Length range: {min(self.all_lengths)} - {max(self.all_lengths)}")
            print(f"  Curriculum warmup: {curriculum_warmup*100:.0f}% of training")
    
    def _load_traces(self):
        """Load all traces and organize by length."""
        if self.graph_cache_dir:
            self._load_graph_cache_index()
            return

        # Reset containers in case of multiple initializations
        self.traces_by_length = {}
        self._all_traces: List[Dict] = []
        self._search_volumes: List[float] = []

        all_traces = []
        with open(self.data_path, "r") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    d = json.loads(line)
                    all_traces.append(d)
                except json.JSONDecodeError:
                    continue
        
        # Deterministic split based on seed
        rng = random.Random(self.seed)
        rng.shuffle(all_traces)
        
        val_size = int(len(all_traces) * self.val_ratio)
        if self.split == 'val':
            data_subset = all_traces[:val_size]
        else:
            data_subset = all_traces[val_size:]
            
        for d in data_subset:
            length = d.get("trace_length", len(d.get("plan", [])))
            # Ensure length is set
            d["trace_length"] = length
            
            self.traces_by_length.setdefault(length, []).append(d)
            self._all_traces.append(d)

            # Cache for difficulty-aware curriculum
            sv = d.get("search_volume", None)
            if sv is not None:
                try:
                    self._search_volumes.append(float(sv))
                except (TypeError, ValueError):
                    pass

        # Pre-compute global difficulty range if available
        if self._search_volumes:
            self.min_search_volume = min(self._search_volumes)
            self.max_search_volume = max(self._search_volumes)
            self._sorted_search_volumes = sorted(self._search_volumes)
            if len(self._search_volumes) > 1:
                self._search_volume_std = statistics.pstdev(self._search_volumes)
            else:
                self._search_volume_std = None
        else:
            self.min_search_volume = None
            self.max_search_volume = None
            self._sorted_search_volumes = []
            self._search_volume_std = None

    def _load_graph_cache_index(self):
        """Load cached RRSG trace metadata instead of raw JSON traces."""
        self.traces_by_length = {}
        self._all_traces = []
        self._search_volumes = []

        if not self.graph_cache_dir:
            raise RuntimeError("graph_cache_dir must be set before loading graph cache metadata")

        index_path = os.path.join(self.graph_cache_dir, f"{self.split}_index.json")
        if not os.path.exists(index_path):
            raise FileNotFoundError(f"Graph cache index not found: {index_path}")

        with open(index_path, "r") as handle:
            entries = json.load(handle)

        for entry in entries:
            length = int(entry.get("trace_length", 0))
            if length <= 0:
                continue
            entry["trace_length"] = length
            self.traces_by_length.setdefault(length, []).append(entry)
            self._all_traces.append(entry)
            sv = entry.get("search_volume", None)
            if sv is not None:
                try:
                    self._search_volumes.append(float(sv))
                except (TypeError, ValueError):
                    pass

        if self._search_volumes:
            self.min_search_volume = min(self._search_volumes)
            self.max_search_volume = max(self._search_volumes)
            self._sorted_search_volumes = sorted(self._search_volumes)
            if len(self._search_volumes) > 1:
                self._search_volume_std = statistics.pstdev(self._search_volumes)
            else:
                self._search_volume_std = None
        else:
            self.min_search_volume = None
            self.max_search_volume = None
            self._sorted_search_volumes = []
            self._search_volume_std = None

    def _load_cached_trace_payload(self, trace_meta: Dict) -> Dict:
        if not self.graph_cache_dir:
            raise RuntimeError("Graph cache requested but graph_cache_dir is not configured")

        rel_path = trace_meta.get("cache_file")
        if not rel_path:
            raise KeyError("Cached trace metadata missing cache_file")

        abs_path = os.path.join(self.graph_cache_dir, rel_path)
        cached = self._graph_cache_lru.get(abs_path)
        if cached is not None:
            self._graph_cache_lru.move_to_end(abs_path)
            return cached

        payload = torch.load(abs_path, map_location="cpu", weights_only=False)
        self._graph_cache_lru[abs_path] = payload
        while len(self._graph_cache_lru) > self.graph_cache_max_entries:
            self._graph_cache_lru.popitem(last=False)
        return payload

    def _build_unified_from_cached_trace(
        self,
        trace_meta: Dict,
        start_idx: int,
        target_window_size: int,
    ) -> Optional[Dict]:
        payload = self._load_cached_trace_payload(trace_meta)
        graphs_with_next = payload.get("graphs_with_next", [])
        graphs_no_next = payload.get("graphs_no_next", [])
        if not graphs_no_next:
            return None

        if start_idx < 0 or start_idx + target_window_size > len(graphs_no_next):
            return None

        graphs = []
        for offset in range(target_window_size):
            graph_idx = start_idx + offset
            source_graph = (
                graphs_no_next[graph_idx]
                if offset == target_window_size - 1
                else graphs_with_next[graph_idx]
            )
            graphs.append(copy.deepcopy(source_graph))

        return {
            'graphs': graphs,
            'goal_text': payload.get("goal_text", ""),
            'step_ids': list(range(start_idx, start_idx + target_window_size)),
            'domain': payload.get("domain", trace_meta.get("domain")),
        }
    
    def set_progress(self, step: int):
        """Update curriculum progress.
        
        When shared_step is set (multi-worker mode), this updates the shared
        memory value so all DataLoader workers see the current step.
        """
        if self._shared_step is not None:
            with self._shared_step.get_lock():
                self._shared_step.value = step
        else:
            self._local_step = step
    
    @property
    def _current_step(self) -> int:
        """Get current step from shared memory or local variable."""
        if self._shared_step is not None:
            return self._shared_step.value
        return self._local_step
    
    @property
    def progress(self) -> float:
        return min(1.0, self._current_step / max(1, self.total_steps))
    
    @property
    def curriculum_progress(self) -> float:
        """Curriculum progress scalar in [0, 1].

        If ``curriculum_warmup`` is non-positive (e.g., 0.0), we interpret
        this as disabling curriculum entirely and return 1.0 so that the
        full length / difficulty range is available from the beginning.
        """
        if self.curriculum_warmup <= 0.0:
            # No curriculum: always fully unlocked
            return 1.0
        return min(1.0, self.progress / self.curriculum_warmup)
    
    def _get_max_length_for_curriculum(self) -> int:
        cp = self.curriculum_progress
        max_len = self.min_trace_len + cp * (self.max_trace_len - self.min_trace_len)
        return int(max_len)

    def _get_window_size_for_curriculum(self) -> int:
        """Get curriculum-controlled window size for Task E."""
        cp = self.curriculum_progress
        window_size = self.min_window_size + cp * (self.max_window_size - self.min_window_size)
        return int(window_size)
    
    def _get_mask_strategy_for_curriculum(self) -> str:
        """Get curriculum-controlled mask strategy for Task E.
        
        - Warmup (0-30%): 'center' - mask only center frame (easy interpolation)
        - Growth (30-70%): 'random' - random masking
        - Mature (70-100%): 'span' - mask consecutive frames (harder)
        """
        cp = self.curriculum_progress
        if cp < 0.3:
            return 'center'
        elif cp < 0.7:
            return 'random'
        else:
            return 'span'

    def _get_max_difficulty_for_curriculum(self) -> float | None:
        """Get the current upper bound on difficulty (search_volume).

        Difficulty curriculum is implemented as a simple linear schedule
        from the easiest samples (min search_volume) to the hardest
        (max search_volume), controlled by the same curriculum progress
        scalar used for length.

        If search_volume is not available in the dataset, this returns
        None and falls back to length-only curriculum.
        """
        if self.min_search_volume is None or self.max_search_volume is None:
            return None

        cp = self.curriculum_progress  # 0 ~ 1
        return self.min_search_volume + cp * (self.max_search_volume - self.min_search_volume)
    
    def _sample_trace(self, rng: random.Random) -> Dict:
        """Sample a trace using Gaussian-based soft curriculum.
        
        Instead of a hard cutoff, we use a Gaussian distribution centered at
        the current 'target length' (determined by progress) to assign probabilities
        to different trace lengths. This ensures:
        1. Early training focuses on shorter traces but can still see long ones.
        2. Later training focuses on longer traces but retains variety.
        3. The transition is smooth and continuous.
        
        Special Case:
        If curriculum_warmup <= 0.0, we interpret this as "No Curriculum" (Baseline).
        In this case, we use Uniform Sampling across all lengths to ensure a fair
        random baseline, rather than centering the Gaussian at max_len.
        """
        # Baseline: Uniform sampling if curriculum is disabled
        if self.curriculum_warmup <= 0.0:
            chosen_len = rng.choice(self.all_lengths)
            candidates = self.traces_by_length[chosen_len]
            return rng.choice(candidates)

        # Current progress (0.0 to 1.0)
        cp = self.curriculum_progress
        if cp >= 1.0:
            chosen_len = rng.choice(self.all_lengths)
            candidates = self.traces_by_length[chosen_len]
            return rng.choice(candidates)
        
        # Target length (mu) shifts from min_len to max_len
        mu = self.min_trace_len + cp * (self.max_trace_len - self.min_trace_len)
        
        # Standard deviation (sigma) controls the "flatness" of the focus
        # A larger sigma means a flatter distribution (more random).
        # We set it to cover about 1/4 of the total range, ensuring diversity.
        sigma = (self.max_trace_len - self.min_trace_len) / 4.0
        # Ensure sigma isn't too small to avoid numerical issues
        sigma = max(sigma, 2.0)
        
        # Calculate weights for each available length bucket
        weights = []
        for l in self.all_lengths:
            # Gaussian PDF: exp(-0.5 * ((x - mu) / sigma)^2)
            # No need for the normalization constant (1 / (sigma * sqrt(2pi))) since we normalize later
            w = math.exp(-0.5 * ((l - mu) / sigma) ** 2)
            weights.append(w)
            
        # Sample a length based on weights
        chosen_len = rng.choices(self.all_lengths, weights=weights, k=1)[0]
        
        # Sample a trace from that length bucket
        candidates = self.traces_by_length[chosen_len]
        return rng.choice(candidates)
    
    
    def _build_unified_trajectory(
        self,
        tw: TrajectoryWindow,
        builder: PygGraphBuilder
    ) -> Dict:
        """Build HeteroData graphs for unified Next State Prediction.
        
        Each state graph contains:
        - Object nodes (from current state)
        - _s relations: Actual structure of current state (for context)
        - _cand relations: Candidates for NEXT state prediction (with y_exist labels)
          These are added to the CURRENT state graph so their embeddings are computed
          using current state context, preventing data leakage.
        
        For autoregressive NSP: position t predicts relations in state t+1.
        
        Returns a dict with:
        - 'graphs': List of HeteroData
        - 'goal_text': Goal text for encoding
        - 'step_ids': Time step indices
        - 'domain': Domain name
        """
        goal = literals_to_state_graph(tw.goal_literals)
        graphs = []
        
        # We need s_t and s_{t+1} to build graph for step t
        # For the last step, there is no s_{t+1}, so no candidates (inference only context)
        
        for i, state_lits in enumerate(tw.states):
            # OOM protection: estimate TOTAL edge count (current state + candidates)
            # Current state: each relation generates 2 edges per arg (fwd + rev)
            current_edges = sum(
                len(lit.split('(')[1].rstrip(')').split(',')) * 2 if '(' in lit else 0
                for lit in state_lits
            )
            
            # Candidate edges: if s_next exists, estimate positives + negatives
            # Positives ≈ num_relations in s_next, Negatives ≈ positives × neg_ratio
            # Each candidate generates 1 edge per arg (no reverse for _cand)
            candidate_edges = 0
            if i < len(tw.states) - 1:
                next_state_lits = tw.states[i+1]
                num_positives = len(next_state_lits)
                avg_arity = 2.0  # Most relations are binary
                neg_ratio = self.neg_sample_ratio if self.neg_sample_ratio is not None else 1.0
                estimated_negatives = int(num_positives * neg_ratio)
                candidate_edges = int((num_positives + estimated_negatives) * avg_arity)
            
            total_estimated_edges = current_edges + candidate_edges
            if total_estimated_edges > self.max_edges_per_state:
                # Skip this entire trajectory - don't truncate candidates
                return None
            
            s = literals_to_state_graph(state_lits)
            
            # Identify next state (if available within window)
            s_next = None
            if i < len(tw.states) - 1:
                s_next = literals_to_state_graph(tw.states[i+1])
            
            # Build state graph
            # If s_next is provided, builder will add _cand nodes to s representing
            # "what might exist in s_next" (Positives from s_next + Negatives)
            graph = builder.build_state(
                s=s,
                s_next=s_next,
                goal_graph=goal,
                domain_name=tw.domain,
            )
            graphs.append(graph)
        
        # Get goal text for encoding
        goal_text = builder._goal_to_text(goal)
        
        return {
            'graphs': graphs,
            'goal_text': goal_text,
            'step_ids': tw.step_ids,
            'domain': tw.domain,
        }
    
    def _gen_unified(self) -> Iterator[Dict]:
        """Unified trajectory generation for Goal-Conditioned Autoregressive Planning.
        
        All data is trajectories with varying lengths (min 2 for simple transitions).
        Each state graph contains candidate relations with y_exist labels for NSP loss.
        
        Yields dicts with:
        - 'graphs': List of HeteroData (each with _cand nodes and y_exist labels)
        - 'goal_text': Goal text for encoding
        - 'step_ids': Time step indices
        - 'domain': Domain name
        """
        rng = random.Random(self.seed)
        builder = None
        if not self.graph_cache_dir:
            builder = PygGraphBuilder(
                mask_ratio=0.0,  # No relation masking - use y_exist for NSP
                neg_sample_ratio=self.neg_sample_ratio,
                seed=self.seed,
            )
        
        while True:
            cp = self.curriculum_progress
            cp_geom = cp
            use_uniform = cp >= 1.0
            
            # 1. Sample Target Window Size
            # Target window moves from min to max
            win_candidates = list(range(self.min_window_size, self.max_window_size + 1))
            if use_uniform:
                target_window_size = rng.choice(win_candidates)
            else:
                mu_w = self.min_window_size + cp_geom * (self.max_window_size - self.min_window_size)
                sigma_w = max((self.max_window_size - self.min_window_size) / 4.0, 1.0)
                win_weights = [math.exp(-0.5 * ((x - mu_w) / sigma_w) ** 2) for x in win_candidates]
                target_window_size = rng.choices(win_candidates, weights=win_weights, k=1)[0]
            
            # 2. Sample Target Distance from End (Difficulty)
            # We define difficulty 'd' as distance from window end to trace end (goal)
            # d=0 => Window ends at goal (Easiest)
            # d=max => Window ends far from goal (Hardest)
            
            # Estimate max possible distance based on max trace length in dataset
            # (This is an 'ideal' max difficulty, not tied to a specific sampled trace yet)
            global_max_d = max(0, self.max_trace_len - target_window_size)
            
            dist_candidates = list(range(global_max_d + 1))
            if use_uniform:
                target_dist = rng.choice(dist_candidates)
            else:
                mu_d = cp_geom * global_max_d
                sigma_d = max(global_max_d / 4.0, 1.0)
                dist_weights = [math.exp(-0.5 * ((x - mu_d) / sigma_d) ** 2) for x in dist_candidates]
                target_dist = rng.choices(dist_candidates, weights=dist_weights, k=1)[0]
            
            # 3. Determine Required Trace Length
            required_len = target_window_size + target_dist
            
            # 4. Sample a Trace that satisfies L >= required_len
            # We also want to respect the 'Length Curriculum' (prefer L near mu_len)
            # mu_len = min + cp * (max - min)
            mu_len = self.min_trace_len + cp_geom * (self.max_trace_len - self.min_trace_len)
            sigma_len = max((self.max_trace_len - self.min_trace_len) / 4.0, 2.0)
            
            valid_lengths = [l for l in self.all_lengths if l >= required_len]
            
            if not valid_lengths:
                # If generated requirements are too hard (e.g. w=12, d=40 => req=52, but max_len=50)
                # Fallback: Relax d to fit the max available length
                if not self.all_lengths:
                    continue 
                max_avail = self.all_lengths[-1]
                if max_avail < target_window_size:
                    # Even window doesn't fit? Fallback to smallest window or skip
                    target_window_size = min(target_window_size, max_avail)
                    target_dist = 0
                    required_len = target_window_size
                    valid_lengths = [l for l in self.all_lengths if l >= required_len]
                else:
                    target_dist = max(0, max_avail - target_window_size)
                    required_len = target_window_size + target_dist
                    valid_lengths = [l for l in self.all_lengths if l >= required_len]
            
            # Sample length from valid set
            if use_uniform:
                chosen_len = rng.choice(valid_lengths)
            else:
                len_weights = [math.exp(-0.5 * ((l - mu_len) / sigma_len) ** 2) for l in valid_lengths]
                chosen_len = rng.choices(valid_lengths, weights=len_weights, k=1)[0]
            
            # Pick a trace (difficulty-aware if search_volume is available)
            trace_candidates = self.traces_by_length[chosen_len]
            if self.min_search_volume is not None and self.max_search_volume is not None and not use_uniform:
                mu_sv = self.min_search_volume + cp * (self.max_search_volume - self.min_search_volume)
                sigma_sv = max((self.max_search_volume - self.min_search_volume) / 4.0, 1e-6)
                target_sv = rng.gauss(mu_sv, sigma_sv)
                target_sv = min(max(target_sv, self.min_search_volume), self.max_search_volume)
                
                weights_sv = []
                for t in trace_candidates:
                    sv = t.get("search_volume")
                    if sv is None:
                        weights_sv.append(1.0)  # fallback uniform weight
                        continue
                    try:
                        sv_val = float(sv)
                        w = math.exp(-0.5 * ((sv_val - target_sv) / sigma_sv) ** 2)
                        weights_sv.append(w)
                    except (TypeError, ValueError):
                        weights_sv.append(1.0)
                
                # Avoid all-zero weights
                if all(w == 0 for w in weights_sv):
                    trace = rng.choice(trace_candidates)
                else:
                    trace = rng.choices(trace_candidates, weights=weights_sv, k=1)[0]
            else:
                trace = rng.choice(trace_candidates)
            
            if self.graph_cache_dir:
                trace_length = int(trace.get("trace_length", 0))
                if trace_length < 1:
                    continue
                start_idx = chosen_len - target_window_size - target_dist
                start_idx = max(0, min(start_idx, trace_length - target_window_size))
                try:
                    result = self._build_unified_from_cached_trace(trace, start_idx, target_window_size)
                    if result is None:
                        continue
                    yield result
                except Exception as e:
                    print(f"Error loading cached trajectory: {e}")
                    continue
            else:
                domain = trace["domain"]
                transitions = trace["transitions"]
                if len(transitions) < 1:
                    continue

                # 5. Extract Window
                start_idx = chosen_len - target_window_size - target_dist
                
                # Safety clamp (should be covered by logic above, but good for robustness)
                start_idx = max(0, min(start_idx, len(transitions) - target_window_size))
                
                # Get data
                all_states = []
                goal_literals = transitions[0]["goal_literals"]
                for i, t_dict in enumerate(transitions):
                    if i == 0:
                        all_states.append(t_dict["state_literals"])
                    all_states.append(t_dict["next_state_literals"])
                
                window_states = all_states[start_idx : start_idx + target_window_size]
                step_ids = list(range(start_idx, start_idx + target_window_size))
                
                tw = TrajectoryWindow(
                    states=window_states,
                    goal_literals=goal_literals,
                    mask_flags=[False] * target_window_size,
                    step_ids=step_ids,
                    domain=domain,
                )
                
                try:
                    result = self._build_unified_trajectory(tw, builder)
                    if result is None:
                        # Skipped due to OOM protection (graph too large)
                        continue
                    yield result
                except Exception as e:
                    print(f"Error building trajectory: {e}")
                    continue
    
    
    def __iter__(self):
        worker_info = torch.utils.data.get_worker_info()
        
        # Unified: always use trajectory generation
        if worker_info is None:
            return self._gen_unified()
        else:
            # Pass shared_step to worker so it can read real-time progress
            # Use pre-loaded traces cache to avoid re-reading file in worker (memory optimization)
            traces_cache = {
                'traces_by_length': self.traces_by_length,
                'all_traces': self._all_traces,
                'search_volumes': self._search_volumes,
                'min_search_volume': self.min_search_volume,
                'max_search_volume': self.max_search_volume,
            }
            
            ds = CurriculumTransitionDataset(
                self.data_path,
                total_steps=self.total_steps,
                mask_ratio=self.mask_ratio,
                seed=self.seed + worker_info.id + 1,
                curriculum_warmup=self.curriculum_warmup,
                min_trace_len=self.min_trace_len,
                max_trace_len=self.max_trace_len,
                shuffle_buffer=self.shuffle_buffer,
                neg_sample_ratio=self.neg_sample_ratio,
                shared_step=self._shared_step,  # Share step counter with workers
                split=self.split,
                val_ratio=self.val_ratio,
                traces_cache=traces_cache,  # Pass shallow copy of metadata
                # Trajectory parameters - ALL must propagate to workers!
                mode=self.mode,
                min_window_size=self.min_window_size,
                max_window_size=self.max_window_size,
                trajectory_mask_ratio=self.trajectory_mask_ratio,
                mask_strategy=self.mask_strategy,
                # OOM protection
                max_edges_per_state=self.max_edges_per_state,
                graph_cache_dir=self.graph_cache_dir,
                graph_cache_max_entries=self.graph_cache_max_entries,
            )
            return ds._gen_unified()


class StepAwareSampler:
    """Helper to share step count with dataset workers."""
    
    def __init__(self, dataset: CurriculumTransitionDataset):
        self.dataset = dataset
        self._step = 0
    
    def step(self, n: int = 1):
        self._step += n
        self.dataset.set_progress(self._step)
    
    @property
    def current_step(self) -> int:
        return self._step
