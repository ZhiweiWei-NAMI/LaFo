import os
import tempfile
import random
from typing import Dict, List, Tuple, Optional

from data_gen.problem_gen.zenotravel import (
    ZenoConfig,
    ZenoGenerator,
    ZenoInstance,
    ZenoState,
)
from data_gen.pddl_exporters.zenotravel_exporter import zeno_problem_pddl
from data_gen.writers.parquet_writer import ParquetShardWriter
from data_gen.writers.jsonl_writer import JSONLShardWriter


def _parse_with_up(domain_path: str, problem_pddl: str):
    from unified_planning.io import PDDLReader

    with tempfile.NamedTemporaryFile("w", suffix=".pddl", delete=False) as tf:
        tf.write(problem_pddl)
        tf.flush()
        tmp_path = tf.name
    try:
        reader = PDDLReader()
        problem = reader.parse_problem(domain_path, tmp_path)
    finally:
        try:
            os.unlink(tmp_path)
        except Exception:
            pass
    return problem


def _enumerate_candidates(inst: ZenoInstance, s: ZenoState) -> Dict[str, List[Tuple[str, ...]]]:
    cand: Dict[str, List[Tuple[str, ...]]] = {"board": [], "debark": [], "fly": [], "zoom": [], "refuel": []}
    # Generate parameter tuples based on instance categories
    for p in inst.people:
        if s.in_person[p] is None:
            c = s.at_person[p]
            for a in inst.aircraft:
                if s.at_aircraft[a] == c:
                    cand["board"].append((p, a, c))
        else:
            a = s.in_person[p]
            if a is not None:
                c = s.at_aircraft[a]
                cand["debark"].append((p, a, c))
    for a in inst.aircraft:
        c1 = s.at_aircraft[a]
        l1 = s.fuel_level[a]
        # fly: one level down
        if l1 >= 1:
            l2 = l1 - 1
            for c2 in inst.cities:
                if c2 != c1:
                    cand["fly"].append((a, c1, c2, f"l{l1}", f"l{l2}"))
        # zoom: two levels down
        if l1 >= 2:
            l2 = l1 - 1
            l3 = l1 - 2
            for c2 in inst.cities:
                if c2 != c1:
                    cand["zoom"].append((a, c1, c2, f"l{l1}", f"l{l2}", f"l{l3}"))
        # refuel: +1 level if available
        if l1 + 1 < len(inst.levels):
            cand["refuel"].append((a, c1, f"l{l1}", f"l{l1+1}"))
    return cand


def generate_zeno_up(
    domain_path: str,
    out_dir: str,
    instances: int,
    trajs_per_inst: int,
    steps_per_traj: int,
    base_seed: int,
    cfg: Optional[ZenoConfig] = None,
    shard_rows: int = 100_000,
    fmt: str = "parquet",
    goal_strategy: str = "uniform",
):
    from tqdm import tqdm
    
    cfg = cfg or ZenoConfig()
    os.makedirs(out_dir, exist_ok=True)
    writer = ParquetShardWriter(os.path.join(out_dir, "parquet"), shard_rows=shard_rows) if fmt == "parquet" else JSONLShardWriter(os.path.join(out_dir, "jsonl"), shard_rows=shard_rows)

    from unified_planning.shortcuts import SequentialSimulator

    try:
        for i in tqdm(range(instances), desc="生成实例(UP)", unit="inst"):
            # Generate random instance and initial state (python-side)
            gen = ZenoGenerator(domain_path, out_dir)
            inst, s0 = gen.gen_instance(base_seed + i, cfg)
            # Build a PDDL problem string and parse with UP
            pddl = zeno_problem_pddl(inst.problem_id, inst, s0, goals=None)
            problem = _parse_with_up(domain_path, pddl)
            # Build action map (robust across UP versions where actions may be a property or a method)
            _acts_attr = getattr(problem, "actions", None)
            if callable(_acts_attr):
                _acts = list(_acts_attr())
            else:
                _acts = list(_acts_attr) if _acts_attr is not None else []
            action_by_name: Dict[str, any] = {a.name: a for a in _acts}
            # Build object map by name
            try:
                all_objs = list(problem.all_objects)
            except Exception:
                # Fallback: traverse types if needed (unlikely here)
                all_objs = []
            obj_by_name: Dict[str, any] = {o.name: o for o in all_objs}
            rng = random.Random(base_seed + i + 999)  # Separate RNG for goal sampling
            with SequentialSimulator(problem=problem, name="tamer") as sim:
                up_state = sim.get_initial_state()
                s = s0
                for traj_id in range(trajs_per_inst):
                    s = s0
                    up_state = sim.get_initial_state()
                    seen = set()
                    trajectory = []  # Cache trajectory for goal assignment
                    
                    # First pass: generate trajectory
                    for step_id in range(steps_per_traj):
                        # Enumerate candidates and filter by UP applicability
                        cand = _enumerate_candidates(inst, s)
                        valid: List[Tuple[str, Tuple[str, ...]]] = []
                        for aname, tuples in cand.items():
                            act = action_by_name.get(aname)
                            if act is None:
                                continue
                            for params in tuples:
                                # map param names -> UP Objects
                                try:
                                    up_params = tuple(obj_by_name[x] for x in params)
                                except KeyError:
                                    continue
                                if sim.is_applicable(up_state, act, up_params):
                                    valid.append((aname, params))
                        if not valid:
                            break
                        aname, params = random.choice(valid)
                        # Apply in UP
                        up_params = tuple(obj_by_name[x] for x in params)
                        up_state = sim.apply(up_state, action_by_name[aname], up_params)
                        # Apply in our python state for serialization
                        s_next = gen.step(inst, s, (aname, list(params)))
                        
                        sh = s_next.hash()
                        if sh in seen:
                            break
                        seen.add(sh)
                        
                        trajectory.append({
                            'state': s,
                            'action_name': aname,
                            'action_params': list(params),
                            'next_state': s_next,
                            'step_id': step_id,
                            'valid_actions': len(valid)
                        })
                        s = s_next
                    
                    # Second pass: write rows with goal information
                    if len(trajectory) == 0:
                        continue
                    
                    for idx, trans in enumerate(trajectory):
                        # Determine goal based on strategy
                        if goal_strategy == "endpoint":
                            # Always use trajectory endpoint (original behavior)
                            goal_idx = len(trajectory) - 1
                        elif goal_strategy == "uniform":
                            # Uniformly sample from future steps [idx+1, len-1]
                            if idx + 1 < len(trajectory):
                                goal_idx = rng.randint(idx + 1, len(trajectory) - 1)
                            else:
                                # Last step: use self as goal (distance=0)
                                goal_idx = idx
                        else:
                            raise ValueError(f"Unknown goal_strategy: {goal_strategy}")
                        
                        goal_state = trajectory[goal_idx]['next_state']
                        goal_distance = goal_idx - idx
                        
                        row = {
                            "problem_id": inst.problem_id,
                            "traj_id": traj_id,
                            "step_id": trans['step_id'],
                            "action_name": trans['action_name'],
                            "action_params": trans['action_params'],
                            "state_t": trans['state'].to_bytes(),
                            "state_next": trans['next_state'].to_bytes(),
                            "goal_state": goal_state.to_bytes(),
                            "goal_distance": goal_distance,
                            "valid_actions": trans['valid_actions'],
                            "seed": base_seed + i,
                        }
                        writer.write_rows([row])
    finally:
        writer.close()
