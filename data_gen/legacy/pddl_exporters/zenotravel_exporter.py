from typing import Dict, List, Optional
from dataclasses import dataclass
import os

from data_gen.problem_gen.zenotravel import ZenoInstance, ZenoState, ZenoConfig, ZenoGenerator


def _objects_section(inst: ZenoInstance) -> str:
    objs: List[str] = []
    objs.extend(inst.people)
    objs.extend(inst.aircraft)
    objs.extend(inst.cities)
    objs.extend(inst.levels)
    return "    " + " ".join(objs)


def _init_section(inst: ZenoInstance, s: ZenoState) -> str:
    lines: List[str] = []
    for p in inst.people:
        lines.append(f"    (person {p})")
    for a in inst.aircraft:
        lines.append(f"    (aircraft {a})")
    for c in inst.cities:
        lines.append(f"    (city {c})")
    for l in inst.levels:
        lines.append(f"    (flevel {l})")
    # next relations: next l(i) l(i-1)
    for i in range(1, len(inst.levels)):
        lines.append(f"    (next {inst.levels[i]} {inst.levels[i-1]})")
    # positions and fuel
    for a, c in s.at_aircraft.items():
        lines.append(f"    (at {a} {c})")
    for a, lv in s.fuel_level.items():
        lines.append(f"    (fuel-level {a} l{lv})")
    for p, c in s.at_person.items():
        lines.append(f"    (at {p} {c})")
    for p, a in s.in_person.items():
        if a is not None:
            lines.append(f"    (in {p} {a})")
    return "\n".join(lines)


def _goal_section(goals: Dict[str, str]) -> str:
    if not goals:
        return "    (and)"
    lines = ["    (at {} {})".format(p, c) for p, c in goals.items()]
    return "\n".join(lines)


def zeno_problem_pddl(problem_name: str, inst: ZenoInstance, init_state: ZenoState, goals: Optional[Dict[str, str]] = None) -> str:
    goals = goals or {}
    tmpl = """
(define (problem {problem_name})
  (:domain zeno-travel)
  (:objects
{objects}
  )
  (:init
{init}
  )
  (:goal
  (and
{goal}
  )
  )
)
"""
    return tmpl.strip().format(
        problem_name=problem_name,
        objects=_objects_section(inst),
        init=_init_section(inst, init_state),
        goal=_goal_section(goals),
    )


@dataclass
class ValidExportConfig:
    n: int = 100
    goal_people: int = 10


def export_zeno_valid(domain_path: str, out_dir: str, cfg: ValidExportConfig, base_seed: int, zcfg: Optional[ZenoConfig] = None):
    os.makedirs(out_dir, exist_ok=True)
    gen = ZenoGenerator(domain_path, out_dir=out_dir)
    from random import Random
    rng = Random(base_seed)
    for i in range(cfg.n):
        inst, s0 = gen.gen_instance(base_seed + i, zcfg or ZenoConfig())
        k = min(cfg.goal_people, len(inst.people))
        chosen = rng.sample(inst.people, k)
        goals: Dict[str, str] = {}
        for p in chosen:
            # pick a city; may be different from current with high prob
            cur = s0.at_person.get(p)
            cand = inst.cities.copy()
            if cur and len(cand) > 1:
                cand.remove(cur)
            goals[p] = rng.choice(cand)
        pddl = zeno_problem_pddl(f"zeno-valid-{i}", inst, s0, goals)
        with open(os.path.join(out_dir, f"pfile-valid-{i:04d}.pddl"), "w", encoding="utf-8") as f:
            f.write(pddl)
