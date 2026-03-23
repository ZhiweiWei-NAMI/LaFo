#!/usr/bin/env python3
"""阶段一：离线标定 (Offline Profiling).

目标：建立"参数能力表"，回答：
- 这组参数生成的地图有多大 (N_objects)?
- 最多能支持走多少步而不死循环 (max_viable_steps)?

Usage:
    python -m data_gen.calibrate_generators --workers 4
"""
from __future__ import annotations

import argparse
import json
import random
import time
import concurrent.futures
from typing import Dict, Any, List, Optional, Tuple, Union

import unified_planning as up
from unified_planning.io import PDDLReader

from data_gen.problem_gen import generators
from data_gen.walker import self_avoiding_walk, fast_setup

# 禁用 credits 输出
up.shortcuts.get_environment().credits_stream = None

# 参数范围类型
ParamRange = Dict[str, Union[Tuple[int, int], str, int, float]]

# 所有 11 个可用 domain 的参数范围
PARAM_RANGES: Dict[str, List[ParamRange]] = {
    # Stage 1: Simple
    "visitall": [
        {"size": (3, 4), "ratio": 50},
        {"size": (5, 6), "ratio": 50},
        {"size": (7, 9), "ratio": 50},
        {"size": (10, 15), "ratio": 50},
    ],
    "hanoi": [
        {"n_discs": (3, 3)},
        {"n_discs": (4, 4)},
        {"n_discs": (5, 5)},
        {"n_discs": (6, 7)},
    ],
    "ferry": [
        {"locations": (4, 6), "cars": (1, 3)},
        {"locations": (7, 12), "cars": (3, 6)},
        {"locations": (13, 20), "cars": (6, 10)},
        {"locations": (21, 40), "cars": (10, 20)},
    ],
    "gripper": [
        {"n_balls": (2, 4)},
        {"n_balls": (5, 8)},
        {"n_balls": (9, 15)},
        {"n_balls": (16, 30)},
    ],
    # Stage 2: Medium
    "satellite": [
        {"satellites": (1, 1), "instruments": (2, 2), "modes": (2, 2), "targets": (2, 3), "observations": (2, 3)},
        {"satellites": (2, 2), "instruments": (2, 3), "modes": (2, 3), "targets": (4, 6), "observations": (4, 8)},
        {"satellites": (3, 4), "instruments": (3, 4), "modes": (3, 4), "targets": (6, 12), "observations": (8, 15)},
        {"satellites": (4, 6), "instruments": (4, 6), "modes": (3, 5), "targets": (10, 20), "observations": (15, 40)},
    ],
    "mprime": [
        {"locations": (3, 4), "max_fuel": (3, 3), "max_space": (2, 2), "vehicles": (1, 1), "cargos": (2, 3)},
        {"locations": (5, 6), "max_fuel": (4, 4), "max_space": (3, 3), "vehicles": (2, 2), "cargos": (3, 5)},
        {"locations": (7, 10), "max_fuel": (5, 5), "max_space": (3, 4), "vehicles": (2, 3), "cargos": (5, 8)},
        {"locations": (10, 15), "max_fuel": (6, 6), "max_space": (4, 5), "vehicles": (3, 4), "cargos": (8, 12)},
    ],
    "grid": [
        {"x": (3, 4), "y": (3, 4), "types": (2, 2), "keys": (2, 3), "locks": (2, 3), "prob": 50},
        {"x": (5, 6), "y": (5, 6), "types": (3, 3), "keys": (3, 5), "locks": (3, 5), "prob": 50},
        {"x": (7, 9), "y": (7, 9), "types": (4, 4), "keys": (5, 8), "locks": (5, 8), "prob": 50},
        {"x": (10, 12), "y": (10, 12), "types": (5, 6), "keys": (8, 12), "locks": (8, 12), "prob": 50},
    ],
    # Stage 3: Complex
    "zenotravel": [
        {"cities": (3, 4), "planes": (1, 1), "people": (2, 3)},
        {"cities": (5, 7), "planes": (2, 2), "people": (4, 6)},
        {"cities": (8, 12), "planes": (3, 4), "people": (6, 10)},
        {"cities": (12, 20), "planes": (4, 6), "people": (10, 20)},
    ],
    "logistics": [
        {"airplanes": (1, 1), "cities": (2, 2), "city_size": (2, 2), "packages": (2, 3)},
        {"airplanes": (1, 2), "cities": (3, 4), "city_size": (2, 3), "packages": (4, 6)},
        {"airplanes": (2, 3), "cities": (4, 6), "city_size": (3, 4), "packages": (6, 10)},
        {"airplanes": (3, 5), "cities": (6, 10), "city_size": (3, 5), "packages": (10, 20)},
    ],
    "driverlog": [
        {"junctions": (4, 5), "drivers": (1, 1), "packages": (2, 3), "trucks": (1, 2)},
        {"junctions": (6, 8), "drivers": (2, 2), "packages": (4, 6), "trucks": (2, 3)},
        {"junctions": (9, 12), "drivers": (3, 3), "packages": (6, 10), "trucks": (3, 4)},
        {"junctions": (12, 20), "drivers": (4, 5), "packages": (10, 15), "trucks": (4, 6)},
    ],
    "rovers": [
        {"rovers": (1, 1), "waypoints": (4, 5), "objectives": (2, 2), "cameras": (1, 1), "goals": (2, 3)},
        {"rovers": (2, 2), "waypoints": (6, 8), "objectives": (3, 4), "cameras": (2, 2), "goals": (4, 6)},
        {"rovers": (3, 3), "waypoints": (8, 12), "objectives": (4, 6), "cameras": (3, 3), "goals": (6, 10)},
        {"rovers": (4, 5), "waypoints": (12, 18), "objectives": (6, 10), "cameras": (4, 5), "goals": (10, 15)},
    ],
}


def get_level_anchor(ranges: ParamRange) -> Dict[str, Any]:
    """获取该 level 的锚点配置 (区间中点)."""
    config = {}
    for key, value in ranges.items():
        if isinstance(value, tuple) and len(value) == 2:
            config[key] = (value[0] + value[1]) // 2
        else:
            config[key] = value
    return config


def probe_config(
    domain_str: str,
    generator_name: str,
    params: Dict[str, Any],
    max_probe_steps: int = 50,
) -> Optional[Dict[str, Any]]:
    """探测参数能力 (多进程安全版本，带时间统计)."""
    reader = PDDLReader()
    seed = 42
    
    # 多进程下需要重新获取 generator
    generator_fn = generators.get_generator(generator_name)

    # === 时间统计 ===
    t0 = time.perf_counter()
    problem_pddl = generator_fn(seed=seed, **params)
    t1 = time.perf_counter()
    
    problem = reader.parse_problem_string(domain_str, problem_pddl)
    t2 = time.perf_counter()
    
    n_objects = len(list(problem.all_objects))
    
    # 锚点采样模拟器初始化（无 full grounding）
    with fast_setup(problem) as (sim, sampler):
        t3 = time.perf_counter()
        actions, _, _, _ = self_avoiding_walk(
            sim, max_probe_steps, seed=seed, sampler=sampler,
            min_steps=10, max_walk_retries=5
        )
    t4 = time.perf_counter()
    
    # 打印时间统计（setup = simulator init + sampler 构建，无 grounding）
    print(f"    [TIME] {generator_name} | gen={t1-t0:.2f}s parse={t2-t1:.2f}s setup={t3-t2:.2f}s walk={t4-t3:.2f}s total={t4-t0:.2f}s", flush=True)
    
    return {"params": params, "n_objects": n_objects, "max_viable_steps": len(actions)}


def calibrate_domain_task(args: Tuple) -> Optional[Dict[str, Any]]:
    """单个 Domain 的标定任务 (用于多进程)."""
    domain_name, domain_path, domain_score, param_ranges = args
    
    with open(domain_path, 'r') as f:
        domain_str = f.read()

    configs = []
    for level_idx, ranges in enumerate(param_ranges):
        anchor_params = get_level_anchor(ranges)
        result = probe_config(domain_str, domain_name, anchor_params)
        
        if result:
            result["level"] = level_idx
            result["param_ranges"] = ranges
            configs.append(result)
            print(f"  [{domain_name}] L{level_idx}: obj={result['n_objects']}, steps={result['max_viable_steps']}")
        else:
            print(f"  [{domain_name}] L{level_idx}: FAILED")

    if not configs:
        return None
        
    return {domain_name: {"domain_score": domain_score, "configs": configs}}


def main():
    import yaml
    
    parser = argparse.ArgumentParser(description="Calibrate generator parameters")
    parser.add_argument("--config", default="data_gen/domains_config.yaml")
    parser.add_argument("--out", default="data_gen/calibration_registry.json")
    parser.add_argument("--domain", type=str, help="Calibrate single domain")
    parser.add_argument("--workers", type=int, default=4, help="Number of parallel workers")
    
    args = parser.parse_args()
    
    with open(args.config, "r") as f:
        config = yaml.safe_load(f)
    
    print("=" * 60)
    print(f"Generator Calibration | Workers: {args.workers}")
    print("=" * 60)
    
    tasks = []
    for domain_cfg in config["domains"]:
        d_name = domain_cfg["name"]
        
        if args.domain and d_name != args.domain:
            continue
        if d_name not in PARAM_RANGES:
            continue
        if generators.get_generator(d_name) is None:
            print(f"[skip] {d_name}: no generator")
            continue
            
        tasks.append((d_name, domain_cfg["path"], domain_cfg.get("norm_score", 5.0), PARAM_RANGES[d_name]))

    registry = {}
    
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(calibrate_domain_task, t): t[0] for t in tasks}
        total = len(tasks)
        done = 0
        for future in concurrent.futures.as_completed(futures):
            d_name = futures[future]
            done += 1
            try:
                res = future.result()
                if res:
                    registry.update(res)
                    print(f"✓ {d_name} done")
            except Exception as exc:
                print(f"✗ {d_name}: {exc}")
            print(f"✓ {d_name} done ({done}/{total})", flush=True)

    with open(args.out, "w") as f:
        json.dump(registry, f, indent=2)
    
    print(f"\nSaved: {args.out} ({len(registry)} domains)")


if __name__ == "__main__":
    main()
