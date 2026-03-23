#!/usr/bin/env python3
"""Trace-as-Goal Dataset Generation (Multi-threaded).

使用 HER-style 逆向生成法创建训练数据集。

设计理念：
- 直接控制 step 范围，保证所有 domain 都生成均匀的轨迹长度
- C_domain 和 step 是独立的复杂度维度
- Volume 只是事后计算的统计值

流程:
1. 先运行 calibrate_generators.py 生成 calibration_registry.json
2. 使用本脚本生成数据集

Usage:
    python -m data_gen.generate_trace_dataset --domain zenotravel --count 100 --out data/traces
    python -m data_gen.generate_trace_dataset --all --count 500 --out data/traces --workers 8
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time
import concurrent.futures
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple

import yaml

from data_gen.complexity_manager import ComplexityManager, GenerationBlueprint
from data_gen.problem_gen.trace_generator import TraceGenerator, TraceSample
from data_gen.problem_gen import generators
from data_gen.complexity import compute_search_volume


def load_config(config_path: str) -> Dict[str, Any]:
    """Load domains_config.yaml."""
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def generate_single_sample(
    domain_name: str,
    domain_path: str,
    domain_score: float,
    blueprint: GenerationBlueprint,
    seed: int,
    timeout: int = 120,  # 单个样本超时秒数
) -> Optional[TraceSample]:
    """生成单个样本（多进程安全）.
    
    Args:
        timeout: 单个样本生成的最大时间（秒），超时返回 None
    """
    import signal
    
    def timeout_handler(signum, frame):
        raise TimeoutError(f"Sample generation timeout after {timeout}s")
    
    # 设置超时（仅 Unix）
    old_handler = None
    try:
        old_handler = signal.signal(signal.SIGALRM, timeout_handler)
        signal.alarm(timeout)
    except (AttributeError, ValueError):
        pass  # Windows 不支持 SIGALRM
    
    try:
        generator_fn = generators.get_generator(domain_name)
        if generator_fn is None:
            return None
        
        gen = TraceGenerator(
            domain_path=domain_path,
            generator_fn=generator_fn,
            domain_score=domain_score,
        )
        
        # 步数允许小幅波动 (±2)
        min_steps = max(5, blueprint.steps - 2)
        max_steps = blueprint.steps + 2
        
        sample = gen.generate_trace(
            min_steps=min_steps,
            max_steps=max_steps,
            generator_params=blueprint.params,
            seed=seed,
        )
        
        return sample
    except TimeoutError:
        print(f"    [timeout] {domain_name} seed={seed} after {timeout}s")
        return None
    finally:
        # 取消超时
        try:
            signal.alarm(0)
            if old_handler is not None:
                signal.signal(signal.SIGALRM, old_handler)
        except (AttributeError, ValueError):
            pass


def generate_for_domain_parallel(
    domain_name: str,
    domain_path: str,
    domain_score: float,
    count: int,
    min_steps: int,
    max_steps: int,
    base_seed: int,
    calibration_path: str,
    workers: int,
) -> List[TraceSample]:
    """为单个 domain 并行生成指定数量的样本."""
    
    # 主进程创建 manager 用于采样 blueprint
    manager = ComplexityManager(calibration_path)
    
    if domain_name not in manager.registry:
        print(f"    [warn] {domain_name} not in calibration registry")
        return []
    
    # 预生成所有 blueprint（主进程）
    blueprints_and_seeds: List[Tuple[GenerationBlueprint, int]] = []
    seed = base_seed
    attempts = 0
    max_attempts = count * 30
    
    while len(blueprints_and_seeds) < count * 2 and attempts < max_attempts:
        attempts += 1
        seed += 1
        
        blueprint = manager.sample_and_generate_blueprint(
            domain_name=domain_name,
            min_steps=min_steps,
            max_steps=max_steps,
        )
        
        if blueprint is not None:
            blueprints_and_seeds.append((blueprint, seed))
    
    if not blueprints_and_seeds:
        print(f"    [warn] No valid blueprints for {domain_name}")
        return []
    
    # 并行生成样本
    samples: List[TraceSample] = []
    
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as executor:
        futures = []
        for blueprint, s in blueprints_and_seeds:
            future = executor.submit(
                generate_single_sample,
                domain_name,
                domain_path,
                domain_score,
                blueprint,
                s,
            )
            futures.append(future)
        
        # Global timeout with graceful handling - skip unfinished tasks instead of crashing
        try:
            for future in concurrent.futures.as_completed(futures, timeout=600):
                if len(samples) >= count:
                    # Cancel remaining tasks
                    for f in futures:
                        f.cancel()
                    break
                try:
                    sample = future.result(timeout=30)
                    if sample is not None:
                        samples.append(sample)
                        if len(samples) % 20 == 0:
                            print(f"    Progress: {len(samples)}/{count}")
                except concurrent.futures.TimeoutError:
                    pass  # Skip this task
                except Exception:
                    pass  # Skip failed tasks
        except concurrent.futures.TimeoutError:
            # Global timeout reached - collect what we have and continue
            finished = sum(1 for f in futures if f.done())
            print(f"    [timeout] {finished}/{len(futures)} tasks completed, continuing with partial results")
    
    return samples[:count]


def generate_for_domain_sequential(
    domain_name: str,
    domain_path: str,
    domain_score: float,
    count: int,
    min_steps: int,
    max_steps: int,
    base_seed: int,
    calibration_path: str,
) -> List[TraceSample]:
    """为单个 domain 顺序生成指定数量的样本."""
    manager = ComplexityManager(calibration_path)
    
    if domain_name not in manager.registry:
        print(f"    [warn] {domain_name} not in calibration registry")
        return []
    
    generator_fn = generators.get_generator(domain_name)
    if generator_fn is None:
        print(f"    [warn] No generator for {domain_name}")
        return []
    
    gen = TraceGenerator(
        domain_path=domain_path,
        generator_fn=generator_fn,
        domain_score=domain_score,
    )
    
    samples: List[TraceSample] = []
    seed = base_seed
    attempts = 0
    max_attempts = count * 30
    
    while len(samples) < count and attempts < max_attempts:
        attempts += 1
        seed += 1
        
        blueprint = manager.sample_and_generate_blueprint(
            domain_name=domain_name,
            min_steps=min_steps,
            max_steps=max_steps,
        )
        
        if blueprint is None:
            continue
        
        # 步数允许小幅波动 (±2)
        actual_min = max(5, blueprint.steps - 2)
        actual_max = blueprint.steps + 2
        
        sample = gen.generate_trace(
            min_steps=actual_min,
            max_steps=actual_max,
            generator_params=blueprint.params,
            seed=seed,
        )
        
        if sample is not None:
            samples.append(sample)
            manager.update_stats(domain_name, sample.trace_length)
            
            if len(samples) % 20 == 0:
                print(f"    Progress: {len(samples)}/{count}")
    
    return samples


def main():
    parser = argparse.ArgumentParser(
        description="Generate HER-style trace dataset (multi-threaded)"
    )
    parser.add_argument("--config", default="data_gen/domains_config.yaml")
    parser.add_argument("--calibration", default="data_gen/calibration_registry.json",
                        help="Path to calibration registry")
    parser.add_argument("--domain", type=str, help="Single domain to generate")
    parser.add_argument("--all", action="store_true", help="Generate for all calibrated domains")
    parser.add_argument("--exclude", type=str, nargs="+", default=[],
                        help="Domains to exclude (e.g., --exclude hanoi grid)")
    parser.add_argument("--out", type=str, required=True, help="Output directory")
    parser.add_argument("--count", type=int, default=100, help="Samples per domain")
    parser.add_argument("--min-steps", type=int, default=5, help="Min trace length")
    parser.add_argument("--max-steps", type=int, default=50, help="Max trace length")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=4, help="Number of parallel workers")
    
    args = parser.parse_args()
    
    # 检查 calibration 文件
    if not os.path.exists(args.calibration):
        print(f"Error: Calibration file not found: {args.calibration}")
        print("Please run: python -m data_gen.calibrate_generators first")
        return 1
    
    config = load_config(args.config)
    output_dir = Path(args.out)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 加载 ComplexityManager（用于获取 domain 信息）
    manager = ComplexityManager(args.calibration)
    
    # 确定要生成的 domains
    if args.all:
        domains_to_gen = list(manager.registry.keys())
    elif args.domain:
        domains_to_gen = [args.domain]
    else:
        parser.error("Must specify --domain or --all")
        return 1
    
    # 排除指定的 domains
    if args.exclude:
        excluded = set(args.exclude)
        domains_to_gen = [d for d in domains_to_gen if d not in excluded]
        print(f"Excluding domains: {args.exclude}")
    
    print("=" * 70)
    print("Trace-as-Goal Dataset Generation (Multi-threaded)")
    print("=" * 70)
    print(f"Step range: [{args.min_steps}, {args.max_steps}]")
    print(f"Workers: {args.workers}")
    print(f"Calibration: {args.calibration}")
    print(f"Output: {output_dir}")
    print(f"Samples per domain: {args.count}")
    print(f"Domains: {domains_to_gen}")
    print()
    
    all_samples: List[Dict[str, Any]] = []
    start_time = time.time()
    
    for i, domain_name in enumerate(domains_to_gen):
        # 查找 domain 配置
        domain_cfg = None
        for d in config.get("domains", []):
            if d["name"] == domain_name:
                domain_cfg = d
                break
        
        if domain_cfg is None:
            print(f"[skip] {domain_name}: not in domains_config.yaml")
            continue
        
        domain_score = manager.registry[domain_name]["domain_score"]
        step_range = manager.get_domain_step_range(domain_name)
        
        print(f"\n[{domain_name}]")
        print(f"  Domain path: {domain_cfg['path']}")
        print(f"  Domain score: {domain_score}")
        print(f"  Max viable steps: {step_range[1]}")
        
        # 选择并行或顺序生成
        if args.workers > 1:
            samples = generate_for_domain_parallel(
                domain_name=domain_name,
                domain_path=domain_cfg["path"],
                domain_score=domain_score,
                count=args.count,
                min_steps=args.min_steps,
                max_steps=args.max_steps,
                base_seed=args.seed + i * 10000,
                calibration_path=args.calibration,
                workers=args.workers,
            )
        else:
            samples = generate_for_domain_sequential(
                domain_name=domain_name,
                domain_path=domain_cfg["path"],
                domain_score=domain_score,
                count=args.count,
                min_steps=args.min_steps,
                max_steps=args.max_steps,
                base_seed=args.seed + i * 10000,
                calibration_path=args.calibration,
            )
        
        print(f"  Generated: {len(samples)} samples")
        
        if samples:
            # 统计
            volumes = [s.search_volume for s in samples]
            lengths = [s.trace_length for s in samples]
            print(f"  Avg trace_length: {sum(lengths)/len(lengths):.1f}")
            print(f"  Trace length range: [{min(lengths)}, {max(lengths)}]")
            
            # 保存
            domain_out = output_dir / domain_name
            domain_out.mkdir(exist_ok=True)
            with open(domain_out / "samples.jsonl", "w") as f:
                for s in samples:
                    f.write(json.dumps(s.to_dict()) + "\n")
            
            all_samples.extend([s.to_dict() for s in samples])
    
    elapsed = time.time() - start_time
    
    # 保存合并数据集
    print("\n" + "=" * 70)
    print(f"Total samples: {len(all_samples)}")
    print(f"Total time: {elapsed:.1f}s")
    print(f"Speed: {len(all_samples)/elapsed:.1f} samples/s")
    
    if all_samples:
        with open(output_dir / "all_samples.jsonl", "w") as f:
            for s in all_samples:
                f.write(json.dumps(s) + "\n")
        
        # 统计
        volumes = [s["search_volume"] for s in all_samples]
        lengths = [s["trace_length"] for s in all_samples]
        
        # Step 分布统计
        step_dist: Dict[str, int] = {}
        for s in all_samples:
            bucket = (s["trace_length"] // 5) * 5
            key = f"{bucket}-{bucket+4}"
            step_dist[key] = step_dist.get(key, 0) + 1
        
        meta = {
            "generated_at": datetime.now().isoformat(),
            "total_samples": len(all_samples),
            "domains": list(set(s["domain"] for s in all_samples)),
            "stats": {
                "avg_trace_length": sum(lengths) / len(lengths),
                "min_trace_length": min(lengths),
                "max_trace_length": max(lengths),
                "avg_search_volume": sum(volumes) / len(volumes),
            },
            "step_distribution": dict(sorted(step_dist.items())),
            "generation_config": {
                "calibration_file": str(args.calibration),
                "config_file": str(args.config),
                "min_steps": args.min_steps,
                "max_steps": args.max_steps,
                "count_per_domain": args.count,
                "seed": args.seed,
                "workers": args.workers,
            },
            "elapsed_seconds": elapsed,
        }
        
        with open(output_dir / "metadata.json", "w") as f:
            json.dump(meta, f, indent=2)
        
        print(f"\nStats:")
        print(f"  Avg trace length: {meta['stats']['avg_trace_length']:.1f}")
        print(f"  Trace length range: [{meta['stats']['min_trace_length']}, {meta['stats']['max_trace_length']}]")
        print(f"  Step distribution: {step_dist}")
    
    print(f"\nSaved to: {output_dir}")
    return 0


if __name__ == "__main__":
    exit(main())
