"""ComplexityManager: 复杂度控制器.

核心功能：
1. 直接采样 step 范围，保证所有 domain 都生成均匀的轨迹长度
2. 动态桶均衡：保证 step 分布均匀
3. 参数区间采样：根据目标 step 选择合适的 level

设计理念：
- C_domain 和 step 是独立的复杂度维度
- C_domain 反映每步的“信息密度”，step 反映“路径长度”
- 所有 domain 都应该生成均匀的 step 分布（如 5-50）
- Volume 只是事后计算的统计值
"""
from __future__ import annotations

import json
import math
import random
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, Any, List, Optional, Tuple


def sample_from_ranges(param_ranges: Dict[str, Any]) -> Dict[str, Any]:
    """从参数范围采样一组具体配置."""
    config = {}
    for key, value in param_ranges.items():
        if isinstance(value, (list, tuple)) and len(value) == 2 and isinstance(value[0], int):
            config[key] = random.randint(value[0], value[1])
        else:
            config[key] = value  # 固定值
    return config


@dataclass
class GenerationBlueprint:
    """生成蓝图：包含参数和步数."""
    domain: str
    params: Dict[str, Any]
    steps: int
    n_objects: int
    level: int = 0


class ComplexityManager:
    """复杂度管理器.
    
    功能：
    - 加载 calibration_registry.json
    - 直接采样 step 范围，选择合适的 level
    - 动态桶均衡采样
    """
    
    def __init__(self, registry_path: str, step_bucket_size: int = 5):
        """初始化.
        
        Args:
            registry_path: calibration_registry.json 路径
            step_bucket_size: step 分桶大小
        """
        with open(registry_path, "r") as f:
            self.registry: Dict[str, Any] = json.load(f)
        
        self.step_bucket_size = step_bucket_size
        self.step_counts: Dict[str, Dict[int, int]] = defaultdict(lambda: defaultdict(int))
        
        # 预计算每个 domain 的 step 范围
        self._compute_domain_step_ranges()
    
    def _compute_domain_step_ranges(self):
        """预计算每个 domain 的可达 step 范围."""
        self.domain_step_ranges: Dict[str, Tuple[int, int]] = {}
        
        for domain_name, info in self.registry.items():
            max_steps = 0
            for cfg in info["configs"]:
                viable = cfg.get("max_viable_steps", 0)
                max_steps = max(max_steps, viable)
            
            if max_steps > 0:
                self.domain_step_ranges[domain_name] = (1, max_steps)
    
    def get_domain_step_range(self, domain_name: str) -> Tuple[int, int]:
        """获取 domain 的可达 step 范围."""
        return self.domain_step_ranges.get(domain_name, (1, 50))
    
    def _get_step_bucket(self, steps: int) -> int:
        """获取 step 所属的桶."""
        return (steps // self.step_bucket_size) * self.step_bucket_size
    
    def propose_target_steps(
        self,
        domain_name: str,
        min_steps: int = 5,
        max_steps: int = 50,
    ) -> int:
        """动态均衡策略：优先提议样本少的 step 区间.
        
        使用反向加权采样，稀疏桶获得更高权重。
        """
        # 获取 domain 的可达范围
        dom_min, dom_max = self.get_domain_step_range(domain_name)
        actual_min = max(min_steps, dom_min)
        actual_max = min(max_steps, dom_max)
        
        if actual_min >= actual_max:
            return (actual_min + actual_max) // 2
        
        # 生成桶列表
        buckets = list(range(
            (actual_min // self.step_bucket_size) * self.step_bucket_size,
            actual_max + self.step_bucket_size,
            self.step_bucket_size
        ))
        
        if not buckets:
            return (actual_min + actual_max) // 2
        
        # 反向加权：桶中样本越少，权重越高
        weights = []
        domain_counts = self.step_counts[domain_name]
        for b in buckets:
            count = domain_counts.get(b, 0) + 1
            weights.append(1.0 / math.sqrt(count))
        
        total = sum(weights)
        probs = [w / total for w in weights]
        
        target_bucket = random.choices(buckets, weights=probs, k=1)[0]
        target = target_bucket + random.randint(0, self.step_bucket_size - 1)
        
        return max(actual_min, min(actual_max, target))
    
    def select_params_for_steps(
        self,
        domain_name: str,
        target_steps: int,
    ) -> Optional[GenerationBlueprint]:
        """根据目标 step 选择合适的参数配置.
        
        选择能支持 target_steps 的最小 level，保证质量。
        """
        if domain_name not in self.registry:
            return None
        
        domain_info = self.registry[domain_name]
        configs = domain_info["configs"]
        
        # 找出所有能支持 target_steps 的配置
        valid_candidates = []
        for cfg in configs:
            max_steps = cfg.get("max_viable_steps", 0)
            if max_steps >= target_steps:
                param_ranges = cfg.get("param_ranges", cfg.get("params", {}))
                actual_params = sample_from_ranges(param_ranges)
                valid_candidates.append(GenerationBlueprint(
                    domain=domain_name,
                    params=actual_params,
                    steps=target_steps,
                    n_objects=cfg["n_objects"],
                    level=cfg.get("level", 0),
                ))
        
        if not valid_candidates:
            return None
        
        # 优先选择较小的 level（避免过大的问题实例）
        valid_candidates.sort(key=lambda x: x.level)
        # 从前几个中随机选（避免总是选最小的）
        top_k = min(2, len(valid_candidates))
        return random.choice(valid_candidates[:top_k])
    
    def update_stats(self, domain_name: str, actual_steps: int):
        """生成完成后，更新统计信息."""
        key = self._get_step_bucket(actual_steps)
        self.step_counts[domain_name][key] += 1
    
    def get_stats_summary(self) -> Dict[str, Any]:
        """获取当前统计摘要."""
        summary = {}
        for domain_name, counts in self.step_counts.items():
            total = sum(counts.values())
            buckets = sorted(counts.items())
            summary[domain_name] = {
                "total": total,
                "step_buckets": {f"{k}-{k+self.step_bucket_size-1}": v for k, v in buckets},
            }
        return summary
    
    def sample_and_generate_blueprint(
        self,
        domain_name: str,
        min_steps: int = 5,
        max_steps: int = 50,
        max_attempts: int = 10,
    ) -> Optional[GenerationBlueprint]:
        """一步完成：采样目标 step + 获取蓝图.
        
        如果无法满足，会多次尝试不同的目标 step。
        """
        for _ in range(max_attempts):
            target = self.propose_target_steps(domain_name, min_steps, max_steps)
            blueprint = self.select_params_for_steps(domain_name, target)
            if blueprint is not None:
                return blueprint
        return None
