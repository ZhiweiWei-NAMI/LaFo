# Data Generation Pipeline

基于 PDDL 规划问题的 HER-style (Hindsight Experience Replay) 轨迹数据生成。

## 核心思想

**Trace-as-Goal 生成法**：先随机游走生成轨迹，再将终点设为目标。

- 不需要求解器，速度极快
- 100% 保证可解
- 内置去环检测，保证轨迹质量
- 精确复杂度控制，均匀分布

## 复杂度定义

**搜索体积复杂度 (Search Volume Complexity)**:

```
C_problem = C_domain × log(N_objects) × L_step
```

- `C_domain`: SPAR 静态 Domain 分数（规则密度）
- `N_objects`: 对象总数（空间广度）由 Generator 参数决定
- `L_step`: Trace Length（任务深度）由 HER 随机游走决定

**关键设计**：N_objects 和 L_step 解耦，通过逆向计算精确控制复杂度。

## Pipeline 流程

```
┌─────────────────────────────────────────────────────────────────┐
│  Step 1-3: Domain 扫描与配置生成                                  │
│  python -m data_gen.step1_scan_domains                          │
│  python -m data_gen.step2_complexity_analysis                   │
│  python -m data_gen.step3_generate_config                       │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│  编译外部 Generators                                             │
│  python -m data_gen.build_pddl_generators                       │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│  离线标定 (Calibration)                                          │
│  python -m data_gen.calibrate_generators                        │
│  输出: calibration_registry.json                                 │
│  作用: 建立 "参数 → N_objects → max_viable_steps" 映射            │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│  生成 Trace 数据集                                               │
│  python -m data_gen.generate_trace_dataset                      │
│    --domain ferry --count 100 --out data/traces                 │
│    --all --count 500 --out data/traces                          │
│  特性:                                                           │
│    - 逆向计算: 目标复杂度 → (params, steps)                       │
│    - 动态均衡: 自动填充稀疏复杂度区间                              │
│    - 区间采样: 参数在定义范围内随机化                              │
└─────────────────────────────────────────────────────────────────┘
```

## 目录结构

```
data_gen/
├── README.md                    # 本文档
├── domains_config.yaml          # Domain 配置
│
├── step1_scan_domains.py        # 扫描 domains
├── step2_complexity_analysis.py # 复杂度分析
├── step3_generate_config.py     # 生成配置
│
├── complexity.py                # 复杂度计算器
├── complexity_manager.py        # 复杂度控制器 (逆向计算 + 动态均衡)
├── calibrate_generators.py      # 离线标定脚本
├── calibration_registry.json    # 标定结果 (运行 calibrate 后生成)
│
├── build_pddl_generators.py     # 编译外部 generators
├── pddl_generators_reference.md # Generator 参数文档
│
├── generate_trace_dataset.py    # 数据生成主入口
├── problem_gen/
│   ├── generators.py            # 外部 generator Python 封装
│   └── trace_generator.py       # HER trace 生成核心
│
└── legacy/                      # 历史遗留代码 (不再维护)
```

## 使用示例

### 1. 标定 (首次运行)

```bash
python -m data_gen.calibrate_generators --out data_gen/calibration_registry.json
```

### 2. 生成数据集

```bash
# 单个 Domain
python -m data_gen.generate_trace_dataset \
  --domain zenotravel \      # 或 --all 生成所有 domain
  --count 100 \              # 每个 domain 的样本数
  --out data/traces \        # 输出目录
  --min-steps 5 \            # 最小步数（默认 5）
  --max-steps 50 \           # 最大步数（默认 50）
  --workers 4 \              # 并行进程数（默认 4）
  --seed 42


  python -m data_gen.generate_trace_dataset \
    --all --count 50 \
    --out data/trace_smoke \
    --min-steps 10 --max-steps 40 \
    --workers 4

# 所有 Domains
nohup python -m data_gen.generate_trace_dataset \
  --all \
  --count 5000 \
  --out data/trace_pretrain \
  --min-steps 5 \
  --max-steps 50 \
  --workers 8 \
  --seed 2024 \
  > logs/generate_all_domains.log 2>&1 &
```

## 输出数据格式

### samples.jsonl

每行一个样本：

```json
{
  "domain": "ferry",
  "sample_id": "00000043",
  "plan": ["(sail l4 l5)", "(sail l5 l6)", "(sail l6 l7)"],
  "initial_literals": ["at-ferry(l4)", "at(c2, l1)", ...],
  "goal_literals": ["at-ferry(l7)", ...],
  "domain_score": 4.65,
  "n_objects": 12,
  "trace_length": 3,
  "search_volume": 35.78,
  "generator_params": {"locations": 8, "cars": 4},
  "tier": "easy"
}
```

### metadata.json

```json
{
  "total_samples": 100,
  "domains": ["ferry"],
  "complexity_formula": "C_problem = C_domain × log(N_objects) × L_step",
  "stats": {
    "avg_search_volume": 48.1,
    "avg_trace_length": 4.0,
    "min_search_volume": 25.3,
    "max_search_volume": 89.2
  },
  "tiers": [
    {"name": "easy", "count": 30, "min": 3, "max": 10},
    {"name": "medium", "count": 40, "min": 10, "max": 30},
    {"name": "hard", "count": 30, "min": 30, "max": 80}
  ],
  "config": {
    "time_budget_per_domain": 60.0,
    "seed": 42,
    "workers": 1
  },
  "elapsed_seconds": 60.3
}
```

## 依赖

- `unified-planning`: PDDL 解析与仿真
- `pddl-generators`: 外部问题生成器 (需要编译)

```bash
# Clone pddl-generators
git clone https://github.com/AI-Planning/pddl-generators.git

# 编译
python -m data_gen.build_pddl_generators
```

## 复杂度控制机制

### 逆向计算

给定目标复杂度 `Target_V`，反推参数和步数：

```
Required_Steps = Target_V / (C_domain × log(N_objects))
```

### 动态均衡

使用分桶统计 + 反向加权采样，自动填充稀疏区间：

```python
# 桶中样本越少，采样权重越高
weight = 1.0 / sqrt(bucket_count)
```

### 参数区间采样

每个 level 定义参数范围，运行时随机采样：

```python
# calibrate_generators.py 中的配置
"ferry": [
    {"locations": (4, 6), "cars": (1, 3)},    # Level 0 (Easy)
    {"locations": (7, 12), "cars": (3, 6)},   # Level 1
    {"locations": (13, 20), "cars": (6, 10)}, # Level 2
    {"locations": (21, 40), "cars": (10, 20)}, # Level 3 (Hard)
]
```

## legacy/ 目录

包含历史遗留代码，不再维护。如需使用请自行验证。
