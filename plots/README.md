# PlanGFM Unified Plotting System

统一的绘图系统，通过单一入口文件自动生成论文所需的图表和LaTeX表格。

## 快速开始

```bash
# 生成所有输出
python -m plots.main --all --output plots/output/

# 查看可用任务
python -m plots.main --list-tasks
```

## 可用任务

| Task | 描述 |
|------|------|
| `domain` | Per-domain 评估分析图 (difficulty vs loss, distribution等) |
| `comparison` | 模型对比图 (ablation, baselines) |
| `latex` | LaTeX 表格生成 |
| `markdown` | Markdown 表格生成 |
| `training` | TensorBoard 训练曲线 |
| `all` | 生成所有输出 |

## 使用示例

```bash
# 生成特定模型的 per-domain 分析
python -m plots.main --task domain \
  --eval-results results/per_domain_eval.json \
  --output plots/output/

# 生成多模型对比
python -m plots.main --task comparison \
  --results-dir results/ \
  --output plots/output/

# 生成 LaTeX 表格
python -m plots.main --task latex \
  --eval-results results/per_domain_eval.json \
  --output plots/output/

# 指定输出格式和 DPI
python -m plots.main --all --format pdf --dpi 300
```

## 文件结构

```
plots/
├── __init__.py              # 包初始化
├── main.py                  # 单一入口 CLI
├── config.py                # 配置管理
├── domain_analysis.py       # Per-domain 分析图
├── baseline_comparison.py   # Baseline 对比图
├── latex_tables.py          # LaTeX 表格生成
└── output/                  # 自动生成输出目录
    ├── domain/              # Per-domain 分析图
    ├── comparison/          # 模型对比图
    ├── tables/              # LaTeX/Markdown 表格
    └── training/            # 训练曲线
```

## 生成的图表

### Domain Analysis
- `difficulty_vs_loss_*.png` - 难度 vs Loss 散点图 (带线性拟合)
- `loss_distribution_*.png` - 各 domain Loss 分布柱状图
- `stage_boxplot.png` - Easy/Medium/Hard 阶段 Box Plot

### Model Comparison
- `model_comparison.png` - 多模型 per-domain 对比
- `ablation_comparison.png` - 消融实验柱状图
- `training_curves.png` - 训练 loss 曲线

## 生成的表格

### LaTeX Tables
- `domain_results_*.tex` - 单模型 per-domain 结果表
- `model_comparison.tex` - 多模型对比表
- `ablation.tex` - 消融实验汇总表
- `difficulty.tex` - Domain 难度分数表

### Markdown Tables
- `results_*.md` - Per-domain 结果 (用于 README/文档)

## 配置

可通过 YAML 配置文件自定义：

```yaml
# config.yaml
output_dir: plots/output
figure_dpi: 150
figure_format: png
table_float_precision: 4
colormap: RdYlGn_r

checkpoints:
  base: ckpts/pretrain_100k_base/final-step-0050000.pt
  hyperbolic: ckpts/pretrain_100k_lora_disentangle/final-step-0050000.pt
```

使用：
```bash
python -m plots.main --all --config config.yaml
```

## 依赖

- matplotlib
- numpy
- pyyaml
- tensorboard (可选，用于训练曲线)

## 自动发现

系统会自动发现以下内容：
- `results/` 目录下的评估结果 JSON 文件
- `runs/` 目录下的 TensorBoard 日志
- `data_gen/domains_config.yaml` 中的 domain 难度配置
