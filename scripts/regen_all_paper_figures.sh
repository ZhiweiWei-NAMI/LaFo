#!/bin/bash
# Regenerate ALL paper figures from pre-computed evaluation results.
# No GPU required — all scripts read from cached JSON files.
#
# Paper figures generated:
#   pdf/figures/domain/difficulty_vs_loss_scale_base.pdf
#   pdf/figures/domain/loss_distribution_scale_base.pdf
#   pdf/figures/comparison/ablation_domain_grid.pdf
#   pdf/figures/pr_curve_base_vs_large.pdf
#   pdf/figures/poincare_disk_embeddings.pdf
#   pdf/figures/planning/avg_nodes_expanded_heatmap.pdf
#   pdf/figures/planning/avg_search_time_heatmap.pdf
#   pdf/figures/planning/success_rate_heatmap.pdf
#   pdf/figures/planning/avg_nodes_expanded_by_domain.pdf
#
# Usage:
#   bash scripts/regen_all_paper_figures.sh

set -e
cd "$(dirname "$0")/.."

PYTHON=${PYTHON:-python3}

echo "============================================"
echo "  Regenerating all paper figures"
echo "============================================"
echo ""

# 1. Domain analysis + Ablation domain grid
echo ">>> [1/4] Domain analysis + Ablation grid"
$PYTHON scripts/regen_figures.py
echo ""

# 2. PR curve scatter (all models)
echo ">>> [2/4] PR curve scatter"
$PYTHON scripts/plot_pr_scatter.py
echo ""

# 3. Poincaré disk embeddings
echo ">>> [3/4] Poincaré disk embeddings"
$PYTHON scripts/visualize_poincare_disk.py
echo ""

# 4. Planning heatmaps + efficiency curve
echo ">>> [4/4] Planning figures"
$PYTHON -c "
import sys, os
sys.path.insert(0, '.')
from plots.config import PlotConfig
from plots.planning_analysis import generate_all_planning_plots

config = PlotConfig()
config.figure_format = 'pdf'
config.figure_dpi = 300

generate_all_planning_plots(
    'results/planning/eval_results_canonical.json',
    config,
    'pdf/figures/planning',
)
"
echo ""

echo "============================================"
echo "  All paper figures regenerated."
echo "============================================"
