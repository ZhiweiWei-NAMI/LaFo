"""
PlanGFM Unified Plotting System.

Provides automated generation of publication-ready figures and LaTeX tables
for the PlanGFM paper through a single entry point.

Usage:
    python -m plots.main --all --output plots/output/
    python -m plots.main --task complexity --output plots/output/
"""

from .config import PlotConfig, load_config
from .main import run_all_plots

__all__ = ['PlotConfig', 'load_config', 'run_all_plots']
