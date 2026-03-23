"""
Configuration module for the unified plotting system.

Provides centralized configuration for paths, styling, and plot parameters.
"""
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional
import yaml


@dataclass
class PlotConfig:
    """Configuration for the plotting system."""
    
    # Paths
    project_root: str = ""
    data_path: str = "data/trace_pretrain"
    domains_config: str = "data_gen/domains_config.yaml"
    eval_results_dir: str = "results"
    checkpoint_dir: str = "ckpts"
    output_dir: str = "plots/output"
    
    # Model checkpoints for comparison
    checkpoints: Dict[str, str] = field(default_factory=lambda: {
        'base': 'ckpts/pretrain_100k_base/final-step-0050000.pt',
        'lora': 'ckpts/pretrain_100k_lora/step-0005000.pt',
        'hyperbolic': 'ckpts/pretrain_100k_lora_disentangle/final-step-0050000.pt',
        'nocurr': 'ckpts/pretrain_100k_lora_nocurr/final-step-0050000.pt',
    })
    
    # Plot styling
    figure_dpi: int = 150
    figure_format: str = "png"
    font_size: int = 12
    title_size: int = 14
    colormap: str = "RdYlGn_r"
    
    # LaTeX table settings
    latex_format: bool = True
    table_float_precision: int = 4
    
    # Domain name mapping (for consistency)
    domain_name_map: Dict[str, str] = field(default_factory=lambda: {
        'visitall-opt11-strips': 'visitall',
        'logistics98': 'logistics',
    })

    # Model/method display names (for consistent legends and table labels)
    method_name_map: Dict[str, str] = field(default_factory=lambda: {
        'scale_tiny': 'LaFo-Tiny',
        'scale_little': 'LaFo-Little',
        'scale_small': 'LaFo-Small',
        'scale_base': 'LaFo-Base',
        'scale_large': 'LaFo-Large',
        'ablation_no_richtext': 'w/o Rich Text',
        'ablation_no_temporal': 'w/o Temporal',
        'ablation_base_bge': 'w/o LoRA (Base BGE)',
        'random': 'Random',
        'frequency': 'Frequency',
        'gnn_baseline': 'GNN',
        'strips_hgn': 'STRIPS-HGN',
        'gpt2_planner': 'GPT2',
        'unigraph_style_nsp': 'UniGraph-style',
        'model': 'LaFo',
    })

    # Planning heuristic display names
    heuristic_name_map: Dict[str, str] = field(default_factory=lambda: {
        'BFS (h=0)': 'Blind',
        'A* + Goal Count': 'GoalCount',
        'A* + Frequency NSP': 'Frequency',
        'A* + GNN NSP': 'GNN',
        'A* + GNN NSP (PlanGraph)': 'GNN',
        'A* + STRIPS-HGN NSP': 'STRIPS-HGN',
        'A* + STRIPS-HGN NSP (PlanGraph)': 'STRIPS-HGN',
        'A* + GPT2 NSP': 'GPT2',
        'A* + GPT2 NSP (PlanGraph)': 'GPT2',
        'A* + UniGraph-style NSP': 'UniGraph-style',
        'A* + UniGraph-style NSP (PlanGraph)': 'UniGraph-style',
        'A* + PlanGFM (base)': 'LaFo',
        'A* + PlanGFM (base_bge)': 'LaFo (Base BGE)',
    })

    # Planning domain display names
    planning_domain_name_map: Dict[str, str] = field(default_factory=lambda: {
        'uav_easy': 'UAV-Easy',
        'uav_medium': 'UAV-Medium',
        'uav_hard': 'UAV-Hard',
        'uav_extreme': 'UAV-Extreme',
    })
    
    def __post_init__(self):
        if not self.project_root:
            self.project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    
    def resolve_path(self, path: str) -> str:
        """Resolve a path relative to project root."""
        if os.path.isabs(path):
            return path
        return os.path.join(self.project_root, path)
    
    def get_checkpoint(self, name: str) -> Optional[str]:
        """Get checkpoint path by name, resolved to absolute path."""
        if name in self.checkpoints:
            return self.resolve_path(self.checkpoints[name])
        return None
    
    def get_output_subdir(self, subdir: str) -> str:
        """Get output subdirectory path, creating if needed."""
        path = os.path.join(self.resolve_path(self.output_dir), subdir)
        os.makedirs(path, exist_ok=True)
        return path


def load_config(config_path: Optional[str] = None) -> PlotConfig:
    """Load configuration from YAML file or use defaults."""
    if config_path and os.path.exists(config_path):
        with open(config_path) as f:
            data = yaml.safe_load(f)
        return PlotConfig(**data)
    return PlotConfig()


def load_domains_config(config: PlotConfig) -> Dict[str, Dict]:
    """Load domain configuration with difficulty scores."""
    path = config.resolve_path(config.domains_config)
    with open(path) as f:
        data = yaml.safe_load(f)
    
    domains = {}
    for d in data.get('domains', []):
        domains[d['name']] = {
            'difficulty': d.get('complexity', d.get('difficulty', 5.0)),
            'path': d.get('path', ''),
        }
    
    return domains


def normalize_domain_name(name: str, config: PlotConfig) -> str:
    """Normalize domain name using the config mapping."""
    return config.domain_name_map.get(name, name)


def normalize_method_name(name: str, config: PlotConfig) -> str:
    """Normalize method/model name using the config mapping."""
    return config.method_name_map.get(name, name)


def normalize_heuristic_name(name: str, config: PlotConfig) -> str:
    """Normalize planning heuristic name using the config mapping."""
    return config.heuristic_name_map.get(name, name)


def normalize_planning_domain_name(name: str, config: PlotConfig) -> str:
    """Normalize planning domain label using the config mapping."""
    return config.planning_domain_name_map.get(name, name)


# Matplotlib style settings
PLOT_STYLE = {
    'figure.figsize': (10, 6),
    'font.size': 14,
    'axes.titlesize': 16,
    'axes.labelsize': 14,
    'xtick.labelsize': 12,
    'ytick.labelsize': 12,
    'legend.fontsize': 11,
    'figure.dpi': 150,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'axes.grid': True,
    'grid.alpha': 0.3,
}


def apply_plot_style():
    """Apply consistent matplotlib style."""
    try:
        import matplotlib.pyplot as plt
        plt.rcParams.update(PLOT_STYLE)
    except ImportError:
        pass
