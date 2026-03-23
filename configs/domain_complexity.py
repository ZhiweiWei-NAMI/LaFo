"""
Central module for domain complexity scores.

All scripts should import complexity data from here:
    from configs.domain_complexity import DOMAIN_COMPLEXITY, DIFFICULTY_STAGES, get_stage

Source: data_gen/domains_config.yaml
"""

import os
import yaml
from typing import Dict, Tuple

_CONFIG_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data_gen/domains_config.yaml"
)

def _load_complexity() -> Dict[str, float]:
    """Load complexity scores from domains_config.yaml."""
    with open(_CONFIG_PATH, 'r') as f:
        config = yaml.safe_load(f)
    
    scores = {}
    for domain in config.get('domains', []):
        name = domain['name'].lower()
        scores[name] = domain.get('complexity', 5.0)
        
        # Add common aliases
        if name == 'logistics':
            scores['logistics98'] = scores[name]
        if name == 'visitall':
            scores['visitall-opt11-strips'] = scores[name]
    
    return scores

# Global complexity scores (loaded once)
DOMAIN_COMPLEXITY: Dict[str, float] = _load_complexity()

# Difficulty stages based on complexity score
DIFFICULTY_STAGES: Dict[str, Tuple[float, float]] = {
    'Easy': (0, 3.0),
    'Medium': (3.0, 6.0),
    'Hard': (6.0, 11.0),
}

def get_stage(complexity: float) -> str:
    """Get difficulty stage for a complexity score."""
    for stage, (low, high) in DIFFICULTY_STAGES.items():
        if low <= complexity < high:
            return stage
    return 'Hard'

def normalize_domain_name(name: str) -> str:
    """Normalize domain name for lookup."""
    name = name.lower().replace('-', '').replace('_', '')
    if 'logistics' in name:
        return 'logistics'
    if 'visitall' in name:
        return 'visitall'
    return name

def get_complexity(domain: str) -> float:
    """Get complexity score for a domain (with normalization)."""
    norm = normalize_domain_name(domain)
    return DOMAIN_COMPLEXITY.get(norm, DOMAIN_COMPLEXITY.get(domain, 5.0))
