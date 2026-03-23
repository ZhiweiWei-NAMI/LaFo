#!/usr/bin/env python3
"""Step 3: Generate final domains_config.yaml from step2 results.

Reads step2_complexity_report.txt and generates the final YAML config
for the data generation pipeline.

Output: data_gen/domains_config.yaml
"""
import os
import re
import yaml
from typing import List, Dict, Any


def parse_step2_report(report_file: str) -> List[Dict[str, Any]]:
    """Parse step2 complexity report to extract domain configurations."""
    domains = []
    
    with open(report_file, "r", encoding="utf-8") as f:
        content = f.read()
    
    # Find DETAILED METRICS section
    if "DETAILED METRICS" not in content:
        print("Warning: DETAILED METRICS section not found")
        return []
    
    metrics_section = content.split("DETAILED METRICS")[1]
    
    # Split by double newline to get domain blocks
    blocks = metrics_section.split("\n\n")
    
    for block in blocks:
        lines = block.strip().split("\n")
        if not lines:
            continue
        
        # First line should be domain name ending with :
        first_line = lines[0].strip()
        if not first_line.endswith(":") or first_line.startswith("-"):
            continue
        
        name = first_line[:-1]
        # Skip non-domain entries
        if name in ["", "DETAILED METRICS"]:
            continue
        
        current_domain = {"name": name}
        
        for line in lines[1:]:
            line = line.strip()
            if not line:
                continue
            
            if line.startswith("Low-altitude mapping:"):
                current_domain["low_altitude_mapping"] = line.split(":", 1)[1].strip()
            elif line.startswith("N_actions="):
                # Parse: "N_actions=5, N_types=1, N_predicates=8, N_functions=0"
                for part in line.split(", "):
                    if "=" in part:
                        k, v = part.split("=")
                        try:
                            current_domain[k.strip()] = int(v)
                        except:
                            current_domain[k.strip()] = v
            elif line.startswith("Avg_"):
                for part in line.split(", "):
                    if "=" in part:
                        k, v = part.split("=")
                        try:
                            current_domain[k.strip()] = float(v)
                        except:
                            current_domain[k.strip()] = v
            elif line.startswith("Interdependency_Score="):
                for part in line.split(", "):
                    if "=" in part:
                        k, v = part.split("=")
                        try:
                            current_domain[k.strip()] = float(v)
                        except:
                            try:
                                current_domain[k.strip()] = int(v)
                            except:
                                current_domain[k.strip()] = v
            elif line.startswith("Numeric_Usage="):
                current_domain["Numeric_Usage"] = int(line.split("=")[1])
            elif line.startswith("Raw Score="):
                # Parse: "Raw Score=78.5, Normalized=11.18, Stage=3"
                for part in line.split(", "):
                    if "=" in part:
                        k, v = part.split("=")
                        k = k.strip()
                        v = v.strip()
                        if k == "Stage":
                            current_domain["stage"] = int(v)
                        elif k == "Raw Score":
                            current_domain["raw_score"] = float(v)
                        elif k == "Normalized":
                            current_domain["norm_score"] = float(v)
        
        if "stage" in current_domain:
            domains.append(current_domain)
    
    return domains


def get_domain_path(name: str) -> str:
    """Get domain.pddl path for a domain name."""
    return f"classical-domains/classical/{name}/domain.pddl"


def get_instances(stage: int) -> int:
    """Get instance count by stage."""
    if stage == 1:
        return 150
    elif stage == 2:
        return 120
    else:
        return 80


def generate_yaml_config(domains: List[Dict[str, Any]], output_file: str):
    """Generate final YAML configuration."""
    
    # Sort by stage, then by norm_score
    domains.sort(key=lambda d: (d.get("stage", 0), d.get("norm_score", 0)))
    
    config_domains = []
    for d in domains:
        stage = d.get("stage", 2)
        config_domain = {
            "name": d["name"],
            "path": get_domain_path(d["name"]),
            "stage": stage,
            "raw_score": round(d.get("raw_score", 0), 1),
            "norm_score": round(d.get("norm_score", 0), 2),
            "low_altitude_mapping": d.get("low_altitude_mapping", "Unknown"),
            "instances": get_instances(stage),
            "complexity_metrics": {
                "n_actions": d.get("N_actions", 0),
                "n_types": d.get("N_types", 0),
                "n_predicates": d.get("N_predicates", 0),
                "n_functions": d.get("N_functions", 0),
                "avg_preconditions": round(d.get("Avg_Preconditions", 0), 2),
                "avg_effects": round(d.get("Avg_Effects", 0), 2),
                "interdependency_score": round(d.get("Interdependency_Score", 0), 2),
                "action_coupling": d.get("Action_Coupling", 0),
                "numeric_usage": d.get("Numeric_Usage", 0),
            }
        }
        config_domains.append(config_domain)
    
    config = {
        "# Auto-generated from complexity analysis": None,
        "# See step1_domain_scan.txt and step2_complexity_report.txt for details": None,
        "domains": config_domains,
        "generation": {
            "steps_per_traj": 50,
            "traj_per_inst": 10,
            "goal_strategy": "uniform",
            "shard_rows": 100000,
            "base_seed": 42,
        },
        "stage_descriptions": {
            "stage_1": "Semantic Alignment (norm_score < 5.0): Basic PDDL syntax and atomic logic",
            "stage_2": "Constraint Reasoning (5.0 <= norm_score <= 10.0): Numeric constraints, resource management",
            "stage_3": "Deep Coupling (norm_score > 10.0): Multi-agent coordination, complex interactions",
        }
    }
    
    # Clean up None values (comments hack doesn't work in yaml dump)
    config = {k: v for k, v in config.items() if v is not None}
    
    with open(output_file, "w", encoding="utf-8") as f:
        f.write("# Auto-generated from complexity analysis\n")
        f.write("# See step1_domain_scan.txt and step2_complexity_report.txt for details\n")
        f.write("# Weights used: N_actions=1.0, N_types=0.5, N_predicates=0.5, N_functions=1.0,\n")
        f.write("#               Avg_Preconditions=1.2, Avg_Effects=1.2, Interdependency=2.0,\n")
        f.write("#               Action_Coupling=2.5, Numeric_Usage=3.0\n\n")
        yaml.dump(config, f, default_flow_style=False, allow_unicode=True, sort_keys=False)
    
    return config_domains


def main():
    step2_file = "data_gen/step2_complexity_report.txt"
    output_file = "data_gen/domains_config.yaml"
    
    print("Step 3: Generating final domains_config.yaml...")
    print()
    
    # Parse step2 report
    print(f"Reading {step2_file}...")
    domains = parse_step2_report(step2_file)
    print(f"Found {len(domains)} domains")
    
    # Generate YAML
    print(f"\nGenerating {output_file}...")
    config_domains = generate_yaml_config(domains, output_file)
    
    # Summary
    print("\n" + "="*70)
    print("FINAL CONFIGURATION SUMMARY")
    print("="*70)
    
    for stage in [1, 2, 3]:
        stage_domains = [d for d in config_domains if d["stage"] == stage]
        total_inst = sum(d["instances"] for d in stage_domains)
        names = ", ".join(d["name"] for d in stage_domains)
        print(f"\nStage {stage}: {len(stage_domains)} domains, {total_inst} instances")
        print(f"  Domains: {names}")
    
    total_domains = len(config_domains)
    total_inst = sum(d["instances"] for d in config_domains)
    total_trans = total_inst * 10 * 50
    
    print(f"\nTotal: {total_domains} domains, {total_inst} instances")
    print(f"Estimated transitions: {total_trans:,}")
    print(f"\nConfig saved to: {output_file}")


if __name__ == "__main__":
    main()
