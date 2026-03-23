#!/usr/bin/env python3
"""Step 1: Scan candidate domains and check UP parse status.

Output: data_gen/step1_domain_scan.txt
"""
import os
import sys
from pathlib import Path
from typing import List, Tuple, Optional
import tempfile

# 你给的低空相关候选领域列表
CANDIDATE_DOMAINS = [
    "zenotravel",
    "rovers",
    "logistics00",
    "logistics98",
    "transport-opt11-strips",
    "transport-sat11-strips",
    "driverlog",
    "depot",
    "elevators-opt11-strips",
    "elevators-sat11-strips",
    "tpp",
    "visitall-opt11-strips",
    "visitall-sat11-strips",
    "mprime",
    "satellite",
    "parking-opt11-strips",
    "parking-sat11-strips",
    "floortile-opt11-strips",
    "floortile-sat11-strips",
    "storage",
    "ferry",
    "gripper",
    "blocks",
    "grid",
    "hanoi",
]

# 低空场景映射
LOW_ALTITUDE_MAPPING = {
    "zenotravel": "UAV hub-to-hub transport with fuel management",
    "rovers": "Inspection missions with sensor operations",
    "logistics00": "Multi-tier delivery network (feeder-last mile)",
    "logistics98": "Multi-tier delivery network (feeder-last mile)",
    "transport-opt11-strips": "Capacity-limited logistics UAVs",
    "transport-sat11-strips": "Capacity-limited logistics UAVs",
    "driverlog": "Operator-UAV binding and control station link",
    "depot": "Vertiport cargo sorting and loading",
    "elevators-opt11-strips": "Layered airspace altitude transitions",
    "elevators-sat11-strips": "Layered airspace altitude transitions",
    "tpp": "Emergency resource collection missions",
    "visitall-opt11-strips": "Agricultural coverage / survey missions",
    "visitall-sat11-strips": "Agricultural coverage / survey missions",
    "mprime": "Extreme range planning with tight resources",
    "satellite": "Observation window scheduling",
    "parking-opt11-strips": "Dense vertiport parking slot scheduling",
    "parking-sat11-strips": "Dense vertiport parking slot scheduling",
    "floortile-opt11-strips": "Multi-UAV formation operations",
    "floortile-sat11-strips": "Multi-UAV formation operations",
    "storage": "Landing pad storage area management",
    "ferry": "Simple point-to-point UAV transport",
    "gripper": "Cargo pickup/release operations",
    "blocks": "Sequential task planning basics",
    "grid": "Grid-based navigation",
    "hanoi": "Sequential constraint reasoning",
}


def find_domain_path(domain_name: str, classical_dir: str) -> Optional[str]:
    """Find domain.pddl path for a given domain name."""
    domain_dir = Path(classical_dir) / domain_name
    domain_file = domain_dir / "domain.pddl"
    if domain_file.exists():
        return str(domain_file)
    return None


def check_up_parse(domain_path: str) -> Tuple[bool, str]:
    """Try to parse domain with unified-planning."""
    try:
        from unified_planning.io import PDDLReader
        
        # Create minimal problem for parsing
        problem_pddl = """(define (problem minimal)
  (:domain dummy)
  (:objects )
  (:init )
  (:goal (and ))
)"""
        with tempfile.NamedTemporaryFile("w", suffix=".pddl", delete=False) as tf:
            tf.write(problem_pddl)
            tf.flush()
            tmp_path = tf.name
        
        try:
            reader = PDDLReader()
            problem = reader.parse_problem(domain_path, tmp_path)
            return True, "OK"
        finally:
            os.unlink(tmp_path)
    except Exception as e:
        return False, str(e)[:60]


def main():
    classical_dir = "classical-domains/classical"
    output_file = "data_gen/step1_domain_scan.txt"
    
    results = []
    
    print("Step 1: Scanning candidate domains...")
    print()
    
    for domain_name in CANDIDATE_DOMAINS:
        path = find_domain_path(domain_name, classical_dir)
        if path is None:
            results.append({
                "name": domain_name,
                "path": "NOT_FOUND",
                "parse_ok": False,
                "parse_msg": "Domain directory not found",
                "mapping": LOW_ALTITUDE_MAPPING.get(domain_name, "Unknown"),
            })
        else:
            parse_ok, parse_msg = check_up_parse(path)
            results.append({
                "name": domain_name,
                "path": path,
                "parse_ok": parse_ok,
                "parse_msg": parse_msg,
                "mapping": LOW_ALTITUDE_MAPPING.get(domain_name, "Unknown"),
            })
    
    # Output to file
    with open(output_file, "w", encoding="utf-8") as f:
        f.write("=" * 100 + "\n")
        f.write("STEP 1: CANDIDATE DOMAIN SCAN RESULTS\n")
        f.write("=" * 100 + "\n\n")
        
        f.write(f"{'Domain':<30} {'Path Exists':<12} {'UP Parse':<10} {'Low-Altitude Mapping'}\n")
        f.write("-" * 100 + "\n")
        
        ok_count = 0
        fail_count = 0
        
        for r in results:
            path_exists = "YES" if r["path"] != "NOT_FOUND" else "NO"
            parse_status = "OK" if r["parse_ok"] else "FAIL"
            
            if r["parse_ok"]:
                ok_count += 1
            else:
                fail_count += 1
            
            f.write(f"{r['name']:<30} {path_exists:<12} {parse_status:<10} {r['mapping']}\n")
        
        f.write("-" * 100 + "\n")
        f.write(f"\nSummary: {ok_count} OK, {fail_count} FAILED\n")
        f.write("\nFailed domains detail:\n")
        for r in results:
            if not r["parse_ok"]:
                f.write(f"  - {r['name']}: {r['parse_msg']}\n")
        
        f.write("\n" + "=" * 100 + "\n")
        f.write("USABLE DOMAINS (parse_ok=True):\n")
        f.write("-" * 100 + "\n")
        usable = [r for r in results if r["parse_ok"]]
        for r in usable:
            f.write(f"  {r['name']:<30} {r['path']}\n")
    
    # Also print to console
    with open(output_file, "r") as f:
        print(f.read())
    
    print(f"\nResults saved to: {output_file}")
    
    return [r for r in results if r["parse_ok"]]


if __name__ == "__main__":
    main()
