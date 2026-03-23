#!/usr/bin/env python3
"""Batch-build selected PDDL generators from the local pddl-generators repo.

This script does **not** implement any generator logic itself. It only
wraps the official build process described in pddl-generators/README:

    * Build all generators: ./build_all
    * Build single generator: cd <domain>; make

Domain list is read from intermediate step files (step1/step2/domains_config),
NOT hardcoded. The script dynamically matches classical domain names to
pddl-generators subdirectories.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import re
import yaml
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Set, Optional


# ---------------------------------------------------------------------------
# Load domain list from intermediate step files (NO HARDCODING)
# ---------------------------------------------------------------------------

def load_domains_from_step1(step1_file: Path) -> List[str]:
    """Read usable domain names from step1_domain_scan.txt."""
    domains = []
    in_usable_section = False
    
    with open(step1_file, "r", encoding="utf-8") as f:
        for line in f:
            if "USABLE DOMAINS" in line:
                in_usable_section = True
                continue
            if in_usable_section:
                if line.strip().startswith("-") or line.strip().startswith("="):
                    continue
                if line.startswith("  ") and line.strip():
                    parts = line.split()
                    if parts:
                        domains.append(parts[0])
    return domains


def load_domains_from_config(config_file: Path) -> List[str]:
    """Read domain names from domains_config.yaml."""
    with open(config_file, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    return [d["name"] for d in config.get("domains", [])]


def load_domains_from_step2(step2_file: Path) -> List[str]:
    """Read domain names from step2_complexity_report.txt."""
    domains = []
    with open(step2_file, "r", encoding="utf-8") as f:
        content = f.read()
    
    if "DETAILED METRICS" not in content:
        return []
    
    metrics_section = content.split("DETAILED METRICS")[1]
    for block in metrics_section.split("\n\n"):
        lines = block.strip().split("\n")
        if lines:
            first = lines[0].strip()
            if first.endswith(":") and not first.startswith("-"):
                name = first[:-1]
                if name:
                    domains.append(name)
    return domains


def auto_load_domains(data_gen_dir: Path) -> List[str]:
    """Auto-detect and load domains from available intermediate files."""
    # Priority: domains_config.yaml > step2 > step1
    config_file = data_gen_dir / "domains_config.yaml"
    step2_file = data_gen_dir / "step2_complexity_report.txt"
    step1_file = data_gen_dir / "step1_domain_scan.txt"
    
    if config_file.exists():
        print(f"[info] Loading domains from {config_file}")
        return load_domains_from_config(config_file)
    elif step2_file.exists():
        print(f"[info] Loading domains from {step2_file}")
        return load_domains_from_step2(step2_file)
    elif step1_file.exists():
        print(f"[info] Loading domains from {step1_file}")
        return load_domains_from_step1(step1_file)
    else:
        raise FileNotFoundError(
            "No intermediate step file found. Run step1/step2/step3 first."
        )


# ---------------------------------------------------------------------------
# Dynamic matching: classical domain name → pddl-generators subdir
# ---------------------------------------------------------------------------

def find_generator_subdir(domain_name: str, pddl_gen_root: Path) -> Optional[str]:
    """Find matching generator subdirectory for a classical domain name.
    
    Strategy:
    1. Exact match: domain_name == subdir name
    2. Base name match: strip -opt11-strips, -sat11-strips, -opt14-strips, etc.
    3. Common aliases: blocks->blocksworld, logistics98->logistics, etc.
    """
    available = [d.name for d in pddl_gen_root.iterdir() if d.is_dir() and not d.name.startswith('.')]
    
    # 1. Exact match
    if domain_name in available:
        return domain_name
    
    # 2. Strip IPC suffixes and try again
    base = re.sub(r'-(opt|sat)\d+-?(strips|adl)?$', '', domain_name)
    if base in available:
        return base
    
    # 3. Strip trailing numbers (logistics98 -> logistics)
    base_no_num = re.sub(r'\d+$', '', base)
    if base_no_num in available:
        return base_no_num
    
    # 4. Common aliases
    aliases = {
        "blocks": "blocksworld",
        "blocksworld": "blocksworld",
    }
    if domain_name in aliases and aliases[domain_name] in available:
        return aliases[domain_name]
    if base in aliases and aliases[base] in available:
        return aliases[base]
    
    return None


@dataclass
class BuildResult:
    generator_dir: str
    path: Path
    ok: bool
    returncode: int
    message: str


def find_pddl_generators_root(start: Path) -> Path:
    """Locate the local pddl-generators repo relative to project root."""
    cand = start / "pddl-generators"
    if cand.is_dir():
        return cand
    raise FileNotFoundError(f"pddl-generators directory not found under {start}")


def build_single(generator_root: Path, jobs: int, dry_run: bool = False) -> BuildResult:
    """Run `make` in a single generator directory."""
    makefile = generator_root / "Makefile"
    if not makefile.exists():
        return BuildResult(
            generator_dir=generator_root.name,
            path=generator_root,
            ok=False,
            returncode=1,
            message="Makefile not found",
        )

    cmd = ["make"]
    if jobs > 0:
        cmd.append(f"-j{jobs}")

    if dry_run:
        return BuildResult(
            generator_dir=generator_root.name,
            path=generator_root,
            ok=True,
            returncode=0,
            message=f"DRY-RUN: would run {' '.join(cmd)} in {generator_root}",
        )

    try:
        print(f"[build] {generator_root.name}: running {' '.join(cmd)}")
        proc = subprocess.run(
            cmd,
            cwd=str(generator_root),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        ok = proc.returncode == 0
        msg = "ok" if ok else proc.stdout[-400:]
        return BuildResult(
            generator_dir=generator_root.name,
            path=generator_root,
            ok=ok,
            returncode=proc.returncode,
            message=msg,
        )
    except FileNotFoundError:
        return BuildResult(
            generator_dir=generator_root.name,
            path=generator_root,
            ok=False,
            returncode=127,
            message="`make` not found. Please install build-essential / make.",
        )


def build_generators(
    project_root: Path,
    classical_domains: List[str],
    jobs: int = 4,
    dry_run: bool = False,
) -> tuple[List[BuildResult], Dict[str, str]]:
    """Build all generator dirs needed for the given classical domains.

    Returns:
        - List of BuildResult for logging/inspection
        - Dict mapping classical_domain -> generator_subdir (for successful matches)
    """
    pddl_root = find_pddl_generators_root(project_root)

    # Dynamically resolve classical domain names to generator subdirs
    domain_to_gen: Dict[str, str] = {}
    gens: Set[str] = set()
    
    for cd in classical_domains:
        gen_dir = find_generator_subdir(cd, pddl_root)
        if gen_dir is not None:
            domain_to_gen[cd] = gen_dir
            gens.add(gen_dir)
        else:
            print(f"[warn] No generator found for classical domain '{cd}'")

    results: List[BuildResult] = []
    for gen_name in sorted(gens):
        gpath = pddl_root / gen_name
        if not gpath.is_dir():
            results.append(
                BuildResult(
                    generator_dir=gen_name,
                    path=gpath,
                    ok=False,
                    returncode=1,
                    message="Generator directory not found",
                )
            )
            continue
        res = build_single(gpath, jobs=jobs, dry_run=dry_run)
        results.append(res)
    
    return results, domain_to_gen


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Batch-build selected PDDL generators from local pddl-generators repo. "
            "Reads domain list from intermediate step files (step1/step2/domains_config.yaml)."
        )
    )
    parser.add_argument(
        "--project-root",
        type=str,
        default=str(Path(__file__).resolve().parents[1]),
        help="Project root (default: parent of data_gen)",
    )
    parser.add_argument(
        "--domains",
        type=str,
        default="",
        help=(
            "Comma-separated classical domain names to consider; "
            "if empty, auto-load from intermediate step files."
        ),
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=4,
        help="Number of make jobs (-j). Use 0 or negative for no -j flag.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print commands without running make.",
    )
    parser.add_argument(
        "--log",
        type=str,
        default="data_gen/pddl_generators_build_log.txt",
        help="Path to build log file (relative to project root).",
    )

    args = parser.parse_args()

    project_root = Path(args.project_root).resolve()
    data_gen_dir = project_root / "data_gen"

    # Load domains: from args or from intermediate step files
    if args.domains.strip():
        classical = [d.strip() for d in args.domains.split(",") if d.strip()]
        print(f"[info] Using domains from command line: {len(classical)} domains")
    else:
        classical = auto_load_domains(data_gen_dir)
        print(f"[info] Auto-loaded {len(classical)} domains from intermediate files")

    print()
    print("Project root:", project_root)
    print("pddl-generators root:", find_pddl_generators_root(project_root))
    print("Classical domains:", len(classical))
    print("Jobs:", args.jobs, "(dry-run=" + str(args.dry_run) + ")")
    print()

    results, domain_to_gen = build_generators(
        project_root, classical, jobs=args.jobs, dry_run=args.dry_run
    )

    ok_count = sum(1 for r in results if r.ok)
    fail_count = sum(1 for r in results if not r.ok)

    print("\n" + "="*60)
    print("Build Summary")
    print("="*60)
    for r in results:
        status = "OK" if r.ok else "FAIL"
        print(f"  {r.generator_dir:<20} {status} (code={r.returncode})")
    print(f"\nTotal: {len(results)} generators, {ok_count} OK, {fail_count} FAIL")
    
    # Show domain -> generator mapping
    print("\n" + "="*60)
    print("Domain → Generator Mapping")
    print("="*60)
    for cd in sorted(classical):
        gen = domain_to_gen.get(cd, "NOT_FOUND")
        print(f"  {cd:<30} → {gen}")

    # Write log
    log_path = project_root / args.log
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as f:
        f.write("PDDL Generators Build Log\n")
        f.write("="*60 + "\n\n")
        f.write(f"Project root: {project_root}\n")
        f.write(f"pddl-generators root: {find_pddl_generators_root(project_root)}\n")
        f.write(f"Classical domains: {len(classical)}\n")
        f.write(f"Jobs: {args.jobs}\n")
        f.write(f"Dry-run: {args.dry_run}\n\n")
        
        f.write("Domain → Generator Mapping:\n")
        for cd in sorted(classical):
            gen = domain_to_gen.get(cd, "NOT_FOUND")
            f.write(f"  {cd} → {gen}\n")
        f.write("\n")
        
        f.write("Build Results:\n")
        for r in results:
            f.write(f"[{r.generator_dir}] ok={r.ok} code={r.returncode}\n")
            f.write(f"  path: {r.path}\n")
            f.write(f"  message: {r.message}\n\n")
    
    print(f"\nLog saved to: {log_path}")


if __name__ == "__main__":
    main()
