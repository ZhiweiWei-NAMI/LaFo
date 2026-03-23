"""PDDL Problem Generator Wrappers.

封装 pddl-generators 仓库中各个 generator 的调用接口。
每个 generator 返回生成的 PDDL problem 字符串。

参数说明见: data_gen/pddl_generators_reference.md
"""
from __future__ import annotations

import os
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Dict, Any


def _get_generators_root() -> Path:
    """Get the pddl-generators root directory."""
    # Assume: project_root/pddl-generators/
    project_root = Path(__file__).resolve().parents[2]
    gen_root = project_root / "pddl-generators"
    if not gen_root.is_dir():
        raise FileNotFoundError(f"pddl-generators not found at {gen_root}")
    return gen_root


def _run_generator(cmd: list, cwd: Optional[Path] = None) -> str:
    """Run a generator command and return stdout."""
    try:
        result = subprocess.run(
            cmd,
            cwd=str(cwd) if cwd else None,
            capture_output=True,
            text=True,
            timeout=30,
        )
        if result.returncode != 0:
            raise RuntimeError(f"Generator failed: {result.stderr}")
        return result.stdout
    except subprocess.TimeoutExpired:
        raise RuntimeError("Generator timed out")


# =============================================================================
# Generator Functions
# =============================================================================

def generate_zenotravel(
    seed: int,
    cities: int,
    planes: int,
    people: int,
    distance: Optional[int] = None,
) -> str:
    """Generate ZenoTravel problem.
    
    Args:
        seed: Random seed
        cities: Number of cities
        planes: Number of planes
        people: Number of passengers
        distance: Distance parameter (optional)
    """
    gen_root = _get_generators_root()
    exe = gen_root / "zenotravel" / "ztravel"
    
    cmd = [str(exe), str(seed), str(cities), str(planes), str(people)]
    if distance is not None:
        cmd.append(str(distance))
    
    return _run_generator(cmd)


def generate_ferry(
    locations: int,
    cars: int,
    seed: Optional[int] = None,
) -> str:
    """Generate Ferry problem.
    
    Args:
        locations: Number of locations (min 1)
        cars: Number of cars
        seed: Random seed (optional)
    """
    gen_root = _get_generators_root()
    exe = gen_root / "ferry" / "ferry"
    
    cmd = [str(exe), "-l", str(locations), "-c", str(cars)]
    if seed is not None:
        cmd.extend(["-s", str(seed)])
    
    return _run_generator(cmd)


def generate_gripper(n_balls: int, seed: Optional[int] = None) -> str:
    """Generate Gripper problem.

    Args:
        n_balls: Number of balls (min 1)
        seed: Random seed (currently ignored; generator is deterministic)
    """
    gen_root = _get_generators_root()
    exe = gen_root / "gripper" / "gripper"

    cmd = [str(exe), "-n", str(n_balls)]
    return _run_generator(cmd)


def generate_logistics(
    airplanes: int,
    cities: int,
    city_size: int,
    packages: int,
    trucks: Optional[int] = None,
    seed: Optional[int] = None,
) -> str:
    """Generate Logistics problem.
    
    Args:
        airplanes: Number of airplanes
        cities: Number of cities (min 1)
        city_size: City size (min 1)
        packages: Number of packages (min 1)
        trucks: Number of trucks (optional, default = cities)
        seed: Random seed (optional)
    """
    gen_root = _get_generators_root()
    exe = gen_root / "logistics" / "logistics"
    
    cmd = [str(exe), "-a", str(airplanes), "-c", str(cities), 
           "-s", str(city_size), "-p", str(packages)]
    if trucks is not None:
        cmd.extend(["-t", str(trucks)])
    if seed is not None:
        cmd.extend(["-r", str(seed)])
    
    return _run_generator(cmd)


def generate_rovers(
    seed: int,
    rovers: int,
    waypoints: int,
    objectives: int,
    cameras: int,
    goals: int,
) -> str:
    """Generate Rovers problem.
    
    Args:
        seed: Random seed
        rovers: Number of rovers
        waypoints: Number of waypoints
        objectives: Number of objectives
        cameras: Number of cameras
        goals: Number of goals
    """
    gen_root = _get_generators_root()
    exe = gen_root / "rovers" / "rovgen"
    
    cmd = [str(exe), str(seed), str(rovers), str(waypoints), 
           str(objectives), str(cameras), str(goals)]
    return _run_generator(cmd)


def generate_satellite(
    seed: int,
    satellites: int,
    instruments: int,
    modes: int,
    targets: int,
    observations: int,
) -> str:
    """Generate Satellite problem.
    
    Args:
        seed: Random seed
        satellites: Number of satellites
        instruments: Max instruments per satellite
        modes: Number of modes
        targets: Number of targets
        observations: Number of observations
    """
    gen_root = _get_generators_root()
    exe = gen_root / "satellite" / "satgen"
    
    cmd = [str(exe), str(seed), str(satellites), str(instruments),
           str(modes), str(targets), str(observations)]
    return _run_generator(cmd)


def generate_blocksworld(
    ops: int,
    num_blocks: int,
    seed: int,
) -> str:
    """Generate Blocksworld problem.
    
    Args:
        ops: Operator type (3 or 4)
        num_blocks: Number of blocks (max 200)
        seed: Random seed
    """
    gen_root = _get_generators_root()
    exe = gen_root / "blocksworld" / "blocksworld"
    
    cmd = [str(exe), str(ops), str(num_blocks), str(seed)]
    return _run_generator(cmd, cwd=gen_root / "blocksworld")


def generate_hanoi(n_discs: int, seed: Optional[int] = None) -> str:
    """Generate Hanoi problem.
    
    Args:
        n_discs: Number of discs
        seed: Random seed (ignored; hanoi is deterministic)
    """
    gen_root = _get_generators_root()
    exe = gen_root / "hanoi" / "hanoi"
    
    cmd = [str(exe), "-n", str(n_discs)]
    return _run_generator(cmd)


def generate_visitall(
    size: int,
    ratio: int = 100,
    unavailable: int = 0,
    seed: Optional[int] = None,
) -> str:
    """Generate Visitall problem.
    
    Args:
        size: Grid size (square)
        ratio: Ratio of cells in goal state (default 100)
        unavailable: Number of unavailable locations
        seed: Random seed (optional)
    """
    gen_root = _get_generators_root()
    exe = gen_root / "visitall" / "grid"
    
    cmd = [str(exe), "-n", str(size), "-r", str(ratio), "-u", str(unavailable)]
    if seed is not None:
        cmd.extend(["-s", str(seed)])
    
    return _run_generator(cmd)


def generate_grid(
    x: int,
    y: int,
    types: int,
    keys: int,
    locks: int,
    prob: int = 100,
    seed: Optional[int] = None,
) -> str:
    """Generate Grid problem.
    
    Args:
        x: X dimension (min 1)
        y: Y dimension (min 1)
        types: Number of key+lock types (min 1)
        keys: Number of keys (decimal)
        locks: Number of locks (decimal)
        prob: Probability of key being in goal (default 100)
        seed: Random seed (optional)
    """
    gen_root = _get_generators_root()
    exe = gen_root / "grid" / "grid"
    
    cmd = [str(exe), "-x", str(x), "-y", str(y), "-t", str(types),
           "-k", str(keys), "-l", str(locks), "-p", str(prob)]
    if seed is not None:
        cmd.extend(["-s", str(seed)])
    
    return _run_generator(cmd)


def generate_mprime(
    locations: int,
    max_fuel: int,
    max_space: int,
    vehicles: int,
    cargos: int,
    seed: Optional[int] = None,
) -> str:
    """Generate Mprime problem.
    
    Args:
        locations: Number of locations (min 2)
        max_fuel: Max fuel amount (min 1)
        max_space: Max space amount (min 1)
        vehicles: Number of vehicles (min 1)
        cargos: Number of cargos (min 1)
        seed: Random seed (optional)
    """
    gen_root = _get_generators_root()
    exe = gen_root / "mprime" / "mprime"
    
    cmd = [str(exe), "-l", str(locations), "-f", str(max_fuel),
           "-s", str(max_space), "-v", str(vehicles), "-c", str(cargos)]
    if seed is not None:
        cmd.extend(["-r", str(seed)])
    
    return _run_generator(cmd)


def generate_tpp(
    products: int = 2,
    markets: int = 4,
    trucks: int = 2,
    depots: int = 2,
    max_level: int = 10,
    seed: Optional[int] = None,
) -> str:
    """Generate TPP problem.
    
    Args:
        products: Number of products (default 2)
        markets: Number of markets (default 4)
        trucks: Number of trucks (default 2)
        depots: Number of depots (default 2)
        max_level: Maximum goods level (default 10)
        seed: Random seed (optional)
    """
    gen_root = _get_generators_root()
    exe = gen_root / "tpp" / "tpp"
    
    # TPP requires output file, use temp file
    with tempfile.NamedTemporaryFile(mode='w', suffix='.pddl', delete=False) as f:
        tmp_path = f.name
    
    try:
        cmd = [str(exe), "-p", str(products), "-m", str(markets),
               "-t", str(trucks), "-d", str(depots), "-l", str(max_level)]
        if seed is not None:
            cmd.extend(["-s", str(seed)])
        cmd.append(tmp_path)
        
        subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        
        with open(tmp_path, 'r') as f:
            return f.read()
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)


def generate_transport(
    nodes: int,
    size_sqrt: int,
    degree: int,
    min_distance: int,
    trucks: int,
    packages: int,
    seed: int,
    variant: str = "city",
) -> str:
    """Generate Transport problem.
    
    Args:
        nodes: Number of nodes
        size_sqrt: Size parameter (sqrt)
        degree: Node degree
        min_distance: Minimum distance
        trucks: Number of trucks
        packages: Number of packages
        seed: Random seed
        variant: "city", "two-cities", or "three-cities"
    """
    gen_root = _get_generators_root()
    
    if variant == "city":
        script = gen_root / "transport" / "city-generator.py"
    elif variant == "two-cities":
        script = gen_root / "transport" / "two-cities-generator.py"
    elif variant == "three-cities":
        script = gen_root / "transport" / "three-cities-generator.py"
    else:
        raise ValueError(f"Unknown transport variant: {variant}")
    
    cmd = ["python", str(script), str(nodes), str(size_sqrt), str(degree),
           str(min_distance), str(trucks), str(packages), str(seed)]
    return _run_generator(cmd)


def generate_elevators(
    areas: int,
    area_size: int,
    passengers: int,
    fast_elevators: int,
    slow_elevators: int,
    seed: Optional[int] = None,
) -> str:
    """Generate Elevators problem.
    
    Args:
        areas: Number of areas
        area_size: Floors per area
        passengers: Number of passengers
        fast_elevators: Number of fast elevators
        slow_elevators: Number of slow elevators
        seed: Random seed (optional)
    """
    gen_root = _get_generators_root()
    script = gen_root / "elevators" / "generate.py"
    
    cmd = ["python", str(script), str(areas), str(area_size), str(passengers),
           str(fast_elevators), str(slow_elevators)]
    if seed is not None:
        cmd.extend(["--seed", str(seed)])
    
    return _run_generator(cmd)


def generate_driverlog(
    seed: int,
    junctions: int,
    drivers: int,
    packages: int,
    trucks: int,
    distance: Optional[int] = None,
) -> str:
    """Generate Driverlog problem.
    
    Args:
        seed: Random seed
        junctions: Number of road junctions
        drivers: Number of drivers
        packages: Number of packages
        trucks: Number of trucks
        distance: Distance bound (optional, enables random distances)
    """
    gen_root = _get_generators_root()
    exe = gen_root / "driverlog" / "dlgen"
    
    cmd = [str(exe), str(seed), str(junctions), str(drivers), 
           str(packages), str(trucks)]
    if distance is not None:
        cmd.append(str(distance))
    
    return _run_generator(cmd)


# =============================================================================
# Registry: domain name -> generator function
# =============================================================================

GENERATOR_REGISTRY: Dict[str, callable] = {
    "zenotravel": generate_zenotravel,
    "ferry": generate_ferry,
    "gripper": generate_gripper,
    "logistics": generate_logistics,
    "logistics98": generate_logistics,  # alias
    "rovers": generate_rovers,
    "satellite": generate_satellite,
    "blocksworld": generate_blocksworld,
    "blocks": generate_blocksworld,  # alias
    "hanoi": generate_hanoi,
    "visitall": generate_visitall,
    "visitall-opt11-strips": generate_visitall,
    "visitall-sat11-strips": generate_visitall,
    "grid": generate_grid,
    "mprime": generate_mprime,
    "tpp": generate_tpp,
    "transport": generate_transport,
    "transport-opt11-strips": generate_transport,
    "transport-sat11-strips": generate_transport,
    "elevators": generate_elevators,
    "elevators-opt11-strips": generate_elevators,
    "elevators-sat11-strips": generate_elevators,
    "driverlog": generate_driverlog,
}


def get_generator(domain_name: str) -> Optional[callable]:
    """Get generator function for a domain name."""
    return GENERATOR_REGISTRY.get(domain_name)


def list_available_generators() -> list:
    """List all available generator domain names."""
    return sorted(set(GENERATOR_REGISTRY.keys()))
