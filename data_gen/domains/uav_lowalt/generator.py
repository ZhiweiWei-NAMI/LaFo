#!/usr/bin/env python3
"""
UAV low-altitude problem generator.

Generates typed PDDL problem instances for the simplified UAV delivery
domain with weather constraints. Shared-resource variants reuse the same
sampling logic and emit a different domain name plus sector predicates.
"""

import os
import random
from collections import deque
from typing import Dict, List, Optional, Sequence, Tuple


class UAVProblemGenerator:
    """Generate simplified UAV delivery problems with weather."""

    WEATHER_TYPES = ["clear", "cloudy", "rainy", "stormy"]
    FLYABLE_WEATHER = {"clear", "cloudy"}
    _DIFFICULTY_SETTINGS = {
        "easy": {"grid_size": (3, 3), "bad_weather": 0.10, "n_uavs": 1, "n_packages": 1},
        "medium": {"grid_size": (4, 3), "bad_weather": 0.15, "n_uavs": 1, "n_packages": 2},
        "hard": {"grid_size": (4, 4), "bad_weather": 0.20, "n_uavs": 2, "n_packages": 2},
        "extreme": {"grid_size": (5, 4), "bad_weather": 0.25, "n_uavs": 3, "n_packages": 3},
        "large": {"grid_size": (5, 5), "bad_weather": 0.10, "n_uavs": 4, "n_packages": 4},
        "xlarge": {"grid_size": (6, 6), "bad_weather": 0.10, "n_uavs": 5, "n_packages": 5},
    }

    def __init__(self, seed: int = 42):
        self.rng = random.Random(seed)

    @classmethod
    def get_difficulty_settings(cls, difficulty: str) -> Dict[str, object]:
        if difficulty not in cls._DIFFICULTY_SETTINGS:
            supported = ", ".join(sorted(cls._DIFFICULTY_SETTINGS))
            raise ValueError(f"Unknown difficulty '{difficulty}'. Supported: {supported}")
        return dict(cls._DIFFICULTY_SETTINGS[difficulty])

    @staticmethod
    def build_adjacency(rows: int, cols: int) -> Tuple[List[str], List[Tuple[str, str]], Dict[str, List[str]]]:
        locations = [f"loc_{r}_{c}" for r in range(rows) for c in range(cols)]
        connections: List[Tuple[str, str]] = []
        adjacency: Dict[str, List[str]] = {loc: [] for loc in locations}

        for r in range(rows):
            for c in range(cols):
                curr = f"loc_{r}_{c}"
                if c + 1 < cols:
                    right = f"loc_{r}_{c+1}"
                    connections.append((curr, right))
                    connections.append((right, curr))
                    adjacency[curr].append(right)
                    adjacency[right].append(curr)
                if r + 1 < rows:
                    down = f"loc_{r+1}_{c}"
                    connections.append((curr, down))
                    connections.append((down, curr))
                    adjacency[curr].append(down)
                    adjacency[down].append(curr)

        return locations, connections, adjacency

    @staticmethod
    def build_sector_map(locations: Sequence[str]) -> Dict[str, str]:
        return {loc: f"sector_{loc}" for loc in locations}

    def _check_path_exists(
        self,
        start: str,
        end: str,
        flyable_locs: Sequence[str],
        adjacency: Dict[str, List[str]],
        blocked_locs: Optional[Sequence[str]] = None,
    ) -> bool:
        flyable = set(flyable_locs)
        blocked = set(blocked_locs or [])
        if start in blocked:
            blocked.remove(start)
        if end in blocked:
            blocked.remove(end)
        if start not in flyable or end not in flyable:
            return False

        visited = {start}
        queue: deque[str] = deque([start])
        while queue:
            curr = queue.popleft()
            if curr == end:
                return True
            for neighbor in adjacency.get(curr, []):
                if neighbor in flyable and neighbor not in blocked and neighbor not in visited:
                    visited.add(neighbor)
                    queue.append(neighbor)
        return False

    def _is_shared_start_assignment_valid(
        self,
        uav_starts: Sequence[str],
        sector_map: Optional[Dict[str, str]],
        shared_resources: bool,
    ) -> bool:
        if not shared_resources or not sector_map:
            return True
        sectors = [sector_map[loc] for loc in uav_starts]
        return len(sectors) == len(set(sectors))

    def validate_instance(
        self,
        uav_starts: Sequence[str],
        packages: Sequence[Tuple[str, str]],
        weather_map: Dict[str, str],
        adjacency: Dict[str, List[str]],
        sector_map: Optional[Dict[str, str]] = None,
        shared_resources: bool = False,
    ) -> bool:
        flyable = {loc for loc, weather in weather_map.items() if weather in self.FLYABLE_WEATHER}
        if not all(start in flyable for start in uav_starts):
            return False
        if not self._is_shared_start_assignment_valid(uav_starts, sector_map, shared_resources):
            return False

        for pkg_loc, dest_loc in packages:
            if pkg_loc not in flyable or dest_loc not in flyable:
                return False
            path_ok = False
            for uav_start in uav_starts:
                blocked_starts = []
                if shared_resources:
                    blocked_starts = [loc for loc in uav_starts if loc != uav_start]
                if self._check_path_exists(
                    uav_start,
                    pkg_loc,
                    flyable,
                    adjacency,
                    blocked_locs=blocked_starts,
                ) and self._check_path_exists(
                    pkg_loc,
                    dest_loc,
                    flyable,
                    adjacency,
                    blocked_locs=blocked_starts,
                ):
                    path_ok = True
                    break
            if not path_ok:
                return False
        return True

    def _sample_uav_starts(
        self,
        flyable_locs: Sequence[str],
        n_uavs: int,
        sector_map: Optional[Dict[str, str]],
        shared_resources: bool,
    ) -> Optional[List[str]]:
        if len(flyable_locs) < n_uavs:
            return None
        if not shared_resources or not sector_map:
            return self.rng.sample(list(flyable_locs), n_uavs)

        sector_to_locs: Dict[str, List[str]] = {}
        for loc in flyable_locs:
            sector_to_locs.setdefault(sector_map[loc], []).append(loc)
        if len(sector_to_locs) < n_uavs:
            return None

        chosen_starts = []
        for sector in self.rng.sample(sorted(sector_to_locs), n_uavs):
            chosen_starts.append(self.rng.choice(sector_to_locs[sector]))
        return chosen_starts

    def generate(
        self,
        problem_id: int,
        n_locations: int = 6,
        grid_size: Tuple[int, int] = (3, 2),
        bad_weather_ratio: float = 0.3,
        n_uavs: int = 1,
        n_packages: int = 1,
        domain_name: str = "uav-lowalt",
        shared_resources: bool = False,
    ) -> str:
        """Generate one PDDL problem instance."""
        rows, cols = grid_size
        n_locations = rows * cols
        locations, connections, adjacency = self.build_adjacency(rows, cols)
        sector_map = self.build_sector_map(locations) if shared_resources else None

        packages: List[Tuple[str, str]] = []
        weather_map: Dict[str, str] = {}
        uav_starts: List[str] = []

        for _ in range(20):
            n_bad = int(n_locations * bad_weather_ratio)
            max_bad = max(0, n_locations - max(2, n_uavs + n_packages * 2))
            n_bad = min(n_bad, max_bad)
            bad_locs = set(self.rng.sample(locations, n_bad)) if n_bad > 0 else set()

            weather_map = {}
            for loc in locations:
                if loc in bad_locs:
                    weather_map[loc] = self.rng.choice(["rainy", "stormy"])
                else:
                    weather_map[loc] = self.rng.choice(["clear", "cloudy"])

            flyable_locs = [loc for loc in locations if weather_map[loc] in self.FLYABLE_WEATHER]
            min_locs_needed = n_uavs + n_packages * 2
            if len(flyable_locs) < min_locs_needed:
                continue

            sampled_starts = self._sample_uav_starts(
                flyable_locs,
                n_uavs,
                sector_map=sector_map,
                shared_resources=shared_resources,
            )
            if sampled_starts is None:
                continue
            uav_starts = sampled_starts

            remaining = [loc for loc in flyable_locs if loc not in set(uav_starts)]
            packages = []
            valid = True
            for _pkg_idx in range(n_packages):
                if len(remaining) < 2:
                    valid = False
                    break
                pkg_loc = self.rng.choice(remaining)
                remaining.remove(pkg_loc)
                dest_loc = self.rng.choice(remaining)
                remaining.remove(dest_loc)
                packages.append((pkg_loc, dest_loc))

            if not valid:
                continue

            if self.validate_instance(
                uav_starts,
                packages,
                weather_map,
                adjacency,
                sector_map=sector_map,
                shared_resources=shared_resources,
            ):
                break
        else:
            weather_map = {loc: "clear" for loc in locations}
            sampled_starts = self._sample_uav_starts(
                locations,
                n_uavs,
                sector_map=sector_map,
                shared_resources=shared_resources,
            )
            uav_starts = sampled_starts or list(locations[:n_uavs])
            remaining = [loc for loc in locations if loc not in set(uav_starts)]
            packages = []
            while len(remaining) >= 2 and len(packages) < n_packages:
                pkg_loc = remaining.pop(0)
                dest_loc = remaining.pop(-1)
                packages.append((pkg_loc, dest_loc))
            if not packages and len(locations) >= 2:
                packages = [(locations[0], locations[-1])]

        return self._build_problem(
            problem_id=problem_id,
            locations=locations,
            connections=connections,
            weather_map=weather_map,
            uav_starts=uav_starts,
            packages=packages,
            domain_name=domain_name,
            sector_map=sector_map,
        )

    def _build_problem(
        self,
        problem_id: int,
        locations: List[str],
        connections: List[Tuple[str, str]],
        weather_map: Dict[str, str],
        uav_starts: List[str],
        packages: List[Tuple[str, str]],
        domain_name: str = "uav-lowalt",
        sector_map: Optional[Dict[str, str]] = None,
    ) -> str:
        n_uavs = len(uav_starts)
        n_pkgs = len(packages)
        uav_names = [f"uav{i+1}" for i in range(n_uavs)]
        pkg_names = [f"pkg{i+1}" for i in range(n_pkgs)]
        sectors = sorted(set(sector_map.values())) if sector_map else []
        occupied_sectors = {sector_map[start] for start in uav_starts} if sector_map else set()

        lines = [
            f"(define (problem uav-delivery-{problem_id})",
            f"  (:domain {domain_name})",
            "",
            "  (:objects",
            f"    {' '.join(uav_names)} - uav",
            f"    {' '.join(pkg_names)} - package",
            f"    {' '.join(locations)} - location",
        ]
        if sectors:
            lines.append(f"    {' '.join(sectors)} - sector")
        lines.extend([
            f"    {' '.join(self.WEATHER_TYPES)} - weather",
            "  )",
            "",
            "  (:init",
        ])

        for uav, start in zip(uav_names, uav_starts):
            lines.append(f"    (at {uav} {start})")
            lines.append(f"    (battery_ok {uav})")
            lines.append(f"    (empty_hands {uav})")

        for loc_a, loc_b in connections:
            lines.append(f"    (connected {loc_a} {loc_b})")

        for loc, weather in weather_map.items():
            lines.append(f"    (weather_at {loc} {weather})")

        for weather in sorted(self.FLYABLE_WEATHER):
            lines.append(f"    (flyable_weather {weather})")

        if sector_map:
            for loc in locations:
                lines.append(f"    (in_sector {loc} {sector_map[loc]})")
            for sector in sectors:
                if sector not in occupied_sectors:
                    lines.append(f"    (sector_available {sector})")

        for pkg, (pkg_loc, dest_loc) in zip(pkg_names, packages):
            lines.append(f"    (pkg_at {pkg} {pkg_loc})")
            lines.append(f"    (pkg_destination {pkg} {dest_loc})")

        lines.append("  )")
        lines.append("")
        lines.append("  (:goal (and")
        for pkg in pkg_names:
            lines.append(f"    (pkg_delivered {pkg})")
        lines.append("  ))")
        lines.append(")")
        return "\n".join(lines)

    def generate_batch(
        self,
        output_dir: str,
        n_problems: int = 20,
        difficulty: str = "medium",
        domain_name: Optional[str] = None,
        shared_resources: bool = False,
    ) -> List[str]:
        """Generate a batch of problems and save them to disk."""
        os.makedirs(output_dir, exist_ok=True)
        cfg = self.get_difficulty_settings(difficulty)
        domain_name = domain_name or ("uav-lowalt-shared" if shared_resources else "uav-lowalt")

        saved_paths = []
        for problem_id in range(n_problems):
            problem_str = self.generate(
                problem_id=problem_id,
                grid_size=cfg["grid_size"],
                bad_weather_ratio=cfg["bad_weather"],
                n_uavs=cfg["n_uavs"],
                n_packages=cfg["n_packages"],
                domain_name=domain_name,
                shared_resources=shared_resources,
            )
            path = os.path.join(output_dir, f"problem_{problem_id:03d}.pddl")
            with open(path, "w") as handle:
                handle.write(problem_str)
            saved_paths.append(path)

        print(f"Generated {n_problems} UAV problems in {output_dir}")
        return saved_paths


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Generate UAV problems")
    parser.add_argument(
        "--output",
        type=str,
        default="data/planning_tasks/uav_lowalt",
        help="Output directory",
    )
    parser.add_argument("--n-problems", type=int, default=20, help="Number of problems to generate")
    parser.add_argument(
        "--difficulty",
        type=str,
        default="medium",
        choices=sorted(UAVProblemGenerator._DIFFICULTY_SETTINGS.keys()),
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--domain-name",
        type=str,
        default=None,
        help="Domain name to write into the generated PDDL problem",
    )
    parser.add_argument(
        "--shared-resources",
        action="store_true",
        help="Generate problems for the shared-resource sector-capacity domain",
    )
    args = parser.parse_args()

    generator = UAVProblemGenerator(seed=args.seed)
    generator.generate_batch(
        output_dir=args.output,
        n_problems=args.n_problems,
        difficulty=args.difficulty,
        domain_name=args.domain_name,
        shared_resources=args.shared_resources,
    )


if __name__ == "__main__":
    main()
