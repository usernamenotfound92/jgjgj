"""
PCB placement optimizer.

This script reads the Bookshelf-style datasets used by the assignment,
legalizes the placement with a 2-unit component spacing, improves HPWL by
deterministic local search, and writes optimized .pl files plus a CSV report.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import random
import shutil
import time
from dataclasses import dataclass
from typing import Dict, Iterable, List, Sequence, Tuple

from framework import Component, Net, Optimizer, PCBLayout, load_dataset


Position = Tuple[float, float]


@dataclass
class OptimizationStats:
    dataset: str
    components: int
    nets: int
    initial_hpwl: float
    legalized_hpwl: float
    final_hpwl: float
    improvement_pct: float
    valid: bool
    violations: int
    runtime_sec: float


class GreedyLocalSearchOptimizer(Optimizer):
    """
    Greedy legalization followed by simulated-annealing flavored local search.

    The legalizer places high-impact components first, trying positions near the
    original coordinate before falling back to a board-wide grid. The local
    search then repeatedly proposes translation and rotation moves and accepts
    improvements, with a small annealed chance to escape shallow local minima.
    """

    def __init__(
        self,
        max_iterations: int = 1000,
        seed: int = 7,
        grid_step: int = 2,
        verbose: bool = True,
    ):
        super().__init__(max_iterations=max_iterations, verbose=verbose)
        self.seed = seed
        self.grid_step = grid_step
        self.random = random.Random(seed)
        self.component_nets: Dict[str, List[Net]] = {}
        self.original_positions: Dict[str, Position] = {}
        self.legalized_hpwl: float = 0.0

    def optimize(self, layout: PCBLayout) -> PCBLayout:
        self.component_nets = self._build_component_nets(layout)
        self.original_positions = layout.get_component_positions()

        current = self._legalize(layout)
        self.legalized_hpwl = current.compute_total_hpwl()
        best = current.clone()
        best_hpwl = self.legalized_hpwl
        current_hpwl = best_hpwl
        self.on_iteration_end(0, current_hpwl)

        component_names = list(current.components.keys())
        component_names.sort(
            key=lambda name: self._component_priority(current.components[name]),
            reverse=True,
        )

        initial_temp = max(1.0, current_hpwl * 0.01)
        for iteration in range(1, self.max_iterations + 1):
            progress = iteration / max(1, self.max_iterations)
            step = self._step_size(current, progress)
            temp = initial_temp * (1.0 - progress) ** 2

            moved = False
            self.random.shuffle(component_names)
            for name in component_names:
                old_cost = self._local_hpwl(current, name)
                comp = current.components[name]
                old_x, old_y = comp.x, comp.y
                old_orientation = comp.orientation
                best_candidate: tuple[float, float, str] | None = None
                best_candidate_cost = old_cost

                for x, y, orientation in self._local_candidates(current, name, step):
                    if not self._can_place_state(current, name, x, y, orientation):
                        continue
                    self._set_state(current, name, x, y, orientation)
                    new_cost = self._local_hpwl(current, name)
                    self._set_state(current, name, old_x, old_y, old_orientation)
                    if new_cost < best_candidate_cost:
                        best_candidate_cost = new_cost
                        best_candidate = (x, y, orientation)

                if best_candidate is None:
                    continue

                delta = best_candidate_cost - old_cost
                accept = delta <= 0
                if not accept and temp > 0:
                    accept_prob = math.exp(-delta / temp)
                    accept = self.random.random() < accept_prob
                if accept:
                    self._set_state(current, name, *best_candidate)
                    current_hpwl += delta
                    moved = True

            if current_hpwl < best_hpwl and current.is_valid_placement():
                best = current.clone()
                best_hpwl = current_hpwl

            if iteration % max(1, self.max_iterations // 100) == 0:
                self.on_iteration_end(iteration, best_hpwl)

            if not moved and step <= self.grid_step:
                break

        refined = best.clone()
        swap_gain = self._swap_refinement(refined, component_names)
        if swap_gain > 0 and refined.is_valid_placement():
            refined_hpwl = refined.compute_total_hpwl()
            if refined_hpwl < best_hpwl:
                best = refined
                best_hpwl = refined_hpwl
                self.on_iteration_end(self.max_iterations, best_hpwl)

        return best

    def _legalize(self, layout: PCBLayout) -> PCBLayout:
        legalized = layout.clone()
        names = list(legalized.components.keys())
        names.sort(
            key=lambda name: self._component_priority(legalized.components[name]),
            reverse=True,
        )

        placed: List[str] = []
        for name in names:
            comp = legalized.components[name]
            original = self.original_positions[name]
            candidates = self._legalization_candidates(legalized, name, original)
            best_pos: Position | None = None
            best_score = float("inf")

            for x, y in candidates:
                if not self._inside_canvas(legalized, comp, x, y):
                    continue
                if not self._clear_against(legalized, name, x, y, placed):
                    continue
                self._set_position(legalized, name, x, y)
                score = self._local_hpwl(legalized, name)
                score += 0.03 * (abs(x - original[0]) + abs(y - original[1]))
                if score < best_score:
                    best_score = score
                    best_pos = (x, y)

            if best_pos is None:
                best_pos = self._first_free_grid_position(legalized, name, placed)
            self._set_position(legalized, name, *best_pos)
            placed.append(name)

        return legalized

    def _build_component_nets(self, layout: PCBLayout) -> Dict[str, List[Net]]:
        component_nets = {name: [] for name in layout.components}
        for net in layout.nets:
            for pin in net.pins:
                if pin.component_name in component_nets:
                    component_nets[pin.component_name].append(net)
        return component_nets

    def _component_priority(self, comp: Component) -> float:
        nets = self.component_nets.get(comp.name, [])
        degree_weight = sum(max(1, len(net.pins) - 1) for net in nets)
        area_weight = comp.physical_width * comp.physical_height
        return degree_weight * 1000.0 + area_weight

    def _local_hpwl(self, layout: PCBLayout, component_name: str) -> float:
        return sum(layout.compute_net_hpwl(net) for net in self.component_nets[component_name])

    def _affected_hpwl(self, layout: PCBLayout, component_names: Iterable[str]) -> float:
        nets = {
            id(net): net
            for name in component_names
            for net in self.component_nets.get(name, [])
        }
        return sum(layout.compute_net_hpwl(net) for net in nets.values())

    def _set_position(self, layout: PCBLayout, name: str, x: float, y: float) -> None:
        comp = layout.components[name]
        comp.x = round(x)
        comp.y = round(y)

    def _set_state(self, layout: PCBLayout, name: str, x: float, y: float, orientation: str) -> None:
        comp = layout.components[name]
        comp.orientation = orientation
        comp.x = round(x)
        comp.y = round(y)

    def _inside_canvas(self, layout: PCBLayout, comp: Component, x: float, y: float) -> bool:
        return (
            x >= layout.canvas_left
            and y >= layout.canvas_bottom
            and x + comp.physical_width <= layout.canvas_right
            and y + comp.physical_height <= layout.canvas_top
        )

    def _clear_against(
        self,
        layout: PCBLayout,
        name: str,
        x: float,
        y: float,
        other_names: Iterable[str],
    ) -> bool:
        comp = layout.components[name]
        old_x, old_y, old_orientation = comp.x, comp.y, comp.orientation
        self._set_position(layout, name, x, y)
        try:
            for other_name in other_names:
                if other_name == name:
                    continue
                if not layout.check_component_overlap(comp, layout.components[other_name]):
                    return False
            return True
        finally:
            self._set_state(layout, name, old_x, old_y, old_orientation)

    def _can_place(self, layout: PCBLayout, name: str, x: float, y: float) -> bool:
        comp = layout.components[name]
        if not self._inside_canvas(layout, comp, x, y):
            return False
        return self._clear_against(layout, name, x, y, layout.components.keys())

    def _can_place_state(
        self,
        layout: PCBLayout,
        name: str,
        x: float,
        y: float,
        orientation: str,
    ) -> bool:
        comp = layout.components[name]
        old_x, old_y, old_orientation = comp.x, comp.y, comp.orientation
        self._set_state(layout, name, x, y, orientation)
        try:
            if not self._inside_canvas(layout, comp, comp.x, comp.y):
                return False
            for other_name in layout.components.keys():
                if other_name == name:
                    continue
                if not layout.check_component_overlap(comp, layout.components[other_name]):
                    return False
            return True
        finally:
            self._set_state(layout, name, old_x, old_y, old_orientation)

    def _swap_refinement(self, layout: PCBLayout, component_names: Sequence[str]) -> float:
        total_gain = 0.0
        ordered_names = list(component_names)
        ordered_names.sort(
            key=lambda name: self._component_priority(layout.components[name]),
            reverse=True,
        )

        for _ in range(2):
            improved = False
            for i, name_a in enumerate(ordered_names):
                for name_b in ordered_names[i + 1:]:
                    gain = self._try_swap(layout, name_a, name_b)
                    if gain > 0:
                        total_gain += gain
                        improved = True
            if not improved:
                break
        return total_gain

    def _try_swap(self, layout: PCBLayout, name_a: str, name_b: str) -> float:
        comp_a = layout.components[name_a]
        comp_b = layout.components[name_b]
        old_a = (comp_a.x, comp_a.y, comp_a.orientation)
        old_b = (comp_b.x, comp_b.y, comp_b.orientation)
        old_hpwl = self._affected_hpwl(layout, (name_a, name_b))

        self._undo_swap(layout, name_a, name_b)
        legal = (
            self._state_is_clear(layout, name_a, exclude={name_b})
            and self._state_is_clear(layout, name_b, exclude={name_a})
            and layout.check_component_overlap(comp_a, comp_b)
        )
        new_hpwl = self._affected_hpwl(layout, (name_a, name_b)) if legal else float("inf")
        gain = old_hpwl - new_hpwl
        if legal and gain > 1e-9:
            return gain

        self._set_state(layout, name_a, *old_a)
        self._set_state(layout, name_b, *old_b)
        return 0.0

    def _undo_swap(self, layout: PCBLayout, name_a: str, name_b: str) -> None:
        comp_a = layout.components[name_a]
        comp_b = layout.components[name_b]
        state_a = (comp_a.x, comp_a.y, comp_a.orientation)
        state_b = (comp_b.x, comp_b.y, comp_b.orientation)
        self._set_state(layout, name_a, *state_b)
        self._set_state(layout, name_b, *state_a)

    def _state_is_clear(
        self,
        layout: PCBLayout,
        name: str,
        exclude: set[str] | None = None,
    ) -> bool:
        exclude = exclude or set()
        comp = layout.components[name]
        if not self._inside_canvas(layout, comp, comp.x, comp.y):
            return False
        for other_name, other in layout.components.items():
            if other_name == name or other_name in exclude:
                continue
            if not layout.check_component_overlap(comp, other):
                return False
        return True

    def _legalization_candidates(
        self,
        layout: PCBLayout,
        name: str,
        original: Position,
    ) -> Sequence[Position]:
        comp = layout.components[name]
        max_span = int(max(
            layout.canvas_right - layout.canvas_left,
            layout.canvas_top - layout.canvas_bottom,
        ))
        anchors = [original]
        anchors.append((
            layout.canvas_left + (layout.canvas_right - layout.canvas_left - comp.physical_width) / 2.0,
            layout.canvas_bottom + (layout.canvas_top - layout.canvas_bottom - comp.physical_height) / 2.0,
        ))

        candidates: List[Position] = []
        seen = set()
        radii = [0, 2, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, max_span]
        for ax, ay in anchors:
            for radius in radii:
                for dx in range(-radius, radius + 1, max(1, self.grid_step)):
                    for dy in (-radius, radius):
                        self._add_candidate(candidates, seen, ax + dx, ay + dy)
                for dy in range(-radius, radius + 1, max(1, self.grid_step)):
                    for dx in (-radius, radius):
                        self._add_candidate(candidates, seen, ax + dx, ay + dy)
        return candidates

    def _first_free_grid_position(
        self,
        layout: PCBLayout,
        name: str,
        placed: Sequence[str],
    ) -> Position:
        comp = layout.components[name]
        best_pos: Position | None = None
        best_score = float("inf")
        original = self.original_positions[name]
        x_max = int(layout.canvas_right - comp.physical_width)
        y_max = int(layout.canvas_top - comp.physical_height)
        for y in range(int(layout.canvas_bottom), y_max + 1, self.grid_step):
            for x in range(int(layout.canvas_left), x_max + 1, self.grid_step):
                if not self._clear_against(layout, name, x, y, placed):
                    continue
                score = abs(x - original[0]) + abs(y - original[1])
                if score < best_score:
                    best_score = score
                    best_pos = (x, y)
        if best_pos is None:
            raise RuntimeError(f"No legal position found for component {name}")
        return best_pos

    def _local_candidates(
        self,
        layout: PCBLayout,
        name: str,
        step: int,
    ) -> Sequence[tuple[float, float, str]]:
        comp = layout.components[name]
        candidates: List[Position] = []
        seen = set()
        directions = [
            (0, 0),
            (step, 0),
            (-step, 0),
            (0, step),
            (0, -step),
            (step, step),
            (step, -step),
            (-step, step),
            (-step, -step),
            (2 * step, 0),
            (-2 * step, 0),
            (0, 2 * step),
            (0, -2 * step),
        ]
        for dx, dy in directions:
            self._add_candidate(candidates, seen, comp.x + dx, comp.y + dy)

        for _ in range(4):
            dx = self.random.randint(-step, step)
            dy = self.random.randint(-step, step)
            self._add_candidate(candidates, seen, comp.x + dx, comp.y + dy)

        states = [(x, y, comp.orientation) for x, y in candidates]
        center_x = comp.x + comp.physical_width / 2.0
        center_y = comp.y + comp.physical_height / 2.0
        old_orientation = comp.orientation
        for orientation in ("N", "E", "S", "W"):
            if orientation == old_orientation:
                continue
            comp.orientation = orientation
            x = center_x - comp.physical_width / 2.0
            y = center_y - comp.physical_height / 2.0
            states.append((round(x), round(y), orientation))
        comp.orientation = old_orientation
        return states

    def _add_candidate(
        self,
        candidates: List[Position],
        seen: set[Tuple[int, int]],
        x: float,
        y: float,
    ) -> None:
        key = (round(x), round(y))
        if key not in seen:
            seen.add(key)
            candidates.append(key)

    def _step_size(self, layout: PCBLayout, progress: float) -> int:
        span = max(
            layout.canvas_right - layout.canvas_left,
            layout.canvas_top - layout.canvas_bottom,
        )
        step = int(max(self.grid_step, span * 0.18 * (1.0 - progress)))
        return max(self.grid_step, step)


def dataset_prefix(dataset_dir: str) -> str:
    nodes_files = [f for f in os.listdir(dataset_dir) if f.endswith(".nodes")]
    if not nodes_files:
        raise FileNotFoundError(f"No .nodes file found in {dataset_dir}")
    return os.path.join(dataset_dir, nodes_files[0][:-len(".nodes")])


def write_dataset_copy(source_dir: str, output_dir: str, output_name: str, layout: PCBLayout) -> None:
    os.makedirs(output_dir, exist_ok=True)
    source_prefix = dataset_prefix(source_dir)
    output_prefix = os.path.join(output_dir, output_name)

    for suffix in (".nodes", ".nets"):
        shutil.copyfile(source_prefix + suffix, output_prefix + suffix)
    layout.save_pl(output_prefix + ".pl")


def optimize_dataset(
    dataset_dir: str,
    output_root: str,
    iterations: int,
    seed: int,
    verbose: bool,
) -> Tuple[OptimizationStats, str, GreedyLocalSearchOptimizer]:
    start = time.perf_counter()
    layout = load_dataset(dataset_dir)
    initial_hpwl = layout.compute_total_hpwl()

    optimizer = GreedyLocalSearchOptimizer(
        max_iterations=iterations,
        seed=seed,
        grid_step=2,
        verbose=verbose,
    )
    result = optimizer.optimize(layout)
    final_hpwl = result.compute_total_hpwl()
    runtime = time.perf_counter() - start

    base = os.path.basename(dataset_dir.rstrip("/\\"))
    dataset_name = base.replace("_original_artifacts", "")
    output_name = f"{dataset_name}_optimized"
    output_dir = os.path.join(output_root, output_name)
    write_dataset_copy(dataset_dir, output_dir, output_name, result)

    stats = OptimizationStats(
        dataset=dataset_name,
        components=len(result.components),
        nets=len(result.nets),
        initial_hpwl=initial_hpwl,
        legalized_hpwl=optimizer.legalized_hpwl,
        final_hpwl=final_hpwl,
        improvement_pct=(initial_hpwl - final_hpwl) / initial_hpwl * 100.0,
        valid=result.is_valid_placement(),
        violations=len(result.get_violations()),
        runtime_sec=runtime,
    )
    return stats, output_dir, optimizer


def write_summary(stats: Sequence[OptimizationStats], output_root: str) -> str:
    os.makedirs(output_root, exist_ok=True)
    csv_path = os.path.join(output_root, "summary.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "dataset",
            "components",
            "nets",
            "initial_hpwl",
            "legalized_hpwl",
            "final_hpwl",
            "improvement_pct",
            "valid",
            "violations",
            "runtime_sec",
        ])
        for row in stats:
            writer.writerow([
                row.dataset,
                row.components,
                row.nets,
                f"{row.initial_hpwl:.2f}",
                f"{row.legalized_hpwl:.2f}",
                f"{row.final_hpwl:.2f}",
                f"{row.improvement_pct:.2f}",
                row.valid,
                row.violations,
                f"{row.runtime_sec:.2f}",
            ])
    return csv_path


def default_dataset_dirs() -> List[str]:
    return [
        os.path.join("data", f"small-{idx}_original_artifacts")
        for idx in range(1, 5)
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Optimize PCB placement datasets.")
    parser.add_argument(
        "datasets",
        nargs="*",
        default=default_dataset_dirs(),
        help="Dataset directories. Defaults to data/small-1..small-4_original_artifacts.",
    )
    parser.add_argument("--output-root", default="outputs", help="Directory for optimized datasets.")
    parser.add_argument("--iterations", type=int, default=1000, help="Local-search iterations.")
    parser.add_argument("--seed", type=int, default=7, help="Random seed.")
    parser.add_argument("--quiet", action="store_true", help="Reduce optimizer logging.")
    args = parser.parse_args()

    all_stats: List[OptimizationStats] = []
    for dataset_dir in args.datasets:
        print(f"\n=== {dataset_dir} ===")
        stats, output_dir, _ = optimize_dataset(
            dataset_dir=dataset_dir,
            output_root=args.output_root,
            iterations=args.iterations,
            seed=args.seed,
            verbose=not args.quiet,
        )
        all_stats.append(stats)
        print(
            f"{stats.dataset}: {stats.initial_hpwl:.2f} -> {stats.final_hpwl:.2f} "
            f"({stats.improvement_pct:.2f}%), valid={stats.valid}, "
            f"violations={stats.violations}, output={output_dir}"
        )

    csv_path = write_summary(all_stats, args.output_root)
    print(f"\nSummary written to {csv_path}")


if __name__ == "__main__":
    main()
