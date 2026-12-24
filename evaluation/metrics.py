"""Metrics computed AFTER a run from the simulator's record (ground truth).

The simulator records raw facts during the run (moves, turns, visits, thinking
time). This module turns them into the numbers reported in the experiments,
so every algorithm is evaluated by the same code.

Units:
    path length          cells (one cell = one robot diameter)
    turn angle           degrees
    completion time      seconds   (from MotionModel)
    energy               energy units (from MotionModel; relative, not joules)
    computation times    seconds of CPU wall-clock time spent by the algorithm
"""

import statistics
from collections import deque
from dataclasses import dataclass


@dataclass
class MotionModel:
    """Simple robot model that converts path length and turning into time and energy.

    The default values are ASSUMED placeholders for a small indoor robot
    (about 35 cm wide); they are not taken from a real robot. Because the
    same model is used for every algorithm, comparisons between algorithms
    stay fair even if the absolute values are not realistic. Report the
    values used together with the results.
    """
    cell_size_m: float = 0.35      # one grid cell = robot diameter, in metres
    speed_mps: float = 0.3         # driving speed v, metres per second
    turn_speed_dps: float = 90.0   # turning speed omega, degrees per second (turn in place)
    energy_per_m: float = 1.0      # energy units per metre driven (a)
    energy_per_deg: float = 0.01   # energy units per degree turned (b)


DEFAULT_MOTION_MODEL = MotionModel()


def reachable_free_cells(workspace, start):
    """Free cells reachable from start with N/S/E/W steps (what BM can cover)."""
    start = tuple(start)
    seen = {start}
    queue = deque([start])
    while queue:
        x, y = queue.popleft()
        for n in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
            if n not in seen and workspace.is_free(n):
                seen.add(n)
                queue.append(n)
    return seen


def coverage_rate(workspace, simulator):
    """Visited reachable free cells / all reachable free cells (0..1)."""
    reachable = reachable_free_cells(workspace, simulator.start)
    return len(simulator.visited & reachable) / len(reachable)


def coverage_curve(workspace, simulator):
    """Coverage over time: [(path length so far, coverage 0..1), ...], one point per move.

    The first point is the start (length 0, only the start cell covered).
    Flat parts of the curve are moves that cover nothing new (e.g. BA*'s
    backtracking); the ideal curve gains one cell per cell driven.
    """
    n_reachable = len(reachable_free_cells(workspace, simulator.start))
    return [(length, covered / n_reachable) for length, covered in simulator.coverage_log]


def overlap(simulator):
    """Extra visits divided by covered cells.

    0.0 means no cell was entered twice; 0.3 means 30% more cell entries
    than covered cells (e.g. 130 entries for 100 covered cells).
    """
    covered = len(simulator.visit_count)
    total_visits = sum(simulator.visit_count.values())
    return (total_visits - covered) / covered


def completion_time(simulator, model=DEFAULT_MOTION_MODEL):
    """Driving time + turning time, in seconds (robot drives, then turns in place)."""
    driving = simulator.path_length * model.cell_size_m / model.speed_mps
    turning = simulator.turn_angle / model.turn_speed_dps
    return driving + turning


def energy(simulator, model=DEFAULT_MOTION_MODEL):
    """a * metres driven + b * degrees turned, in energy units."""
    metres = simulator.path_length * model.cell_size_m
    return model.energy_per_m * metres + model.energy_per_deg * simulator.turn_angle


def evaluate(workspace, simulator, model=DEFAULT_MOTION_MODEL):
    """All single-number metrics of one run, the same for every algorithm.

    Timing values are only meaningful if the experiment called
    simulator.start_clock() / stop_clock() around algorithm.run() and did
    not record an animation during the run. The coverage curve is a list,
    so it is returned separately by coverage_curve().
    """
    steps = simulator.step_times
    return {
        "coverage_rate": coverage_rate(workspace, simulator),
        "path_length": simulator.path_length,
        "turns": simulator.turn_count,
        "turn_angle_deg": simulator.turn_angle,
        "overlap": overlap(simulator),
        "completion_time_s": completion_time(simulator, model),
        "energy": energy(simulator, model),
        "computation_time_s": sum(steps) + simulator.tail_time,
        "step_time_median_s": statistics.median(steps) if steps else 0.0,
        "step_time_max_s": max(steps, default=0.0),
        "steps": len(steps),
    }


def summarize(workspace, simulator, regions):
    """Short BA*-specific summary (kept for the BA* run script and tests)."""
    return {
        "coverage_rate": coverage_rate(workspace, simulator),
        "path_length": simulator.path_length,     # in cells (= robot diameters)
        "bm_runs": len(regions),
        "turns": simulator.turn_count,
    }
