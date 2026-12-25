"""All methods the experiments can run, under one interface.

A METHOD is an algorithm plus fixed options, e.g. "c_star_no_prune" is C*
with pruning switched off. Each method says:
    algorithm:  which algorithm class to use
    options:    keyword arguments for that class
    randomized: True if the result depends on a seed (epsilon*, C*); these
                need 30 seeds per instance (Section 3.3 of the assignment)

build(method, workspace, simulator, start, seed) returns a function that
runs the method; it is called inside the timing clock by run_algorithm().
extras(method, result) returns method-specific numbers for the results table.
"""

from algorithms.ba_star.ba_star import BAStar
from algorithms.c_star.c_star import CStar
from algorithms.epsilon_star.epsilon_star import EpsilonStar
from algorithms.offline_bcd.offline_bcd import OfflineBCD
from robot.robot import Robot

METHODS = {
    # main methods
    "ba_star":           {"algorithm": "ba_star", "options": {"cost": "euclidean"}, "randomized": False},
    "epsilon_star":      {"algorithm": "epsilon_star", "options": {"navigator": "bug2"}, "randomized": True},
    "c_star":            {"algorithm": "c_star", "options": {"prune": True, "holes": True}, "randomized": True},
    "offline_bcd":       {"algorithm": "offline_bcd", "options": {}, "randomized": False},
    # ablation variants (E6)
    "ba_star_astar_cost": {"algorithm": "ba_star", "options": {"cost": "astar"}, "randomized": False},
    "epsilon_star_astar": {"algorithm": "epsilon_star", "options": {"navigator": "astar"}, "randomized": True},
    "c_star_no_prune":   {"algorithm": "c_star", "options": {"prune": False, "holes": True}, "randomized": True},
    "c_star_no_holes":   {"algorithm": "c_star", "options": {"prune": True, "holes": False}, "randomized": True},
}

MAIN_METHODS = ["ba_star", "epsilon_star", "c_star", "offline_bcd"]


def build(method, workspace, simulator, start, seed):
    """Return a no-argument function that runs `method` on this simulator."""
    spec = METHODS[method]
    options = dict(spec["options"])
    algorithm = spec["algorithm"]
    if algorithm == "ba_star":
        robot = Robot(simulator)                         # robot frame: starts at (0, 0)
        return lambda: BAStar(**options).run(robot)
    if algorithm == "c_star":
        robot = Robot(simulator)                         # robot frame: starts at (0, 0)
        return lambda: CStar(seed=seed, **options).run(robot)
    if algorithm == "epsilon_star":
        robot = Robot(simulator, start=start)            # epsilon* uses map-sized arrays: world frame
        return lambda: EpsilonStar(workspace.width, workspace.height, seed=seed, **options).run(robot)
    if algorithm == "offline_bcd":
        robot = Robot(simulator, start=start)            # offline: knows the map, world frame
        return lambda: OfflineBCD(workspace).run(robot)
    raise ValueError(f"unknown algorithm {algorithm!r}")


def extras(method, result):
    """Method-specific counts for the results table (empty strings when not applicable)."""
    row = {"bm_runs": "", "escapes": "", "hole_tours": "", "safety_net_nodes": "",
           "graph_nodes": "", "fallback_escapes": "", "bug2_moves": "", "regions": ""}
    if result is None:
        return row
    algorithm = METHODS[method]["algorithm"]
    if algorithm == "ba_star":
        row["bm_runs"] = len(result.regions)
    elif algorithm == "epsilon_star":
        row["escapes"] = result.escapes
        row["bug2_moves"] = result.bug2_steps
    elif algorithm == "c_star":
        row["escapes"] = len(result.escapes)
        row["hole_tours"] = len(result.holes)
        row["safety_net_nodes"] = result.safety_net_nodes
        row["graph_nodes"] = len(result.rcg.nodes)
        row["fallback_escapes"] = result.fallback_escapes
    elif algorithm == "offline_bcd":
        row["regions"] = len(result.regions)
    return row
