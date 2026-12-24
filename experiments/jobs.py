"""Jobs: one job = one run of one method on one instance (map + start) with one seed.

run_job(job) is the function the worker processes call. It must stay a
top-level function so it can be sent to other processes on Windows.

Each finished job gives
  - one row for runs.csv: the job's settings, every metric of
    evaluation.metrics.evaluate(), method-specific counts, success/error;
  - one row for curves.csv: the coverage-over-time curve, stored compactly
    as the path length at which coverage first reached 1%, 2%, ..., 100%
    (empty when that coverage was never reached).
"""

import hashlib
import math

from evaluation.metrics import evaluate, reachable_free_cells
from evaluation.run_info import measure_peak_memory, run_algorithm
from experiments.methods import METHODS, build, extras
from world.simulator import Simulator
from world.workspace import load_bmp_map

CURVE_LEVELS = list(range(1, 101))          # coverage percentages stored per run

JOB_FIELDS = ["job_id", "experiment", "map_set", "map", "width", "height", "density",
              "start_label", "start_x", "start_y", "method", "algorithm", "lidar_range", "seed"]


def job_id(job):
    """Stable short id from the settings that define a run (same settings -> same id)."""
    key = "|".join(str(job[k]) for k in ("experiment", "map_set", "map", "start_label",
                                         "method", "lidar_range", "seed"))
    return hashlib.sha1(key.encode("utf-8")).hexdigest()[:16]


def density_from_name(map_name):
    """'random_40x40_r20_s3.bmp' -> 20; other maps -> ''."""
    for part in map_name.split("_"):
        if part.startswith("r") and part[1:].isdigit():
            return int(part[1:])
    return ""


def run_job(job):
    """Run one job; return (runs row, curves row). Never raises: failures are recorded."""
    workspace = load_bmp_map(job["map_path"])
    start = (job["start_x"], job["start_y"])
    reachable = len(reachable_free_cells(workspace, start))

    simulator = Simulator(workspace, start, lidar_range=job["lidar_range"])
    try:
        run = build(job["method"], workspace, simulator, start, job["seed"])
        result, info = run_algorithm(simulator, run)
    except Exception as error:                          # a bug outside the algorithm's run
        result, info = None, {"success": False, "error": f"{type(error).__name__}: {error}"}

    stats = evaluate(workspace, simulator)
    row = {k: job[k] for k in JOB_FIELDS}
    row.update({"free_cells": len(workspace.free_cells()), "reachable_cells": reachable,
                "lower_bound": reachable - 1})
    row.update(stats)
    row.update(extras(job["method"], result))
    row.update(info)

    row["peak_memory_mb"] = ""
    if job.get("memory") and info["success"]:
        def memory_run():
            sim = Simulator(workspace, start, lidar_range=job["lidar_range"])
            build(job["method"], workspace, sim, start, job["seed"])()
        row["peak_memory_mb"] = round(measure_peak_memory(memory_run), 4)

    curve = {"job_id": job["job_id"]}
    levels = iter(CURVE_LEVELS)
    level = next(levels)
    for length, covered in simulator.coverage_log:
        percent = 100.0 * covered / reachable
        while level is not None and percent + 1e-9 >= level:
            curve[f"c{level}"] = round(length, 4)
            level = next(levels, None)
    for lv in CURVE_LEVELS:
        curve.setdefault(f"c{lv}", "")
    return row, curve


def estimated_cost(job):
    """Rough relative cost (bigger first keeps all workers busy until the end)."""
    slow = 10 if METHODS[job["method"]]["algorithm"] == "epsilon_star" else 1
    return slow * job["width"] * job["height"] * math.log(job["width"] * job["height"] + 2)
