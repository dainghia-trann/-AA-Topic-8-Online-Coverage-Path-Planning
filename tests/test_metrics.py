"""Tests for evaluation/metrics.py and evaluation/run_info.py."""

import math

from algorithms.ba_star.ba_star import BAStar
from evaluation.metrics import (MotionModel, completion_time, coverage_curve, energy,
                                evaluate, overlap)
from evaluation.run_info import environment, measure_peak_memory, run_algorithm
from robot.robot import Robot
from tests.helpers import make_robot
from world.simulator import Simulator
from world.workspace import load_bmp_map

ROOM = ["....",
        "....",
        "...."]       # 12 free cells, no obstacles


def test_overlap_is_zero_without_revisits():
    _, sim, robot = make_robot(ROOM, start=(0, 0))
    for direction in ("E", "E", "N", "W", "W"):
        robot.move(direction)
    assert overlap(sim) == 0


def test_overlap_counts_extra_entries():
    _, sim, robot = make_robot(ROOM, start=(0, 0))
    robot.move("E")
    robot.move("W")                       # 3 entries for 2 covered cells
    assert math.isclose(overlap(sim), 0.5)


def test_completion_time_and_energy_match_hand_calculation():
    _, sim, robot = make_robot(ROOM, start=(0, 0))
    robot.move("E")
    robot.move("N")                       # 2 cells driven, one 90 degree turn
    model = MotionModel(cell_size_m=0.5, speed_mps=1.0, turn_speed_dps=90.0,
                        energy_per_m=2.0, energy_per_deg=0.1)
    # driving 2 * 0.5 m / 1 m/s = 1 s; turning 90 / 90 = 1 s
    assert math.isclose(completion_time(sim, model), 2.0)
    # 2.0 * 1 m + 0.1 * 90 deg = 11
    assert math.isclose(energy(sim, model), 11.0)


def test_coverage_curve_starts_at_one_cell_and_ends_at_final_coverage():
    workspace, sim, robot = make_robot(ROOM, start=(0, 0))
    robot.move("E")
    robot.move("E")
    curve = coverage_curve(workspace, sim)
    assert curve[0] == (0.0, 1 / 12)
    assert curve[-1] == (2.0, 3 / 12)


def test_evaluate_full_ba_star_run():
    workspace = load_bmp_map("maps/test.bmp")
    start = min(workspace.free_cells())
    sim = Simulator(workspace, start)
    robot = Robot(sim)
    result, info = run_algorithm(sim, lambda: BAStar().run(robot))
    stats = evaluate(workspace, sim)
    assert info == {"success": True, "error": ""}
    assert result is not None
    assert stats["coverage_rate"] == 1.0
    assert stats["steps"] == len(sim.trace) - 1        # one step per straight segment
    assert stats["computation_time_s"] > 0
    assert stats["step_time_max_s"] >= stats["step_time_median_s"] >= 0
    assert stats["turn_angle_deg"] >= 0
    assert 0 <= stats["overlap"]


def test_run_algorithm_records_failure():
    _, sim, _ = make_robot(ROOM, start=(0, 0))

    def failing_run():
        raise RuntimeError("did not finish")

    result, info = run_algorithm(sim, failing_run)
    assert result is None
    assert info["success"] is False
    assert "did not finish" in info["error"]


def test_peak_memory_is_positive():
    assert measure_peak_memory(lambda: [0] * 100_000) > 0


def test_environment_has_versions():
    env = environment()
    assert set(env) == {"python", "numpy", "os", "cpu"}
