"""Tests for navigation/bug2.py and epsilon* with navigator="bug2"."""

import pytest

from algorithms.epsilon_star.epsilon_star import EpsilonStar
from evaluation.metrics import coverage_rate
from navigation.bug2 import Bug2, m_line
from robot.robot import Robot
from world.random_maps import random_map
from world.simulator import Simulator
from world.workspace import load_bmp_map, workspace_from_rows


def drive_bug2(rows, start, goal, lidar_range=1, limit=500):
    """Drive with Bug2 until it stops; return (final position, cells visited)."""
    ws = workspace_from_rows(rows)
    sim = Simulator(ws, start, lidar_range=lidar_range)
    robot = Robot(sim, start=start)
    bug = Bug2(start, goal)
    visited = [start]
    for _ in range(limit):
        step = bug.next_step(robot.position, robot.lidar())
        if step is None:
            break
        robot.go_to(step)                 # the simulator raises if Bug2 drives into an obstacle
        visited.append(step)
    return robot.position, visited


def test_m_line_is_the_straight_chain_of_cells():
    assert m_line((0, 0), (3, 0)) == [(0, 0), (1, 0), (2, 0), (3, 0)]
    line = m_line((0, 0), (2, 2))
    assert line[0] == (0, 0) and line[-1] == (2, 2)


def test_straight_line_when_nothing_is_in_the_way():
    position, visited = drive_bug2(["......"], (0, 0), (5, 0))
    assert position == (5, 0)
    assert visited == [(x, 0) for x in range(6)]


def test_goes_around_a_wall():
    rows = [".......",
            "...#...",
            "...#...",
            "...#...",
            "......."]
    position, visited = drive_bug2(rows, (0, 2), (6, 2))
    assert position == (6, 2)
    assert (3, 2) not in visited          # never through the wall


def test_gives_up_when_the_target_is_enclosed():
    rows = [".......",
            "....###",
            "....#.#",
            "....###",
            "......."]
    position, _ = drive_bug2(rows, (0, 2), (5, 2))
    assert position != (5, 2)             # returns None instead of looping forever


@pytest.mark.parametrize("seed", range(5))
def test_epsilon_star_with_bug2_covers_random_maps(seed):
    ws = random_map(20, 20, seed=seed)
    start = min(ws.free_cells())
    sim = Simulator(ws, start)
    EpsilonStar(ws.width, ws.height, navigator="bug2").run(Robot(sim, start=start))
    assert coverage_rate(ws, sim) == 1.0


def test_epsilon_star_with_bug2_covers_test_map_and_uses_bug2():
    ws = load_bmp_map("maps/test.bmp")
    start = min(ws.free_cells())
    sim = Simulator(ws, start)
    result = EpsilonStar(ws.width, ws.height, navigator="bug2").run(Robot(sim, start=start))
    assert coverage_rate(ws, sim) == 1.0
    assert result.bug2_steps > 0


def test_unknown_navigator_is_rejected():
    with pytest.raises(ValueError):
        EpsilonStar(5, 5, navigator="dijkstra")
