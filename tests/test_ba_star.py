import random

import pytest

from algorithms.ba_star.astar_spt import smooth_path
from algorithms.ba_star.backtracking import (backtracking_list, best_backtracking_point, mu)
from algorithms.ba_star.ba_star import BAStar
from algorithms.ba_star.bm import boustrophedon_motion
from algorithms.ba_star.tiling_model import TilingModel
from algorithms.astar import path_length
from evaluation.metrics import coverage_rate, reachable_free_cells
from navigation.geometry import line_of_sight
from robot.robot import FREE, OBSTACLE, Robot
from world.simulator import Simulator
from world.workspace import Workspace, load_bmp_map
from tests.helpers import make_robot

import numpy as np


# ---------- tiling model ----------

def test_model_free_blocked_unknown():
    m = TilingModel()
    m.update({(1, 0): FREE, (0, 1): OBSTACLE, (2, 0): -1})
    m.cover((0, 0))
    assert m.is_free((1, 0))
    assert m.is_blocked((0, 1)) and m.is_blocked((0, 0))
    assert not m.is_free((2, 0)) and not m.is_blocked((2, 0))   # unknown
    assert m.is_outside_M((1, 0)) and not m.is_outside_M((0, 0))


# ---------- BM ----------

def test_bm_empty_room_full_zigzag():
    rows = ["...", "...", "..."]
    ws, sim, robot = make_robot(rows, start=(0, 0))
    region = boustrophedon_motion(robot, TilingModel())
    assert len(region) == 9
    assert region[:4] == [(0, 0), (0, 1), (0, 2), (1, 2)]     # north first, then east, then south
    assert coverage_rate(ws, sim) == 1.0


def test_bm_stops_at_critical_point():
    rows = [".#.",
            ".#.",
            "..."]
    _, _, robot = make_robot(rows, start=(0, 2))
    region = boustrophedon_motion(robot, TilingModel())
    # start top-left: north blocked, so south first; ends top-right after covering all 7 cells
    assert region[0] == (0, 0)
    assert len(region) == 7


# ---------- backtracking ----------

@pytest.mark.parametrize("free_cell, blocked_cell", [
    ((1, 0), (1, -1)), ((1, 0), (1, 1)),      # b(s1,s8), b(s1,s2)
    ((-1, 0), (-1, -1)), ((-1, 0), (-1, 1)),  # b(s5,s6), b(s5,s4)
    ((0, -1), (-1, -1)), ((0, -1), (1, -1)),  # b(s7,s6), b(s7,s8)
])
def test_mu_patterns(free_cell, blocked_cell):
    m = TilingModel()
    m.cover((0, 0))
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            if (dx, dy) != (0, 0):
                m.update({(dx, dy): OBSTACLE})
    m.update({free_cell: FREE})
    assert mu(m, (0, 0)) >= 1


def test_mu_zero_mid_edge():
    m = TilingModel()
    m.cover((0, 0))
    m.update({c: FREE for c in [(1, -1), (1, 0), (1, 1)]})   # free column to the east
    m.update({c: OBSTACLE for c in [(-1, -1), (-1, 0), (-1, 1), (0, 1), (0, -1)]})
    assert mu(m, (0, 0)) == 0


def test_best_point_euclidean_ties_first():
    m = TilingModel()
    L = [(0, 2), (2, 0), (5, 5)]
    assert best_backtracking_point(m, L, (0, 0)) == (0, 2)


def test_smooth_path_shorter_and_valid():
    m = TilingModel()
    for x in range(5):
        for y in range(3):
            m.cover((x, y))
    path = [(0, 0), (1, 0), (2, 0), (3, 0), (4, 1), (4, 2)]
    smoothed = smooth_path(path, m.is_outside_M)
    assert smoothed[0] == path[0] and smoothed[-1] == path[-1]
    assert path_length(smoothed) <= path_length(path) + 1e-9
    for a, b in zip(smoothed, smoothed[1:]):
        assert line_of_sight(a, b, m.is_outside_M)


# ---------- BA* ----------

def run_ba_star(workspace, start, cost="euclidean"):
    sim = Simulator(workspace, start)
    robot = Robot(sim)
    result = BAStar(cost=cost).run(robot)
    return sim, robot, result


def test_wall_map_needs_backtracking():
    rows = ["...#...",
            "...#...",
            "......."]
    _, _, robot = make_robot(rows, start=(0, 0))
    result = BAStar().run(robot)
    assert len(result.regions) >= 2
    assert backtracking_list(result.model) == []


@pytest.mark.parametrize("cost", ["euclidean", "astar"])
def test_complete_coverage_test_map(cost):
    ws = load_bmp_map("maps/test.bmp")
    sim, _, result = run_ba_star(ws, (1, 1), cost)
    assert coverage_rate(ws, sim) == 1.0
    assert len(result.model.model_M) == len(reachable_free_cells(ws, (1, 1)))


def random_workspace(seed, size=15, n_obstacles=8):
    rng = random.Random(seed)
    grid = np.zeros((size, size), dtype=np.uint8)
    for _ in range(n_obstacles):
        w, h = rng.randint(1, 4), rng.randint(1, 4)
        x, y = rng.randint(0, size - w), rng.randint(0, size - h)
        grid[x:x + w, y:y + h] = 1
    return Workspace(grid)


@pytest.mark.parametrize("seed", range(30))
def test_complete_coverage_random_maps(seed):
    ws = random_workspace(seed)
    start = min(ws.free_cells())
    sim, _, result = run_ba_star(ws, start)
    assert coverage_rate(ws, sim) == 1.0
    # backtracking paths only cross covered tiles
    for path in result.backtracking_paths:
        for a, b in zip(path, path[1:]):
            assert line_of_sight(a, b, result.model.is_outside_M)
