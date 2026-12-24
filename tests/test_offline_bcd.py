"""Tests for the offline reference: algorithms/offline_bcd/."""

import pytest

from algorithms.offline_bcd.decomposition import decompose
from algorithms.offline_bcd.offline_bcd import OfflineBCD
from algorithms.offline_bcd.sweep import sweep_options
from evaluation.metrics import coverage_rate, reachable_free_cells
from evaluation.run_info import run_algorithm
from robot.robot import Robot
from world.random_maps import random_map
from world.simulator import Simulator
from world.workspace import load_bmp_map, workspace_from_rows


def regions_of(rows):
    ws = workspace_from_rows(rows)
    return ws, decompose(ws.width, ws.height, ws.is_free)


def run_bcd(workspace, start):
    simulator = Simulator(workspace, start)
    robot = Robot(simulator, start=start)
    result, info = run_algorithm(simulator, lambda: OfflineBCD(workspace).run(robot))
    return simulator, result, info


# ---------------- decomposition ----------------

def test_empty_room_is_one_region():
    _, regions = regions_of(["....."] * 4)
    assert len(regions) == 1
    assert regions[0].size() == 20


def test_central_obstacle_gives_four_regions():
    # left of the obstacle, below it, above it (split), right of it (merge)
    _, regions = regions_of([".....",
                             ".###.",
                             "....."])
    assert len(regions) == 4


def test_every_free_cell_is_in_exactly_one_region():
    ws = random_map(25, 25, seed=3)
    regions = decompose(ws.width, ws.height, ws.is_free)
    cells = [c for r in regions for c in r.cells()]
    assert len(cells) == len(set(cells))
    assert set(cells) == set(ws.free_cells())


def test_region_columns_are_consecutive_and_linked():
    ws = random_map(25, 25, seed=4)
    for region in decompose(ws.width, ws.height, ws.is_free):
        for (x1, lo1, hi1), (x2, lo2, hi2) in zip(region.columns, region.columns[1:]):
            assert x2 == x1 + 1
            assert max(lo1, lo2) <= min(hi1, hi2)       # neighbouring columns share a row


# ---------------- sweep ----------------

def test_sweep_steps_are_single_nsew_moves_inside_the_region():
    ws = random_map(25, 25, seed=5)
    for region in decompose(ws.width, ws.height, ws.is_free):
        inside = set(region.cells())
        for option in sweep_options(region):
            assert set(option.cells) == inside           # every cell of the region is visited
            for a, b in zip(option.cells, option.cells[1:]):
                assert abs(a[0] - b[0]) + abs(a[1] - b[1]) == 1


def test_empty_room_sweep_is_a_plain_zigzag():
    _, regions = regions_of(["..."] * 3)
    option = sweep_options(regions[0])[0]                # start left, bottom
    assert option.cells == [(0, 0), (0, 1), (0, 2), (1, 2), (1, 1), (1, 0), (2, 0), (2, 1), (2, 2)]


# ---------------- full runs ----------------

def test_test_map_is_fully_covered():
    workspace = load_bmp_map("maps/test.bmp")
    start = min(workspace.free_cells())
    simulator, result, info = run_bcd(workspace, start)
    assert info["success"]
    assert coverage_rate(workspace, simulator) == 1.0
    assert sorted(result.order) == list(range(len(result.regions)))


@pytest.mark.parametrize("seed", range(20))
def test_random_maps_are_fully_covered(seed):
    workspace = random_map(20, 20, seed=seed)
    start = min(workspace.free_cells())
    simulator, _, info = run_bcd(workspace, start)
    assert info["success"], info["error"]
    assert coverage_rate(workspace, simulator) == 1.0
    n = len(reachable_free_cells(workspace, start))
    assert simulator.path_length >= n - 1                # no path can beat the lower bound


def test_start_in_the_middle():
    workspace = workspace_from_rows([".......",
                                     ".##.##.",
                                     "......."])
    simulator, _, info = run_bcd(workspace, (3, 1))
    assert info["success"]
    assert coverage_rate(workspace, simulator) == 1.0
