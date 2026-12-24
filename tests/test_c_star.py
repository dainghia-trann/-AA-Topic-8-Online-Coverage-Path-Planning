"""Tests for C*: algorithms/c_star/."""

import random

import pytest

from algorithms.c_star.c_star import CStar
from algorithms.c_star.holes import hole_tour
from algorithms.c_star.known_map import KnownMap
from algorithms.c_star.pruning import essential_nodes, prune
from algorithms.c_star.rcg import CLOSED, OPEN, RCG
from algorithms.c_star.sampling import frontier_samples
from algorithms.c_star.selection import add_link_nodes, select_goal, update_state
from evaluation.metrics import coverage_rate
from robot.robot import FREE, OBSTACLE, Robot, UNKNOWN
from world.random_maps import random_map
from world.simulator import Simulator
from world.workspace import load_bmp_map, workspace_from_rows


def known_from_rows(rows):
    """KnownMap with every cell of the rows seen ('#' obstacle, '.' free); outside unknown."""
    km = KnownMap()
    height = len(rows)
    for r, row in enumerate(rows):
        for x, ch in enumerate(row):
            km.cells[(x, height - 1 - r)] = OBSTACLE if ch == "#" else FREE
    return km


# ---------------- known map and sampling ----------------

def test_update_returns_only_new_free_cells_and_ignores_unknown():
    km = KnownMap()
    new = km.update({(1, 0): FREE, (2, 0): OBSTACLE, (3, 0): UNKNOWN})
    assert new == [(1, 0)]
    assert km.is_unknown((3, 0)) and km.is_obstacle((2, 0))
    assert km.update({(1, 0): FREE}) == []


def test_only_frontier_samples_become_nodes():
    km = known_from_rows(["#####",
                          "#...#",
                          "#...#",
                          "#...#",
                          "#####"])
    sampled = set()
    nodes = frontier_samples([(2, 2), (1, 1)], km, sampled)
    assert nodes == [(1, 1)]                 # (2, 2) has only free neighbours
    assert sampled == {(2, 2), (1, 1)}
    assert frontier_samples([(1, 1)], km, sampled) == []   # already sampled


def test_segment_checks():
    km = known_from_rows(["..",
                          ".#",
                          ".."])
    assert km.segment_is_free((0, 0), (0, 2))       # along a lap
    assert not km.segment_is_free((1, 0), (1, 2))   # obstacle on the lap
    assert not km.segment_is_free((0, 1), (1, 2))   # diagonal cuts the obstacle's corner


# ---------------- graph ----------------

def test_lap_edges_only_between_consecutive_nodes():
    km = known_from_rows(["."] * 5)
    g = RCG()
    g.add_node((0, 0), km)
    g.add_node((0, 4), km)
    assert g.up((0, 0)) == (0, 4)
    g.add_node((0, 2), km)                         # splits the lap edge
    assert g.up((0, 0)) == (0, 2) and g.up((0, 2)) == (0, 4)
    assert (0, 4) not in g.edges[(0, 0)]
    g.remove_node((0, 2))                          # joins them again
    assert g.up((0, 0)) == (0, 4)


def test_cross_lap_edges_within_sqrt2():
    km = known_from_rows(["...", "...", "..."])
    g = RCG()
    for cell in ((0, 0), (1, 1), (2, 2), (1, 2)):
        g.add_node(cell, km)
    assert g.right((0, 0)) == [(1, 1)]
    assert g.left((2, 2)) == [(1, 1), (1, 2)]


# ---------------- selection ----------------

def test_goal_priority_left_up_down_right():
    km = known_from_rows(["...", "...", "..."])
    g = RCG()
    for cell in ((1, 1), (0, 1), (1, 2), (1, 0), (2, 1)):
        g.add_node(cell, km)
    rng = random.Random(0)
    assert select_goal(g, (1, 1), rng) == (0, 1)        # left first
    g.nodes[(0, 1)].state = CLOSED
    assert select_goal(g, (1, 1), rng) == (1, 2)        # then up
    g.nodes[(1, 2)].state = CLOSED
    assert select_goal(g, (1, 1), rng) == (1, 0)        # then down
    g.nodes[(1, 0)].state = CLOSED
    assert select_goal(g, (1, 1), rng) == (2, 1)        # then right
    g.nodes[(2, 1)].state = CLOSED
    assert select_goal(g, (1, 1), rng) is None          # dead end


def test_node_stays_open_only_if_up_and_down_are_open():
    km = known_from_rows(["."] * 3)
    g = RCG()
    for cell in ((0, 0), (0, 1), (0, 2)):
        g.add_node(cell, km)
    update_state(g, (0, 1))
    assert g.nodes[(0, 1)].state == OPEN
    g.nodes[(0, 2)].state = CLOSED
    update_state(g, (0, 1))
    assert g.nodes[(0, 1)].state == CLOSED


def test_link_node_when_moving_left_past_an_open_lap_part():
    km = known_from_rows([".."] * 5)
    g = RCG()
    for cell in ((1, 0), (1, 4), (0, 0)):
        g.add_node(cell, km)
    update_state(g, (1, 0))                 # no node below -> closes
    links = add_link_nodes(g, km, (1, 0), (0, 0))
    assert links == [(1, 1)]
    assert g.nodes[(1, 1)].is_link and g.nodes[(1, 1)].state == OPEN


# ---------------- pruning ----------------

def test_pruning_keeps_lap_ends_and_removes_middle_nodes():
    km = known_from_rows(["###",
                          "#.#",
                          "#.#",
                          "#.#",
                          "#.#",
                          "###"])                 # one lap x = 1, y = 1..4
    g = RCG()
    for y in range(1, 5):
        g.add_node((1, y), km)
    assert essential_nodes(g, km) == {(1, 1), (1, 4)}
    assert prune(g, km) == 2
    assert g.up((1, 1)) == (1, 4)             # the ends are joined by one edge


# ---------------- holes ----------------

def test_hole_tour_visits_every_hole_cell_with_unit_steps():
    km = known_from_rows(["....", "....", "...."])
    route = hole_tour(km, (0, 0), [(2, 1), (3, 1), (2, 2)], (3, 2))
    assert route[0] == (0, 0) and route[-1] == (3, 2)
    assert {(2, 1), (3, 1), (2, 2)} <= set(route)
    for a, b in zip(route, route[1:]):
        assert max(abs(a[0] - b[0]), abs(a[1] - b[1])) == 1


# ---------------- full runs ----------------

def run_c_star(workspace, start, lidar_range, **options):
    simulator = Simulator(workspace, start, lidar_range=lidar_range)
    result = CStar(**options).run(Robot(simulator))
    return simulator, result


def test_empty_room_is_covered_lap_by_lap():
    ws = workspace_from_rows(["......"] * 4)
    sim, result = run_c_star(ws, (0, 0), lidar_range=3)
    assert coverage_rate(ws, sim) == 1.0
    assert result.escapes == []


@pytest.mark.parametrize("lidar_range", [1, 3])
def test_test_map_is_fully_covered(lidar_range):
    ws = load_bmp_map("maps/test.bmp")
    sim, _ = run_c_star(ws, min(ws.free_cells()), lidar_range)
    assert coverage_rate(ws, sim) == 1.0


@pytest.mark.parametrize("seed", range(10))
@pytest.mark.parametrize("lidar_range", [1, 3])
def test_random_maps_are_fully_covered(seed, lidar_range):
    ws = random_map(20, 20, seed=seed)
    sim, _ = run_c_star(ws, min(ws.free_cells()), lidar_range, seed=seed)
    assert coverage_rate(ws, sim) == 1.0


@pytest.mark.parametrize("prune_on,holes_on", [(False, False), (True, False), (False, True)])
def test_switches_keep_complete_coverage(prune_on, holes_on):
    ws = random_map(20, 20, seed=11)
    sim, _ = run_c_star(ws, min(ws.free_cells()), 3, prune=prune_on, holes=holes_on)
    assert coverage_rate(ws, sim) == 1.0


def test_same_seed_same_path():
    ws = random_map(20, 20, seed=5)
    start = min(ws.free_cells())
    a, _ = run_c_star(ws, start, 1, seed=3)
    b, _ = run_c_star(ws, start, 1, seed=3)
    assert a.trace == b.trace
