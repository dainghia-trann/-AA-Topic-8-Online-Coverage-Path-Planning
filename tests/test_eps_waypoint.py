import math

from algorithms.epsilon_star.maps import Maps
from algorithms.epsilon_star.waypoint import (computing_set_0, cost, directly_reachable,
                                              pick_by_cost, waypoint_level0)


def test_cell_behind_obstacle_is_not_directly_reachable():
    m = Maps(8, 8)
    m.add_obstacles([(2, 3)], (0, 3))
    assert not directly_reachable(m, (0, 3), (3, 3))
    assert directly_reachable(m, (0, 3), (0, 6))


def test_computing_set_keeps_positive_reachable_cells():
    m = Maps(8, 8)
    m.mark_explored((0, 0))
    D = computing_set_0(m, (0, 0), 3)
    assert (0, 0) not in D
    assert (3, 3) in D
    assert len(D) == 15


def test_highest_potential_cells_become_wp():
    m = Maps(8, 8)
    m.mark_explored((1, 0))
    wp, _ = waypoint_level0(m, (1, 0), [], 3)
    assert set(wp) == {(0, y) for y in range(4)}


def test_old_waypoint_is_kept_when_nothing_is_nearby():
    m = Maps(8, 8)
    for x in range(4):
        for y in range(8):
            m.mark_explored((x, y))
    wp, D = waypoint_level0(m, (0, 0), [(7, 7)], 3)
    assert D == [] and wp == [(7, 7)]


def test_cost_prefers_near_and_straight():
    north = math.pi / 2
    assert cost((0, 0), north, (0, 1), 1, 1 / 45) == 1
    assert cost((0, 0), north, (1, 0), 1, 1 / 45) == 3
    assert pick_by_cost([(0, 3), (0, 1), (1, 0)], (0, 0), north, 1, 1 / 45) == (0, 1)
