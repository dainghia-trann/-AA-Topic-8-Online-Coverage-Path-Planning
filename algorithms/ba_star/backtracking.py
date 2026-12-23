"""Backtracking points (paper's Eq. 6, 7) and the best one (Eq. 9).

b(s_i, s_j) = 1 if s_i is free and s_j is blocked, else 0              (Eq. 6)
mu(s) = b(s1,s8) + b(s1,s2) + b(s5,s6) + b(s5,s4) + b(s7,s6) + b(s7,s8)  (Eq. 7)
A covered tile s is a backtracking point if mu(s) >= 1; L is the list of them.
"""

import math

from algorithms.astar import astar, path_length
from algorithms.ba_star.astar_spt import smooth_path
from algorithms.ba_star.tiling_model import neighbor
from navigation.geometry import distance

MU_PAIRS = [("s1", "s8"), ("s1", "s2"), ("s5", "s6"),
            ("s5", "s4"), ("s7", "s6"), ("s7", "s8")]


def b(model, s, i, j):
    """Eq. 6."""
    return 1 if model.is_free(neighbor(s, i)) and model.is_blocked(neighbor(s, j)) else 0


def mu(model, s):
    """Eq. 7."""
    return sum(b(model, s, i, j) for i, j in MU_PAIRS)


def backtracking_list(model):
    """The list L: covered tiles with mu >= 1, in scan order (x, then y)."""
    return [s for s in sorted(model.model_M) if mu(model, s) >= 1]


def backtracking_cost(model, start, goal):
    """Length of the A*SPT path from start to goal over covered tiles (inf if none)."""
    path = astar(start, goal, model.is_outside_M)
    if path is None:
        return math.inf
    return path_length(smooth_path(path, model.is_outside_M))


def best_backtracking_point(model, L, critical_point, cost="euclidean"):
    """Eq. 9: the point of L with the smallest cost from the critical point.

    cost = "euclidean": straight-line distance (paper's default)
    cost = "astar":     A*SPT path length (paper's path-based cost)
    Ties: the first point in L wins.
    """
    if cost == "euclidean":
        return min(L, key=lambda s: distance(s, critical_point))
    if cost == "astar":
        return min(L, key=lambda s: backtracking_cost(model, critical_point, s))
    raise ValueError(f"unknown cost {cost!r}; use 'euclidean' or 'astar'")
