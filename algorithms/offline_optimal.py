"""Exact optimal coverage path on small maps (E7: optimality gap).

Problem: start at the start cell and visit every reachable free cell at least
once, with the shortest total path. Revisiting cells is allowed, so this is a
shortest Hamiltonian PATH over the cells with shortest-path distances
between them (the "metric closure"): a TSP path with a fixed start and a free end.

Distances use the same moves as A* in this project: 8 directions, cost 1 or
sqrt(2), no cutting of obstacle corners. The optimum is therefore exact for
that move model. Methods that drive straight lines at any angle (A*SPT,
C* escapes) could in principle be very slightly shorter; on the tiny 6x6 maps
this hardly occurs (mention in the report if a method beats the "optimum").

Solver: integer linear program, solved with HiGHS through scipy.optimize.milp
(part of SciPy, no extra installation, works the same on Windows and Linux).
  x[i, j] = 1 if the path goes from node i directly to node j.
  A dummy node closes the path into a tour: dummy -> start costs 0, every
  cell -> dummy costs 0 (the path may end anywhere), dummy -> other cells is forbidden.
  Each node has exactly one way in and one way out. Subtours are removed
  lazily: solve, find cycles that do not contain the dummy, forbid each with
  sum(x inside S) <= |S| - 1, solve again (Dantzig-Fulkerson-Johnson cuts).
Practical for up to about 40 cells.
"""

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from algorithms.offline_bcd.ordering import shortest_paths_from
from evaluation.metrics import reachable_free_cells

DUMMY = "dummy"


def distance_matrix(workspace, cells):
    """d[a][b] = shortest 8-connected path length between cells a and b."""
    return {a: shortest_paths_from(a, workspace.is_obstacle)[0] for a in cells}


def optimal_coverage_length(workspace, start, max_cells=40, time_limit=600):
    """(optimal length, visiting order of the cells) for the reachable region of `start`."""
    start = tuple(start)
    cells = sorted(reachable_free_cells(workspace, start))
    if len(cells) > max_cells:
        raise ValueError(f"{len(cells)} cells: too many for the exact solver (max {max_cells})")
    if len(cells) == 1:
        return 0.0, cells
    d = distance_matrix(workspace, cells)
    nodes = cells + [DUMMY]

    def cost(a, b):
        if a == DUMMY:
            return 0.0 if b == start else None          # the path starts at `start`
        if b == DUMMY:
            return 0.0                                   # ... and may end anywhere
        return d[a][b]

    arcs = [(a, b) for a in nodes for b in nodes if a != b and cost(a, b) is not None]
    index = {arc: k for k, arc in enumerate(arcs)}        # variable number of each arc
    c = np.array([cost(a, b) for a, b in arcs])

    # Degree constraints: one arc into and one arc out of every node.
    rows = []
    for n in nodes:
        into = np.zeros(len(arcs))
        out = np.zeros(len(arcs))
        for (a, b), k in index.items():
            if b == n:
                into[k] = 1
            if a == n:
                out[k] = 1
        rows += [into, out]
    constraints = [LinearConstraint(np.array(rows), 1, 1)]

    while True:
        result = milp(c, constraints=constraints, integrality=np.ones(len(arcs)),
                      bounds=Bounds(0, 1), options={"time_limit": time_limit})
        if not result.success:
            raise RuntimeError(f"ILP not solved: {result.message}")
        succ = {a: b for (a, b), k in index.items() if result.x[k] > 0.5}

        cycles, seen = [], set()
        for n in nodes:
            if n in seen:
                continue
            cycle, cur = [], n
            while cur not in seen:
                seen.add(cur)
                cycle.append(cur)
                cur = succ[cur]
            cycles.append(cycle)
        subtours = [cyc for cyc in cycles if DUMMY not in cyc]
        if not subtours:
            break
        for s in subtours:                                # forbid each subtour
            members = set(s)
            row = np.zeros(len(arcs))
            for (a, b), k in index.items():
                if a in members and b in members:
                    row[k] = 1
            constraints.append(LinearConstraint(row, -np.inf, len(s) - 1))

    order, cur = [], start
    while cur != DUMMY:
        order.append(cur)
        cur = succ[cur]
    length = sum(d[a][b] for a, b in zip(order, order[1:]))
    return length, order
