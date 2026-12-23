"""Step 3 of offline BCD: choose which region to sweep next (greedy).

From the robot's position, the next region is the one whose entry cell is the
closest by TRUE shortest path (the robot knows the map). Finding the best order
of all regions is a TSP-like problem (NP-hard); greedy is a simple heuristic,
enough for an offline reference.

One Dijkstra search from the robot gives the distance to every cell at once,
so choosing among k regions costs one search instead of 4k A* searches.
Moves are the same as A* (algorithms/astar.py): 8 directions, cost 1 or sqrt(2),
no cutting of blocked corners.
"""

import heapq

from algorithms.astar import neighbors
from navigation.geometry import distance


def shortest_paths_from(start, blocked):
    """Dijkstra from start: (dist, parent) dictionaries over all reachable cells."""
    start = tuple(start)
    dist, parent = {start: 0.0}, {start: None}
    heap = [(0.0, start)]
    done = set()
    while heap:
        d, cell = heapq.heappop(heap)
        if cell in done:
            continue                                    # an older, longer entry
        done.add(cell)
        for n in neighbors(cell, blocked):
            nd = d + distance(cell, n)
            if n not in dist or nd < dist[n] - 1e-12:
                dist[n], parent[n] = nd, cell
                heapq.heappush(heap, (nd, n))
    return dist, parent


def path_to(parent, goal):
    """Cells from the Dijkstra start to goal (both included)."""
    path = [tuple(goal)]
    while parent[path[-1]] is not None:
        path.append(parent[path[-1]])
    path.reverse()
    return path


def closest_option(options_by_region, remaining, dist):
    """(region index, option) whose entry is closest; ties: smaller region index, then option order."""
    best = None
    for index in sorted(remaining):
        for order, option in enumerate(options_by_region[index]):
            d = dist.get(option.entry)
            if d is None:
                continue                                # unreachable (should not happen)
            key = (round(d, 9), index, order)
            if best is None or key < best[0]:
                best = (key, index, option)
    if best is None:
        raise RuntimeError("no remaining region can be reached")
    return best[1], best[2]
