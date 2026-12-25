"""Dead-end escape (Defs. III.12-III.13, Alg. 1 line 12).

At a dead end the robot goes to the nearest RETREAT node: an Open node within
sqrt(2) of the trajectory so far. Nearest = shortest path on the graph
(Dijkstra over RCG edges, Euclidean edge lengths; same result as A* to every
retreat node, in one search).

Decisions (not in the paper, needed for robustness on grids):
  - no Open retreat node but other Open nodes exist -> go to the nearest of those;
  - no graph path to any candidate (pruning can split the graph) -> shortest
    path over KNOWN free cells instead (counted as a fallback in the result).
"""

import heapq

from algorithms.offline_bcd.ordering import path_to, shortest_paths_from
from navigation.geometry import distance


def graph_shortest_paths(rcg, start):
    """Dijkstra over the RCG from start: (dist, parent)."""
    dist, parent = {start: 0.0}, {start: None}
    heap, done = [(0.0, start)], set()
    while heap:
        d, cell = heapq.heappop(heap)
        if cell in done:
            continue
        done.add(cell)
        for n in rcg.edges[cell]:
            nd = d + distance(cell, n)
            if n not in dist or nd < dist[n] - 1e-12:
                dist[n], parent[n] = nd, cell
                heapq.heappush(heap, (nd, n))
    return dist, parent


def escape_path(rcg, known_map, current, retreat):
    """Path (list of cells) from current to the nearest escape target, or (None, False)
    when no Open node is left. Returns (path, used_fallback)."""
    candidates = [c for c in retreat if rcg.is_open(c)]
    if not candidates:
        candidates = rcg.open_nodes()
    if not candidates:
        return None, False

    dist, parent = graph_shortest_paths(rcg, current)
    reachable = [c for c in candidates if c in dist]
    if reachable:
        target = min(reachable, key=lambda c: (round(dist[c], 9), c))
        return path_to(parent, target), False

    dist, parent = shortest_paths_from(current, known_map.blocked)
    reachable = [c for c in candidates if c in dist]
    if not reachable:
        raise RuntimeError("C*: Open nodes exist but none can be reached")
    target = min(reachable, key=lambda c: (round(dist[c], 9), c))
    return path_to(parent, target), True
