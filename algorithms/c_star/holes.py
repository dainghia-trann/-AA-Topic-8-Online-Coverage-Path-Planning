"""Coverage holes (Def. III.14, Alg. 3): find them early and cover them with a TSP tour.

A coverage hole is a fully discovered, uncovered region with no unknown
neighbour, closed in by obstacles and covered area. Without this step the
robot would leave it behind and come back much later through a dead-end
escape (coverage stays complete, the path is just longer).

Detection (after the goal is chosen):
  - flood fill over OPEN nodes from the current node's Open neighbours,
    stopping at Closed nodes and at the goal;
  - not a hole if the region reaches the goal, touches unknown space, or its
    uncovered cells reach unknown space or the goal;
  - not a hole if it has more than max_cells uncovered cells (decision: keeps
    the tour cheap; such large areas are covered by the normal sweep).
Tour: from the current cell through every uncovered cell of the hole to the
goal (the paper's case 1, end = goal); nearest-neighbour start, improved by
2-opt (heuristic, as in the paper). Distances are shortest paths over
known-free cells.
"""

from collections import deque

from algorithms.offline_bcd.ordering import path_to, shortest_paths_from
from algorithms.c_star.rcg import CLOSED

NEIGHBOURS_4 = [(1, 0), (-1, 0), (0, 1), (0, -1)]


def find_hole(rcg, known_map, covered, current, goal, max_cells=200):
    """Uncovered cells of the first coverage hole next to `current`, or None."""
    labelled = set()
    neighbours = rcg.left(current) + rcg.right(current) + [c for c in (rcg.up(current), rcg.down(current)) if c]
    for start in neighbours:
        if start == goal or start in labelled or not rcg.is_open(start):
            continue
        region, reaches_goal = _open_region(rcg, start, goal)
        labelled |= region
        if reaches_goal or any(known_map.touches_unknown(c) for c in region):
            continue
        cells = _uncovered_cells(region, known_map, covered, goal, max_cells)
        if cells:
            return cells
    return None


def _open_region(rcg, start, goal):
    region, queue, reaches_goal = {start}, deque([start]), False
    while queue:
        cell = queue.popleft()
        for n in rcg.edges[cell]:
            if n == goal:
                reaches_goal = True
            elif n not in region and rcg.is_open(n):
                region.add(n)
                queue.append(n)
    return region, reaches_goal


def _uncovered_cells(region, known_map, covered, goal, max_cells):
    """Known-free, uncovered cells connected (N/S/E/W) to the region's nodes.
    None if they touch unknown space, reach the goal or are too many."""
    seeds = [c for c in region if c not in covered]
    cells, queue = set(seeds), deque(seeds)
    while queue:
        x, y = queue.popleft()
        if known_map.touches_unknown((x, y)) or (x, y) == goal:
            return None
        for dx, dy in NEIGHBOURS_4:
            n = (x + dx, y + dy)
            if n not in cells and n not in covered and known_map.is_free(n):
                cells.add(n)
                queue.append(n)
                if len(cells) > max_cells:
                    return None
    return sorted(cells) if cells else None


def hole_tour(known_map, start, cells, goal):
    """Cells to drive through (unit steps): start -> every hole cell -> goal."""
    points = [start] + list(cells) + [goal]
    xs, ys = [p[0] for p in points], [p[1] for p in points]
    box = (min(xs) - 2, max(xs) + 2, min(ys) - 2, max(ys) + 2)

    def blocked(c):                       # known-free cells near the hole only (keeps searches small)
        return known_map.blocked(c) or not (box[0] <= c[0] <= box[1] and box[2] <= c[1] <= box[3])

    searches = [shortest_paths_from(p, blocked) for p in points]
    INF = float("inf")
    d = [[searches[i][0].get(q, INF) for q in points] for i in range(len(points))]

    # Nearest neighbour from the start over the hole cells (indices 1..n), then the goal (n + 1).
    n = len(cells)
    order, todo = [0], set(range(1, n + 1))
    while todo:
        nxt = min(todo, key=lambda j: (d[order[-1]][j], j))
        order.append(nxt)
        todo.remove(nxt)
    order.append(n + 1)
    order = _two_opt(order, d)

    route = [start]
    for a, b in zip(order, order[1:]):
        route += path_to(searches[a][1], points[b])[1:]
    return route


def _two_opt(order, d, max_passes=20):
    """Reverse segments while it shortens the path; the first and last points stay fixed."""
    improved, passes = True, 0
    while improved and passes < max_passes:
        improved, passes = False, passes + 1
        for i in range(1, len(order) - 2):
            for j in range(i + 1, len(order) - 1):
                a, b, c, e = order[i - 1], order[i], order[j], order[j + 1]
                if d[a][c] + d[b][e] < d[a][b] + d[c][e] - 1e-9:
                    order[i:j + 1] = reversed(order[i:j + 1])
                    improved = True
    return order


def close_hole_nodes(rcg, cells):
    for cell in cells:
        if cell in rcg.nodes:
            rcg.nodes[cell].state = CLOSED
