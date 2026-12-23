"""A* search on a grid (paper's Algorithm 2), shared by all algorithms.

The caller decides which cells are blocked with a `blocked(cell)` function.
BA* passes `model.is_outside_M`, so A* only uses covered tiles ("A* on tiling").

Fixes to the paper's pseudocode (see the decisions log):
- a closed neighbour is skipped (continue with the next neighbour);
- g is only set for a neighbour seen for the first time or reached more cheaply.

Open list = binary heap (heapq), so taking the best cell costs O(log n)
instead of O(n): one search is O(E log V) instead of O(V^2). The earlier
version kept the open list in a dictionary and used min(); it is kept as
astar_dict() for comparison (report: data structure vs. runtime).
Same results: ties between equal f are broken by the order in which cells
were first added to the open list, exactly as min() over the dictionary did,
so both versions return the same path.
"""

import heapq

from navigation.geometry import distance

# 8 moves: straight cost 1, diagonal cost sqrt(2)
MOVES = [(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)]


def neighbors(cell, blocked):
    """Free neighbours of `cell`. A diagonal move may not cut a blocked corner."""
    x, y = cell
    for dx, dy in MOVES:
        n = (x + dx, y + dy)
        if blocked(n):
            continue
        if dx != 0 and dy != 0 and (blocked((x + dx, y)) or blocked((x, y + dy))):
            continue
        yield n


def reconstruct_path(parent, goal):
    path = [goal]
    while parent[path[-1]] is not None:
        path.append(parent[path[-1]])
    path.reverse()
    return path


def astar(start, goal, blocked):
    """Shortest path from start to goal as a list of cells, or None if there is none.

    Heap version. Lazy deletion: when a cell is reached more cheaply, a new
    entry is pushed instead of updating the old one; old entries are skipped
    when they come out (the cell is already closed).
    """
    start, goal = tuple(start), tuple(goal)
    if blocked(start) or blocked(goal):
        return None

    order = {start: 0}                 # cell -> when it first entered the open list (tie-break)
    heap = [(distance(start, goal), 0, start)]   # (f = g + h, first-seen order, cell)
    g = {start: 0.0}
    parent = {start: None}
    closed = set()

    while heap:
        _, _, current = heapq.heappop(heap)       # smallest f in O(log n)
        if current in closed:
            continue                              # stale entry: this cell was already expanded
        if current == goal:
            return reconstruct_path(parent, goal)
        closed.add(current)

        for n in neighbors(current, blocked):
            if n in closed:
                continue
            new_g = g[current] + distance(current, n)
            if n not in g or new_g < g[n]:
                g[n] = new_g
                parent[n] = current
                order.setdefault(n, len(order))
                heapq.heappush(heap, (new_g + distance(n, goal), order[n], n))   # h = straight-line distance
    return None


def astar_dict(start, goal, blocked):
    """Shortest path from start to goal as a list of cells, or None if there is none.

    Original version: open list in a dictionary, best cell found with min()
    (O(n) per step). Follows the paper's Algorithm 2 literally; kept for comparison."""
    start, goal = tuple(start), tuple(goal)
    if blocked(start) or blocked(goal):
        return None

    open_list = {start: distance(start, goal)}   # cell -> f = g + h
    g = {start: 0.0}
    parent = {start: None}
    closed = set()

    while open_list:
        current = min(open_list, key=open_list.get)   # smallest f, scanning the whole open list
        del open_list[current]
        if current == goal:
            return reconstruct_path(parent, goal)
        closed.add(current)

        for n in neighbors(current, blocked):
            if n in closed:
                continue
            new_g = g[current] + distance(current, n)
            if n not in g or new_g < g[n]:
                g[n] = new_g
                parent[n] = current
                open_list[n] = new_g + distance(n, goal)   # h = straight-line distance
    return None


def path_length(path):
    """Total length of a path (sum of segment lengths)."""
    return sum(distance(a, b) for a, b in zip(path, path[1:]))
