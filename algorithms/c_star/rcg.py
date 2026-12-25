"""The Rapidly Covering Graph (Def. III.5) on a grid.

Nodes are cells (waypoints); each node is OPEN (not visited) or CLOSED (Def. III.11).
Edges are straight, collision-free segments over known-free cells:
  - along a lap (same column): only between CONSECUTIVE nodes of that column,
    so "up" and "down" each have at most one neighbour;
  - to a neighbouring lap (column x - 1 or x + 1): to nodes within sqrt(2),
    i.e. dy in {-1, 0, 1}.
A robot driving along a lap edge passes every cell between its two nodes,
so cells without a node are still covered.
"""

import bisect
from dataclasses import dataclass

OPEN = "open"
CLOSED = "closed"


@dataclass
class Node:
    cell: tuple
    state: str = OPEN
    is_link: bool = False      # link node (Section III-D): marks an uncovered lap part


class RCG:
    def __init__(self):
        self.nodes = {}            # cell -> Node
        self.edges = {}            # cell -> set of neighbour cells
        self.laps = {}             # x -> sorted list of the y of the nodes in column x

    # ------------------------------------------------------------------
    # Nodes and edges
    # ------------------------------------------------------------------
    def add_node(self, cell, known_map, state=OPEN, is_link=False):
        """Add a node and connect it (graph expansion). Returns the node."""
        if cell in self.nodes:
            return self.nodes[cell]
        node = Node(cell, state, is_link)
        self.nodes[cell] = node
        self.edges[cell] = set()
        bisect.insort(self.laps.setdefault(cell[0], []), cell[1])
        self._connect_lap(cell, known_map)
        self._connect_cross(cell, known_map)
        return node

    def remove_node(self, cell):
        """Remove a node (pruning). Its upper and lower lap neighbours are joined by one edge."""
        above, below = self.up(cell), self.down(cell)
        for other in list(self.edges[cell]):
            self.edges[other].discard(cell)
        del self.edges[cell]
        del self.nodes[cell]
        self.laps[cell[0]].remove(cell[1])
        if above is not None and below is not None:
            self.add_edge(above, below)      # the straight lap segment above-below is free

    def add_edge(self, a, b):
        self.edges[a].add(b)
        self.edges[b].add(a)

    def remove_edge(self, a, b):
        self.edges[a].discard(b)
        self.edges[b].discard(a)

    def lap_nodes_around(self, x, y):
        """(nearest node strictly below y, nearest node strictly above y) in column x, or None."""
        ys = self.laps.get(x, [])
        i = bisect.bisect_left(ys, y)
        below = (x, ys[i - 1]) if i > 0 else None
        j = bisect.bisect_right(ys, y)
        above = (x, ys[j]) if j < len(ys) else None
        return below, above

    def _connect_lap(self, cell, known_map):
        below, above = self.lap_nodes_around(*cell)
        linked = [other for other in (below, above)
                  if other is not None and known_map.segment_is_free(cell, other)]
        for other in linked:
            self.add_edge(cell, other)
        if len(linked) == 2:
            self.remove_edge(below, above)   # the new node splits that lap edge

    def _connect_cross(self, cell, known_map):
        x, y = cell
        for dx in (-1, 1):
            for dy in (-1, 0, 1):
                other = (x + dx, y + dy)
                if (other in self.nodes and other not in self.edges[cell]
                        and known_map.segment_is_free(cell, other)):
                    self.add_edge(cell, other)

    def refresh(self, new_free_cells, known_map):
        """Add edges that became possible because new cells are now known free.

        - a lap gap: two consecutive nodes of a column whose segment was not yet known free;
        - a cross-lap edge whose corner cells were not yet known.
        """
        for x, y in new_free_cells:
            below, above = self.lap_nodes_around(x, y)
            if (below is not None and above is not None and above not in self.edges[below]
                    and known_map.segment_is_free(below, above)):
                self.add_edge(below, above)
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    cell = (x + dx, y + dy)
                    if cell in self.nodes:
                        self._connect_cross(cell, known_map)

    # ------------------------------------------------------------------
    # Neighbours by direction (used by goal selection, Alg. 1)
    # ------------------------------------------------------------------
    def up(self, cell):
        _, above = self.lap_nodes_around(*cell)
        return above if above is not None and above in self.edges[cell] else None

    def down(self, cell):
        below, _ = self.lap_nodes_around(*cell)
        return below if below is not None and below in self.edges[cell] else None

    def left(self, cell):
        return sorted(o for o in self.edges[cell] if o[0] == cell[0] - 1)

    def right(self, cell):
        return sorted(o for o in self.edges[cell] if o[0] == cell[0] + 1)

    def is_open(self, cell):
        return cell is not None and cell in self.nodes and self.nodes[cell].state == OPEN

    def open_nodes(self):
        return [c for c, n in self.nodes.items() if n.state == OPEN]
