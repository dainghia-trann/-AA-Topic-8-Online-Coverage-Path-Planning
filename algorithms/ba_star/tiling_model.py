"""BA*'s own model of the world, built only from the robot's scans.

- model_M: the set of covered tiles (the paper's model M). One tile = one cell.
- cells:   what the robot has sensed so far: cell -> FREE or OBSTACLE.
           Cells never sensed are unknown.

Neighbour names follow the paper's Fig. 4:
s1 E, s2 NE, s3 N, s4 NW, s5 W, s6 SW, s7 S, s8 SE.
"""

from robot.robot import FREE, OBSTACLE, UNKNOWN

NEIGHBOR_OFFSETS = {
    "s1": (1, 0), "s2": (1, 1), "s3": (0, 1), "s4": (-1, 1),
    "s5": (-1, 0), "s6": (-1, -1), "s7": (0, -1), "s8": (1, -1),
}


def neighbor(cell, name):
    dx, dy = NEIGHBOR_OFFSETS[name]
    return (cell[0] + dx, cell[1] + dy)


class TilingModel:
    def __init__(self):
        self.model_M = set()
        self.cells = {}

    def update(self, scan):
        """Store a lidar scan {cell: FREE / OBSTACLE / UNKNOWN}; unknown readings are ignored."""
        for cell, value in scan.items():
            if value != UNKNOWN:
                self.cells[cell] = value

    def cover(self, cell):
        """Add a tile to M (paper: after every BM move, and the start)."""
        self.model_M.add(tuple(cell))

    def is_covered(self, cell):
        return tuple(cell) in self.model_M

    def is_obstacle(self, cell):
        return self.cells.get(tuple(cell)) == OBSTACLE

    def is_free(self, cell):
        """Free = sensed free AND not yet covered (an unknown cell is not free)."""
        return self.cells.get(tuple(cell)) == FREE and not self.is_covered(cell)

    def is_blocked(self, cell):
        """Blocked = obstacle or already covered (paper's definition for BM and mu)."""
        return self.is_obstacle(cell) or self.is_covered(cell)

    def is_outside_M(self, cell):
        """Blocked for backtracking: A* and A*SPT may only use covered tiles."""
        return not self.is_covered(cell)
