"""C*'s own map, built only from lidar scans (robot frame).

A cell is FREE or OBSTACLE once the lidar has seen it; a cell that is not
stored is UNKNOWN. The true map is never read. Cells never change, so a
reading is stored once and kept.
"""

from navigation.geometry import ROBOT_RADIUS, line_of_sight
from robot.robot import FREE, OBSTACLE, UNKNOWN

NEIGHBOURS_8 = [(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)]


class KnownMap:
    def __init__(self):
        self.cells = {}                      # cell -> FREE / OBSTACLE

    def update(self, scan):
        """Store a lidar scan {cell: FREE / OBSTACLE / UNKNOWN}; return the NEWLY seen free cells."""
        new_free = []
        for cell, value in scan.items():
            if value == UNKNOWN or cell in self.cells:
                continue
            self.cells[cell] = value
            if value == FREE:
                new_free.append(cell)
        return new_free

    def mark_free(self, cell):
        """The robot stands here, so it is free (the lidar does not report the robot's own cell)."""
        self.cells[cell] = FREE

    def is_free(self, cell):
        return self.cells.get(cell) == FREE

    def is_obstacle(self, cell):
        return self.cells.get(cell) == OBSTACLE

    def is_unknown(self, cell):
        return cell not in self.cells

    def blocked(self, cell):
        """For path checks: only KNOWN free cells may be used."""
        return self.cells.get(cell) != FREE

    def touches_unknown(self, cell):
        """True if one of the 8 neighbours has not been seen yet."""
        x, y = cell
        return any((x + dx, y + dy) not in self.cells for dx, dy in NEIGHBOURS_8)

    def is_frontier(self, cell):
        """Frontier sample (Def. III.3 with w = 1 cell): a free cell with an obstacle,
        the map edge (seen as an obstacle) or an unknown cell among its 8 neighbours."""
        x, y = cell
        return any(self.cells.get((x + dx, y + dy)) != FREE for dx, dy in NEIGHBOURS_8)

    def segment_is_free(self, a, b):
        """The robot (radius 0.49 cell) can drive straight from a to b over known-free cells.

        The two segment types of the graph have exact cheap checks (same answer
        as line_of_sight with radius 0.49, much faster):
          - vertical (along a lap): every cell from a to b is known free;
          - one step (to a neighbouring lap): both cells free and, for a
            diagonal step, the two corner cells free (no corner cutting).
        Any other segment uses the general line_of_sight check.
        """
        (ax, ay), (bx, by) = a, b
        if ax == bx:
            lo, hi = min(ay, by), max(ay, by)
            return all(self.is_free((ax, y)) for y in range(lo, hi + 1))
        if abs(bx - ax) <= 1 and abs(by - ay) <= 1:
            if not (self.is_free(a) and self.is_free(b)):
                return False
            return ay == by or (self.is_free((bx, ay)) and self.is_free((ax, by)))
        return line_of_sight(a, b, self.blocked, ROBOT_RADIUS)
