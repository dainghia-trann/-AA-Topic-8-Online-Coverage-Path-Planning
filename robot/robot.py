"""The robot: moves and senses. It keeps NO map and NO algorithm model.

Its position (x', y') is in its OWN frame: it starts at (0, 0), axes aligned
with the room. It never knows the world coordinates.
"""

from world.simulator import FREE, OBSTACLE, UNKNOWN  # noqa: F401  (re-exported for algorithms)

DIRECTIONS = {
    "N": (0, 1), "S": (0, -1), "E": (1, 0), "W": (-1, 0),
    "NE": (1, 1), "NW": (-1, 1), "SE": (1, -1), "SW": (-1, -1),
}


class Robot:
    def __init__(self, simulator, start=(0, 0)):
        self.simulator = simulator
        self.start = tuple(start)
        self.x, self.y = self.start
        self.trace = [self.start]

    @property
    def position(self):
        return (self.x, self.y)

    def cell_in_direction(self, direction):
        dx, dy = DIRECTIONS[direction]
        return (self.x + dx, self.y + dy)

    def go_to(self, cell):
        """Drive in ONE straight line to `cell` (any angle).

        The simulator checks the segment; if it is illegal it raises
        IllegalMoveError and the robot's position does not change.
        """
        dx, dy = cell[0] - self.x, cell[1] - self.y
        self.simulator.drive(dx, dy)
        self.x, self.y = cell
        self.trace.append(self.position)

    def move(self, direction):
        """One step to a neighbour cell: 'N', 'S', 'E', 'W' or a diagonal like 'NE'."""
        self.go_to(self.cell_in_direction(direction))

    def lidar(self):
        """Scan around the robot. Returns {cell in robot frame: FREE / OBSTACLE / UNKNOWN}."""
        readings = self.simulator.lidar()
        return {(self.x + dx, self.y + dy): value for (dx, dy), value in readings.items()}
