"""Small geometry helpers shared by the simulator and the algorithms.

IMPORTANT: this file must not import anything from the project
(only standard modules like math). world/simulator.py imports it,
so an import from robot/ or algorithms/ here would be circular.

Coordinates: cell (x, y) has its centre at the point (x, y) and covers
x - 0.5 .. x + 0.5 and y - 0.5 .. y + 0.5. x grows to the east, y to the north.
"""

import math

ROBOT_RADIUS = 0.49   # a bit less than 0.5, so the circle edge never lands exactly on a cell border
SAMPLE_STEP = 0.05    # distance between checked points along a segment (in cells)


def distance(a, b):
    """Straight-line (Euclidean) distance between two points or cells."""
    return math.hypot(b[0] - a[0], b[1] - a[1])


def heading(a, b):
    """Direction of the segment a -> b in radians (0 = east, counter-clockwise), Eq. 10."""
    return math.atan2(b[1] - a[1], b[0] - a[0])


def wrap_angle(angle):
    """Bring an angle into (-pi, pi]."""
    angle = math.fmod(angle, 2 * math.pi)
    if angle <= -math.pi:
        angle += 2 * math.pi
    elif angle > math.pi:
        angle -= 2 * math.pi
    return angle


def cell_at(px, py):
    """The cell that contains the point (px, py)."""
    return (math.floor(px + 0.5), math.floor(py + 0.5))


# cos and sin of the 8 directions (every 45 degrees), computed once.
_CIRCLE_DIRECTIONS = [(math.cos(k * math.pi / 4), math.sin(k * math.pi / 4)) for k in range(8)]


def circle_points(px, py, radius):
    """The centre and 8 points on the robot's circle (every 45 degrees)."""
    points = [(px, py)]
    for c, s in _CIRCLE_DIRECTIONS:
        points.append((px + radius * c, py + radius * s))
    return points


def robot_fits_at(px, py, blocked, radius=ROBOT_RADIUS):
    """True if none of the checked points of the robot's circle is on a blocked cell."""
    return all(not blocked(cell_at(x, y)) for x, y in circle_points(px, py, radius))


def sample_segment(a, b, step=SAMPLE_STEP):
    """Points from a to b (both included), at most `step` apart."""
    n = max(1, math.ceil(distance(a, b) / step))
    return [(a[0] + (b[0] - a[0]) * i / n, a[1] + (b[1] - a[1]) * i / n) for i in range(n + 1)]


def line_of_sight(a, b, blocked, radius=ROBOT_RADIUS, step=SAMPLE_STEP):
    """True if a robot of `radius` can drive straight from a to b.

    `blocked(cell)` says which cells the robot may not touch:
    - simulator: obstacles of the TRUE map
    - A*SPT: every cell that is not in the model M
    """
    # Same answer as checking robot_fits_at() at every sample, but faster:
    #   - each distinct cell is passed to blocked() only once (neighbouring
    #     samples mostly fall in the same few cells);
    #   - with radius 0 only the centre is checked (the 8 circle points would
    #     all be the centre again);
    #   - it still stops at the first blocked cell.
    checked = set()
    for px, py in sample_segment(a, b, step):
        points = ((px, py),) if radius == 0 else circle_points(px, py, radius)
        for x, y in points:
            cell = cell_at(x, y)
            if cell not in checked:
                checked.add(cell)
                if blocked(cell):
                    return False
    return True


def cells_on_segment(a, b, step=SAMPLE_STEP):
    """Cells the robot's CENTRE passes through when driving from a to b."""
    return {cell_at(px, py) for px, py in sample_segment(a, b, step)}
