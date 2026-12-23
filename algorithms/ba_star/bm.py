"""Boustrophedon motion (paper's Algorithm 3).

At each step the robot moves to the first free (uncovered, not obstacle)
neighbour in the priority order north, south, east, west. When none is free,
it has reached a critical point and BM ends.
"""

PRIORITY = ("N", "S", "E", "W")


def sense_and_cover(robot, model):
    """Scan, store the scan in the model, and cover the current tile."""
    model.update(robot.lidar())
    model.cover(robot.position)


def first_available_direction(robot, model):
    for direction in PRIORITY:
        if model.is_free(robot.cell_in_direction(direction)):
            return direction
    return None


def boustrophedon_motion(robot, model, on_step=None):
    """Run one BM. Returns the region: the list of cells from start to critical point."""
    sense_and_cover(robot, model)
    region = [robot.position]
    while True:
        direction = first_available_direction(robot, model)
        if direction is None:
            return region            # critical point
        robot.move(direction)
        sense_and_cover(robot, model)
        region.append(robot.position)
        if on_step is not None:
            on_step(robot, model)
