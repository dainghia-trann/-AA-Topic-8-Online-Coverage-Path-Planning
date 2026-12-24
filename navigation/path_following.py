"""Drive a robot along a path of waypoints."""


def follow(robot, path, on_segment=None):
    """Drive through the waypoints in order, one straight segment (go_to) each.

    path[0] must be the robot's current position.
    """
    if not path:
        return
    if tuple(path[0]) != robot.position:
        raise ValueError(f"path starts at {path[0]}, but the robot is at {robot.position}")
    for cell in path[1:]:      # skip path[0]: the robot is already there
        robot.go_to(cell)
        if on_segment is not None:
            on_segment(cell)
