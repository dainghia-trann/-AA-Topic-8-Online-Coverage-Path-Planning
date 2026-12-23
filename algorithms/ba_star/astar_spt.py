"""A*SPT: shorten an A* path by connecting to the FARTHEST visible waypoint."""

from navigation.geometry import ROBOT_RADIUS, line_of_sight


def smooth_path(path, blocked, radius=ROBOT_RADIUS):
    """From each kept point, jump to the farthest later point with line of sight.

    blocked: for BA*, model.is_outside_M (only covered tiles may be crossed).
    The result never crosses a blocked cell and is never longer than `path`.
    """
    if len(path) <= 2:
        return list(path)
    smoothed = [path[0]]
    i = 0
    while i < len(path) - 1:
        j = len(path) - 1
        while j > i + 1 and not line_of_sight(path[i], path[j], blocked, radius):
            j -= 1
        smoothed.append(path[j])
        i = j
    return smoothed
