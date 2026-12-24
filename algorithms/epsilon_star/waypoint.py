import math

from navigation.geometry import ROBOT_RADIUS, distance, heading, line_of_sight, wrap_angle


def directly_reachable(maps, lam, cell):
    """True if the robot can drive straight from lam to cell on epsilon*'s own map.

    Checked with the robot's real size (radius 0.49 cell), the same test the
    simulator uses for every move. An earlier version checked only the centre
    line (radius 0): it accepted targets reachable only by squeezing between
    two obstacle corners, which the robot cannot do, and the robot could then
    oscillate forever between two cells (decisions log, Dec 2026).
    """
    return cell == lam or line_of_sight(lam, cell, maps.is_obstacle, radius=ROBOT_RADIUS)


def computing_set_0(maps, lam, half):
    return [cell for cell in maps.window(lam, half)
            if maps.potential0(cell) > 0 and directly_reachable(maps, lam, cell)]


def computing_set(maps, level, lam):
    return [index for index in maps.coarse_neighborhood(level, lam) if maps.potential(level, index) > 0]


def cost(lam, current_heading, cell, c_travel, c_turn):
    d = distance(lam, cell)
    if d == 0:
        return 0.0
    turn = 0.0 if current_heading is None else abs(math.degrees(wrap_angle(heading(lam, cell) - current_heading)))
    return d * c_travel + turn * c_turn


def pick_by_cost(cells, lam, current_heading, c_travel, c_turn):
    return min(cells, key=lambda cell: (round(cost(lam, current_heading, cell, c_travel, c_turn), 9), cell))


def waypoint_level0(maps, lam, wp_prev, half):
    D = computing_set_0(maps, lam, half)
    if D:
        best = max(maps.potential0(cell) for cell in D)
        return [cell for cell in D if maps.potential0(cell) == best], D
    if wp_prev and maps.potential0(wp_prev[0]) > 0:
        return list(wp_prev), D
    return [], D


def waypoint_level(maps, level, lam, rng):
    D = computing_set(maps, level, lam)
    if not D:
        return [], D, None
    best = max(D, key=lambda index: (maps.potential(level, index), -index))
    return [rng.choice(maps.unexplored_cells(level, best))], D, best
