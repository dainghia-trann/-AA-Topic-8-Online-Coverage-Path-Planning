import math

from algorithms.astar import astar, path_length
from world.workspace import workspace_from_rows


def blocked_of(rows):
    ws = workspace_from_rows(rows)
    return ws.is_obstacle


def test_straight_line():
    path = astar((0, 0), (3, 0), blocked_of(["....", "...."]))
    assert path == [(0, 0), (1, 0), (2, 0), (3, 0)]


def test_diagonal_is_shorter():
    path = astar((0, 0), (2, 2), blocked_of(["...", "...", "..."]))
    assert math.isclose(path_length(path), 2 * math.sqrt(2))


def test_goes_around_wall():
    rows = [".....",
            ".###.",
            "....."]
    path = astar((0, 1), (4, 1), blocked_of(rows))
    assert path[0] == (0, 1) and path[-1] == (4, 1)
    assert math.isclose(path_length(path), 6)   # up, 4 east, down (no corner cutting)


def test_no_corner_cutting():
    rows = [".#",
            ".."]
    path = astar((0, 1), (1, 0), blocked_of(rows))
    assert path == [(0, 1), (0, 0), (1, 0)]                    # may not cut past (1, 1)


def test_no_path():
    rows = [".#.",
            ".#.",
            ".#."]
    assert astar((0, 0), (2, 0), blocked_of(rows)) is None
