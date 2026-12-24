import math

from navigation.geometry import cell_at, distance, line_of_sight, wrap_angle, cells_on_segment


def blocked_set(cells):
    cells = set(cells)
    return lambda c: c in cells


def test_distance_and_cell_at():
    assert distance((0, 0), (3, 4)) == 5
    assert cell_at(0.49, -0.49) == (0, 0)
    assert cell_at(0.5, 1.6) == (1, 2)


def test_wrap_angle():
    assert math.isclose(wrap_angle(3 * math.pi / 2), -math.pi / 2)
    assert math.isclose(wrap_angle(-math.pi), math.pi)


def test_line_of_sight_open_and_blocked():
    assert line_of_sight((0, 0), (5, 2), blocked_set([]))
    assert not line_of_sight((0, 0), (4, 0), blocked_set([(2, 0)]))


def test_robot_width_blocks_corner_cutting():
    # diagonal step past an obstacle corner touches the obstacle with the robot's circle
    assert not line_of_sight((0, 0), (1, 1), blocked_set([(1, 0)]))
    # a straight step next to an obstacle is fine
    assert line_of_sight((0, 0), (0, 1), blocked_set([(1, 0), (1, 1)]))


def test_cells_on_segment():
    assert cells_on_segment((0, 0), (3, 0)) == {(0, 0), (1, 0), (2, 0), (3, 0)}
