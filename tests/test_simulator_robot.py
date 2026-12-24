import math

import pytest

from navigation.path_following import follow
from world.simulator import FREE, OBSTACLE, UNKNOWN, IllegalMoveError
from tests.helpers import make_robot

ROOM = ["......",
        "..#...",
        "......"]     # obstacle at world (2, 1)


def test_robot_starts_at_origin_of_own_frame():
    _, sim, robot = make_robot(ROOM, start=(1, 0))
    assert robot.position == (0, 0)
    assert sim.true_position == (1, 0)


def test_move_updates_both_positions():
    _, sim, robot = make_robot(ROOM, start=(0, 0))
    robot.move("E")
    robot.move("N")
    assert robot.position == (1, 1)
    assert sim.true_position == (1, 1)
    assert sim.path_length == 2
    assert sim.turn_count == 1


def test_illegal_move_raises_and_changes_nothing():
    _, sim, robot = make_robot(ROOM, start=(1, 1))
    with pytest.raises(IllegalMoveError):
        robot.move("E")                   # into the obstacle
    assert robot.position == (0, 0)
    assert sim.true_position == (1, 1)
    with pytest.raises(IllegalMoveError):
        robot.move("W")
        robot.move("W")                   # second step leaves the map


def test_go_to_any_angle():
    _, sim, robot = make_robot(ROOM, start=(0, 0))
    robot.go_to((1, 2))                   # one straight segment at about 63 degrees
    assert robot.position == (1, 2)
    assert sim.true_position == (1, 2)
    assert math.isclose(sim.path_length, math.hypot(1, 2))


def test_go_to_through_obstacle_is_illegal():
    _, sim, robot = make_robot(ROOM, start=(0, 1))
    with pytest.raises(IllegalMoveError):
        robot.go_to((4, 0))               # crosses (2, 1) on the way


def test_lidar_in_robot_frame():
    _, _, robot = make_robot(ROOM, start=(1, 1))
    scan = robot.lidar()
    assert len(scan) == 8
    assert scan[(1, 0)] == OBSTACLE       # world (2, 1)
    assert scan[(0, 1)] == FREE


def test_lidar_hides_cells_behind_obstacle():
    _, _, robot = make_robot(ROOM, start=(1, 1), lidar_range=2)
    scan = robot.lidar()
    assert scan[(1, 0)] == OBSTACLE
    assert scan[(2, 0)] == UNKNOWN        # world (3, 1), behind the obstacle
    assert scan[(-1, 0)] == FREE
    assert scan[(-2, 0)] == OBSTACLE      # outside the map


def test_follow_drives_each_segment():
    _, sim, robot = make_robot(ROOM, start=(0, 0))
    follow(robot, [(0, 0), (0, 2), (5, 2)])
    assert robot.position == (5, 2)
    assert sim.trace == [(0, 0), (0, 2), (5, 2)]


def test_follow_must_start_at_robot():
    _, _, robot = make_robot(ROOM, start=(0, 0))
    with pytest.raises(ValueError):
        follow(robot, [(1, 0), (2, 0)])


def test_robot_with_localization_uses_world_frame():
    _, sim, robot = make_robot(ROOM, start=(1, 0), robot_start=(1, 0))
    robot.move("N")
    assert robot.position == (1, 1) == sim.true_position


def test_lidar_in_world_frame_with_localization():
    _, _, robot = make_robot(ROOM, start=(1, 1), robot_start=(1, 1))
    assert robot.lidar()[(2, 1)] == OBSTACLE     # world (2, 1)


def test_to_world_is_identity_with_localization():
    _, sim, robot = make_robot(ROOM, start=(3, 2), robot_start=(3, 2))
    assert sim.to_world((4, 2), robot.start) == (4, 2)


# ---------------------------------------------------------------------------
# Records used by the evaluation metrics (turn angle, visits, coverage log, timing)
# ---------------------------------------------------------------------------

def test_turn_angle_adds_the_size_of_each_turn():
    _, sim, robot = make_robot(ROOM, start=(0, 0))
    robot.move("E")
    robot.move("N")                       # 90 degree turn
    assert sim.turn_count == 1
    assert math.isclose(sim.turn_angle, 90)


def test_u_turn_counts_180_degrees():
    _, sim, robot = make_robot(ROOM, start=(0, 0))
    robot.move("E")
    robot.move("W")                       # back the way it came
    assert sim.turn_count == 1
    assert math.isclose(sim.turn_angle, 180)


def test_visit_count_counts_each_entry_into_a_cell():
    _, sim, robot = make_robot(ROOM, start=(0, 0))
    robot.move("E")
    robot.move("W")                       # re-enters the start cell
    assert sim.visit_count[(0, 0)] == 2   # start + re-entry
    assert sim.visit_count[(1, 0)] == 1
    assert sim.visited == {(0, 0), (1, 0)}


def test_coverage_log_has_one_entry_per_move_plus_start():
    _, sim, robot = make_robot(ROOM, start=(0, 0))
    robot.move("E")
    robot.move("E")
    robot.move("W")                       # covers nothing new
    assert sim.coverage_log == [(0.0, 1), (1.0, 2), (2.0, 3), (3.0, 3)]


def test_clock_off_records_no_step_times():
    _, sim, robot = make_robot(ROOM, start=(0, 0))
    robot.move("E")
    assert sim.step_times == []


def test_clock_records_one_thinking_time_per_move():
    _, sim, robot = make_robot(ROOM, start=(0, 0))
    sim.start_clock()
    robot.lidar()                         # sensing does not end a step
    robot.move("E")
    robot.move("E")
    sim.stop_clock()
    assert len(sim.step_times) == 2
    assert all(t >= 0 for t in sim.step_times)
    assert sim.tail_time >= 0


def test_illegal_move_does_not_create_a_step():
    _, sim, robot = make_robot(ROOM, start=(1, 1))
    sim.start_clock()
    with pytest.raises(IllegalMoveError):
        robot.move("E")                   # into the obstacle
    sim.stop_clock()
    assert sim.step_times == []
    assert sim.coverage_log == [(0.0, 1)]
