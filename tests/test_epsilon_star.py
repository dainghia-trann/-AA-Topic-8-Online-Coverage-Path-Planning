from algorithms.epsilon_star.epsilon_star import EpsilonStar
from evaluation.metrics import coverage_rate
from robot.robot import Robot
from world.simulator import Simulator
from world.workspace import load_bmp_map, workspace_from_rows


def run(workspace, start, lidar_range=3):
    simulator = Simulator(workspace, start, lidar_range=lidar_range)
    robot = Robot(simulator, start=start)
    result = EpsilonStar(workspace.width, workspace.height).run(robot)
    return simulator, result


def test_empty_room_is_covered_column_by_column():
    workspace = workspace_from_rows(["........"] * 6)
    simulator, result = run(workspace, (0, 0))
    assert coverage_rate(workspace, simulator) == 1.0
    assert result.states[0] == "ST" and result.states[-1] == "FN"
    assert simulator.trace[:7] == [(0, y) for y in range(6)] + [(1, 5)]


def test_room_with_obstacles_is_fully_covered():
    workspace = workspace_from_rows([
        "..........",
        "..##......",
        "..##...#..",
        ".......#..",
        "....###...",
        "..........",
    ])
    simulator, _ = run(workspace, (0, 0))
    assert coverage_rate(workspace, simulator) == 1.0


def test_test_map_is_fully_covered():
    workspace = load_bmp_map("maps/test.bmp")
    simulator, result = run(workspace, min(workspace.free_cells()))
    assert coverage_rate(workspace, simulator) == 1.0
    assert result.states[-1] == "FN"

