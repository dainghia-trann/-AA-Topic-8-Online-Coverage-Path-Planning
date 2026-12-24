"""Shared test helpers."""

from robot.robot import Robot
from world.simulator import Simulator
from world.workspace import workspace_from_rows


def make_robot(rows, start, lidar_range=1, robot_start=(0, 0)):
    """Workspace from text rows (first row = top), simulator and robot at `start` (world frame)."""
    workspace = workspace_from_rows(rows)
    simulator = Simulator(workspace, start, lidar_range=lidar_range)
    return workspace, simulator, Robot(simulator, start=robot_start)
