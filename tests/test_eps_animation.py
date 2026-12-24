import matplotlib

matplotlib.use("Agg")

from algorithms.epsilon_star.epsilon_star import EpsilonStar
from robot.robot import Robot
from visualization import animate_epsilon_star, record_frame
from world.simulator import Simulator
from world.workspace import workspace_from_rows


def recorded_run():
    workspace = workspace_from_rows(["......", "..#...", "......", "......"])
    simulator = Simulator(workspace, (0, 0), lidar_range=3)
    robot = Robot(simulator, start=(0, 0))
    algorithm = EpsilonStar(workspace.width, workspace.height)
    frames = []
    algorithm.run(robot, on_step=lambda alg, ip, q, qn, op, t: frames.append(
        record_frame(alg, robot, ip, q, qn, op, t)))
    return workspace, algorithm, frames


def test_one_frame_per_iteration():
    _, algorithm, frames = recorded_run()
    assert frames[0]["q"] == "ST"
    assert frames[-1]["q_next"] == "FN"
    assert frames[-1]["explored"] == algorithm.maps.count("E")


def test_player_can_jump_to_any_frame_and_save_gif(tmp_path):
    workspace, algorithm, frames = recorded_run()
    gif = tmp_path / "run.gif"
    fig = animate_epsilon_star(workspace, algorithm, frames, gif_path=gif, gif_every=5)
    fig.eps_show(len(frames) - 1)
    fig.eps_show(0)
    assert gif.exists() and gif.stat().st_size > 0


def test_player_waits_for_the_user():
    workspace, algorithm, frames = recorded_run()
    fig = animate_epsilon_star(workspace, algorithm, frames)
    assert fig.eps_state == {"i": 0, "playing": False}


def test_levels_shown():
    from visualization import shown_levels
    assert shown_levels(0) == []
    assert shown_levels(3) == [1, 2, 3]
    assert shown_levels(4) == [1, 2, 3, 4]
    assert shown_levels(6) == [1, 2, 3, 6]


def test_negative_potential_is_dark_blue():
    import numpy as np
    from visualization import POTENTIAL_BLUE, EXPLORED_COLOR, potential_cmap, potential_rgb
    rgb = potential_rgb(np.array([[-1.0, 0.0, 5.0]]), 10.0, potential_cmap(10.0))
    assert tuple(rgb[0, 0]) == POTENTIAL_BLUE
    assert tuple(rgb[0, 1]) == EXPLORED_COLOR
    assert tuple(rgb[0, 2]) not in (POTENTIAL_BLUE, EXPLORED_COLOR)


def test_end_marker_appears_only_on_the_last_frame():
    workspace, algorithm, frames = recorded_run()
    fig = animate_epsilon_star(workspace, algorithm, frames)
    assert not any(a.get_visible() for a in fig.eps_end)
    fig.eps_show(len(frames) - 1)
    assert all(a.get_visible() for a in fig.eps_end)
