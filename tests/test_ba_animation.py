import matplotlib

matplotlib.use("Agg")

from algorithms.ba_star.ba_star import BAStar
from navigation.path_following import follow
from robot.robot import Robot
from visualization import BAStarRecorder, animate_ba_star
from world.simulator import Simulator
from world.workspace import workspace_from_rows
from tests.helpers import make_robot

ROOM = ["........",
        "...##...",
        "...##...",
        "........",
        "........"]


def recorded_run():
    workspace = workspace_from_rows(ROOM)
    simulator = Simulator(workspace, (0, 0))
    robot = Robot(simulator)
    recorder = BAStarRecorder(simulator, robot)
    result = BAStar().run(robot, on_event=recorder)
    return workspace, simulator, robot, recorder, result


def test_events_follow_the_ba_star_loop():
    _, _, _, recorder, result = recorded_run()
    kinds = [f["kind"] for f in recorder.frames]
    assert kinds[0] == "bm_start" and kinds[-1] == "done"
    assert kinds.count("bm_start") == len(result.regions)
    assert kinds.count("plan") == len(result.backtracking_paths)


def test_recorded_regions_match_the_result_in_world_frame():
    _, simulator, robot, recorder, result = recorded_run()
    expected = [[simulator.to_world(c, robot.start) for c in region] for region in result.regions]
    assert recorder.regions == expected


def test_follow_reports_each_segment():
    _, _, robot = make_robot(["......"], start=(0, 0))
    seen = []
    follow(robot, [(0, 0), (2, 0), (5, 0)], on_segment=seen.append)
    assert seen == [(2, 0), (5, 0)]


def test_player_starts_paused_and_can_jump(tmp_path):
    workspace, _, _, recorder, _ = recorded_run()
    gif = tmp_path / "ba.gif"
    fig = animate_ba_star(workspace, recorder, gif_path=gif, gif_every=10)
    assert fig.ba_state["playing"] is False
    for k in range(0, len(recorder.frames), 7):
        fig.ba_show(k)
    fig.ba_show(len(recorder.frames) - 1)
    assert gif.exists()
