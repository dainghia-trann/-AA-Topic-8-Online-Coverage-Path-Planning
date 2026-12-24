"""Run epsilon* on a map, print the metrics and draw the result.

From the project root:
    python -m experiments.run_epsilon_star
    python -m experiments.run_epsilon_star --map maps/test.bmp --start 1 1
    python -m experiments.run_epsilon_star --memory   # also measure peak memory (extra run)
    python -m experiments.run_epsilon_star --navigator astar  # A* instead of Bug2 for escape waypoints (ablation)

Timing values are only valid without --animate / --gif (see world/simulator.py).
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt

from algorithms.epsilon_star.epsilon_star import EpsilonStar
from evaluation.metrics import evaluate
from evaluation.run_info import environment, measure_peak_memory, run_algorithm
from experiments.common import first_free_cell, print_report
from robot.robot import Robot
from visualization import animate_epsilon_star, draw_trace, record_frame
from world.simulator import Simulator
from world.workspace import load_bmp_map

RESULTS = Path(__file__).parent / "results"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--map", default="maps/test.bmp")
    parser.add_argument("--cell-size", type=int, default=1)
    parser.add_argument("--start", type=int, nargs=2, default=None, metavar=("X", "Y"))
    parser.add_argument("--lidar-range", type=int, default=1)
    parser.add_argument("--window", type=int, default=3)
    parser.add_argument("--c-turn", type=float, default=1 / 45)
    parser.add_argument("--forbidden", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--navigator", choices=["bug2", "astar"], default="bug2",
                        help="how to drive to escape waypoints (ablation)")
    parser.add_argument("--animate", action="store_true")
    parser.add_argument("--interval", type=int, default=120)
    parser.add_argument("--gif", default=None)
    parser.add_argument("--gif-every", type=int, default=1)
    parser.add_argument("--no-show", action="store_true")
    parser.add_argument("--memory", action="store_true",
                        help="measure peak memory in a second, identical run (tracemalloc)")
    args = parser.parse_args()

    workspace = load_bmp_map(args.map, cell_size=args.cell_size)
    start = tuple(args.start) if args.start else first_free_cell(workspace)

    simulator = Simulator(workspace, start, lidar_range=args.lidar_range)
    robot = Robot(simulator, start=start)
    def make_algorithm():
        return EpsilonStar(workspace.width, workspace.height, half_window=args.window,
                           c_turn=args.c_turn, forbidden_radius=args.forbidden, seed=args.seed,
                           navigator=args.navigator)

    algorithm = make_algorithm()
    frames = []
    record = args.animate or args.gif

    def on_step(alg, ip, q, q_next, op, target):
        frames.append(record_frame(alg, robot, ip, q, q_next, op, target))

    result, info = run_algorithm(simulator,
                                 lambda: algorithm.run(robot, on_step=on_step if record else None))

    stats = evaluate(workspace, simulator)
    coverage = stats["coverage_rate"]
    peak_mb = None
    if args.memory:
        # Fresh simulator, robot and algorithm, no recording: same run again, only for memory.
        def memory_run():
            sim = Simulator(workspace, start, lidar_range=args.lidar_range)
            make_algorithm().run(Robot(sim, start=start))
        peak_mb = measure_peak_memory(memory_run)

    print(f"map {args.map}, start {start}, levels L = {algorithm.maps.L}")
    if record:
        print("  warning: recording an animation during the run, so the timing values "
              "also include the recording and are not valid")
    extra = ({"iterations": result.iterations, "escapes": result.escapes,
              "navigator": f"{args.navigator} ({result.bug2_steps} Bug2 moves)"} if result
             else {"iterations": "-", "escapes": "-"})
    print_report(info, stats, extra=extra, peak_memory_mb=peak_mb, environment=environment())
    if result is None:
        return                                   # failed run: nothing to draw

    map_name = Path(args.map).stem
    title = (f"epsilon* on {map_name}: length {simulator.path_length:.2f}, "
             f"turns {simulator.turn_count}, coverage {coverage * 100:.1f}%")
    ax = draw_trace(workspace, simulator, title=title)
    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / f"epsilon_star_{map_name}.png"
    ax.figure.savefig(out, dpi=150, bbox_inches="tight")
    print(f"  figure saved: {out}")
    if record:
        plt.close(ax.figure)
        gif_path = RESULTS / args.gif if args.gif else None
        animate_epsilon_star(workspace, algorithm, frames, interval=args.interval,
                             gif_path=gif_path, gif_every=args.gif_every)
        if gif_path:
            print(f"  animation saved: {gif_path}")
    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()
