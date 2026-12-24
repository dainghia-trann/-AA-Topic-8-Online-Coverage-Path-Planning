"""Run BA* on a map, print the metrics and draw the result.

From the project root:
    python -m experiments.run_ba_star
    python -m experiments.run_ba_star --map maps/test.bmp --start 1 1 --cost astar
    python -m experiments.run_ba_star --memory      # also measure peak memory (extra run)

Timing values are only valid without --animate / --gif (see world/simulator.py).
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt

from algorithms.ba_star.ba_star import BAStar
from evaluation.metrics import evaluate, summarize
from evaluation.run_info import environment, measure_peak_memory, run_algorithm
from experiments.common import first_free_cell, print_report
from robot.robot import Robot
from visualization import BAStarRecorder, animate_ba_star, draw_coverage
from world.simulator import Simulator
from world.workspace import load_bmp_map

RESULTS = Path(__file__).parent / "results"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--map", default="maps/test.bmp")
    parser.add_argument("--cell-size", type=int, default=1)
    parser.add_argument("--start", type=int, nargs=2, default=None, metavar=("X", "Y"))
    parser.add_argument("--lidar-range", type=int, default=1)
    parser.add_argument("--cost", choices=["euclidean", "astar"], default="euclidean")
    parser.add_argument("--animate", action="store_true")
    parser.add_argument("--interval", type=int, default=120)
    parser.add_argument("--gif", default=None)
    parser.add_argument("--gif-every", type=int, default=1)
    parser.add_argument("--no-show", action="store_true", help="save the figure without opening a window")
    parser.add_argument("--memory", action="store_true",
                        help="measure peak memory in a second, identical run (tracemalloc)")
    args = parser.parse_args()

    workspace = load_bmp_map(args.map, cell_size=args.cell_size)
    start = tuple(args.start) if args.start else first_free_cell(workspace)

    simulator = Simulator(workspace, start, lidar_range=args.lidar_range)
    robot = Robot(simulator)
    record = args.animate or args.gif
    recorder = BAStarRecorder(simulator, robot) if record else None
    result, info = run_algorithm(simulator, lambda: BAStar(cost=args.cost).run(robot, on_event=recorder))

    stats = evaluate(workspace, simulator)
    peak_mb = None
    if args.memory:
        # Fresh simulator and robot, no recorder: the same run again, only to measure memory.
        def memory_run():
            sim = Simulator(workspace, start, lidar_range=args.lidar_range)
            BAStar(cost=args.cost).run(Robot(sim))
        peak_mb = measure_peak_memory(memory_run)

    print(f"map {args.map}, start {start}, cost {args.cost}")
    if record:
        print("  warning: recording an animation during the run, so the timing values "
              "also include the recording and are not valid")
    bm_runs = len(result.regions) if result else "-"
    print_report(info, stats, extra={"BM runs": bm_runs}, peak_memory_mb=peak_mb,
                 environment=environment())
    if result is None:
        return                                   # failed run: nothing to draw

    map_name = Path(args.map).stem
    title = (f"BA* on {map_name}: {bm_runs} BM runs, "
             f"length {stats['path_length']:.2f}, coverage {stats['coverage_rate'] * 100:.1f}%")
    ax = draw_coverage(workspace, simulator, result.regions, result.backtracking_paths, title=title)
    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / f"ba_star_{map_name}_{args.cost}.png"
    ax.figure.savefig(out, dpi=150, bbox_inches="tight")
    print(f"  figure saved: {out}")
    if record:
        plt.close(ax.figure)
        gif_path = RESULTS / args.gif if args.gif else None
        animate_ba_star(workspace, recorder, interval=args.interval, gif_path=gif_path, gif_every=args.gif_every)
        if gif_path:
            print(f"  animation saved: {gif_path}")
    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()
