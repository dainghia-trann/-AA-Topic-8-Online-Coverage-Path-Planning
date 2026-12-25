"""Run C* on a map, print the metrics and draw the result.

From the project root:
    python -m experiments.run_c_star
    python -m experiments.run_c_star --map maps/test.bmp --start 1 1 --lidar-range 3 --seed 4
    python -m experiments.run_c_star --no-prune --no-holes      # ablation switches
    python -m experiments.run_c_star --memory                   # also measure peak memory (extra run)

Timing values are only valid without recording (see world/simulator.py).
C* breaks ties at random: use --seed to choose the run (30 seeds per instance
in the experiments).
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt

from algorithms.c_star.c_star import CStar
from evaluation.metrics import evaluate
from evaluation.run_info import environment, measure_peak_memory, run_algorithm
from experiments.common import first_free_cell, print_report
from robot.robot import Robot
from visualization import draw_c_star
from world.simulator import Simulator
from world.workspace import load_bmp_map

RESULTS = Path(__file__).parent / "results"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--map", default="maps/test.bmp")
    parser.add_argument("--cell-size", type=int, default=1)
    parser.add_argument("--start", type=int, nargs=2, default=None, metavar=("X", "Y"))
    parser.add_argument("--lidar-range", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-prune", action="store_true", help="switch RCG pruning off")
    parser.add_argument("--no-holes", action="store_true", help="switch coverage-hole tours off")
    parser.add_argument("--no-show", action="store_true")
    parser.add_argument("--memory", action="store_true",
                        help="measure peak memory in a second, identical run (tracemalloc)")
    args = parser.parse_args()

    workspace = load_bmp_map(args.map, cell_size=args.cell_size)
    start = tuple(args.start) if args.start else first_free_cell(workspace)

    def make_algorithm():
        return CStar(seed=args.seed, prune=not args.no_prune, holes=not args.no_holes)

    simulator = Simulator(workspace, start, lidar_range=args.lidar_range)
    robot = Robot(simulator)                       # robot frame: C* starts at (0, 0)
    result, info = run_algorithm(simulator, lambda: make_algorithm().run(robot))

    stats = evaluate(workspace, simulator)
    peak_mb = None
    if args.memory:
        def memory_run():
            sim = Simulator(workspace, start, lidar_range=args.lidar_range)
            make_algorithm().run(Robot(sim))
        peak_mb = measure_peak_memory(memory_run)

    print(f"map {args.map}, start {start}, lidar range {args.lidar_range}, seed {args.seed}, "
          f"pruning {'off' if args.no_prune else 'on'}, holes {'off' if args.no_holes else 'on'}")
    extra = ({"escapes": len(result.escapes), "hole tours": len(result.holes),
              "graph nodes": len(result.rcg.nodes), "safety-net nodes": result.safety_net_nodes}
             if result else {})
    print_report(info, stats, extra=extra, peak_memory_mb=peak_mb, environment=environment())
    if result is None:
        return

    map_name = Path(args.map).stem
    title = (f"C* on {map_name} (lidar {args.lidar_range}): length {stats['path_length']:.2f}, "
             f"turns {stats['turns']}, coverage {stats['coverage_rate'] * 100:.1f}%")
    ax = draw_c_star(workspace, simulator, result, title=title)
    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / f"c_star_{map_name}_lidar{args.lidar_range}.png"
    ax.figure.savefig(out, dpi=150, bbox_inches="tight")
    print(f"  figure saved: {out}")
    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()
