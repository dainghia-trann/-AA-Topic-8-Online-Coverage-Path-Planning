"""Run the offline reference (BCD + greedy order) on a map, print the metrics and draw it.

From the project root:
    python -m experiments.run_offline_bcd
    python -m experiments.run_offline_bcd --map maps/test.bmp --start 1 1
    python -m experiments.run_offline_bcd --memory   # also measure peak memory (extra run)

Offline: the method reads the true map. See algorithms/offline_bcd/offline_bcd.py.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt

from algorithms.offline_bcd.offline_bcd import OfflineBCD
from evaluation.metrics import evaluate, reachable_free_cells
from evaluation.run_info import environment, measure_peak_memory, run_algorithm
from experiments.common import first_free_cell, print_report
from robot.robot import Robot
from visualization import draw_offline_bcd
from world.simulator import Simulator
from world.workspace import load_bmp_map

RESULTS = Path(__file__).parent / "results"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--map", default="maps/test.bmp")
    parser.add_argument("--cell-size", type=int, default=1)
    parser.add_argument("--start", type=int, nargs=2, default=None, metavar=("X", "Y"))
    parser.add_argument("--no-show", action="store_true")
    parser.add_argument("--memory", action="store_true",
                        help="measure peak memory in a second, identical run (tracemalloc)")
    args = parser.parse_args()

    workspace = load_bmp_map(args.map, cell_size=args.cell_size)
    start = tuple(args.start) if args.start else first_free_cell(workspace)

    simulator = Simulator(workspace, start)
    robot = Robot(simulator, start=start)              # world frame: the method knows the map
    result, info = run_algorithm(simulator, lambda: OfflineBCD(workspace).run(robot))

    stats = evaluate(workspace, simulator)
    peak_mb = None
    if args.memory:
        def memory_run():
            sim = Simulator(workspace, start)
            OfflineBCD(workspace).run(Robot(sim, start=start))
        peak_mb = measure_peak_memory(memory_run)

    lower_bound = len(reachable_free_cells(workspace, start)) - 1
    print(f"map {args.map}, start {start}, offline BCD")
    extra = {"regions": len(result.regions) if result else "-",
             "lower bound N-1": f"{lower_bound} cells"}
    print_report(info, stats, extra=extra, peak_memory_mb=peak_mb, environment=environment())
    if result is None:
        return

    map_name = Path(args.map).stem
    title = (f"Offline BCD on {map_name}: {len(result.regions)} regions, "
             f"length {stats['path_length']:.2f}, coverage {stats['coverage_rate'] * 100:.1f}%")
    ax = draw_offline_bcd(workspace, simulator, result, title=title)
    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / f"offline_bcd_{map_name}.png"
    ax.figure.savefig(out, dpi=150, bbox_inches="tight")
    print(f"  figure saved: {out}")
    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()
