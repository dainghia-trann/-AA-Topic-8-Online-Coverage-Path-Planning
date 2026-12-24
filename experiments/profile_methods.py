"""E5: profile each method on one map and save its most expensive functions.

From the project root:
    python -m experiments.profile_methods
    python -m experiments.profile_methods --map maps/main/random_40x40_r20_s34.bmp --lidar-range 3

Output: results/E5/profile_<method>.txt (cProfile listing, sorted by cumulative
time) and results/E5/profile_summary.csv (top functions of the project's own
code with their share of the total run time).
"""

import argparse
import cProfile
import csv
import io
import pstats
from pathlib import Path

from experiments.methods import MAIN_METHODS, build
from world.simulator import Simulator
from world.workspace import load_bmp_map


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--map", default="maps/main/random_40x40_r20_s34.bmp")
    parser.add_argument("--lidar-range", type=int, default=3)
    parser.add_argument("--methods", nargs="+", default=MAIN_METHODS)
    parser.add_argument("--top", type=int, default=12)
    parser.add_argument("--out", default="results/E5")
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    workspace = load_bmp_map(args.map)
    start = min(workspace.free_cells())
    summary = []
    for method in args.methods:
        simulator = Simulator(workspace, start, lidar_range=args.lidar_range)
        run = build(method, workspace, simulator, start, seed=0)
        profiler = cProfile.Profile()
        profiler.enable()
        run()
        profiler.disable()

        text = io.StringIO()
        stats = pstats.Stats(profiler, stream=text).sort_stats("cumulative")
        stats.print_stats(40)
        (out / f"profile_{method}.txt").write_text(text.getvalue())

        total = stats.total_tt
        own = [(key, value) for key, value in stats.stats.items()
               if "OCCP_Grid" in key[0] or not key[0].startswith(("<", "~"))]
        own.sort(key=lambda kv: kv[1][3], reverse=True)          # cumulative time
        for (file, line, func), (cc, nc, tt, ct, _) in own[:args.top]:
            summary.append({"method": method, "function": f"{Path(file).parent.name}/{Path(file).name}:{func}",
                            "calls": nc, "cumulative_s": round(ct, 4), "share_of_total": round(ct / total, 4)})
        print(f"{method}: {total:.2f} s total, profile saved")
    with open(out / "profile_summary.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)


if __name__ == "__main__":
    main()
