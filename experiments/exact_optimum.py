"""E7: exact optimal coverage length for every instance of a small map set.

From the project root:
    python -m experiments.exact_optimum                       # maps/tiny -> results/E7/optimum.csv

Writes one row per (map, start): optimal length, number of reachable cells,
the lower bound N - 1 and the solve time. The analysis compares each method's
path length with this optimum (optimality gap).
"""

import argparse
import csv
import os
import time
from pathlib import Path

from algorithms.offline_optimal import optimal_coverage_length
from experiments.batch import read_starts
from evaluation.metrics import reachable_free_cells
from world.workspace import load_bmp_map


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--maps", default="maps/tiny")
    parser.add_argument("--out", default=str(Path(os.environ.get("OCPP_RESULTS", "results")) / "E7" / "optimum.csv"))
    args = parser.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for map_name, starts in sorted(read_starts(args.maps).items()):
        ws = load_bmp_map(Path(args.maps) / map_name)
        for label, x, y in starts:
            t = time.perf_counter()
            length, _ = optimal_coverage_length(ws, (x, y))
            n = len(reachable_free_cells(ws, (x, y)))
            rows.append({"map": map_name, "start_label": label, "start_x": x, "start_y": y,
                         "reachable_cells": n, "lower_bound": n - 1,
                         "optimal_length": round(length, 6), "solve_time_s": round(time.perf_counter() - t, 3)})
            print(f"{map_name} {label}: optimum {length:.3f} (N - 1 = {n - 1})", flush=True)
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
