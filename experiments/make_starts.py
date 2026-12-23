"""Write starts.csv for every .bmp map in a folder (5 starts per map).

From the project root:
    python -m experiments.make_starts --maps maps/main
    python -m experiments.make_starts --maps maps/main maps/scaling maps/indoor maps/tiny

Output: <folder>/starts.csv with columns map, label, x, y (world frame).
See world/start_positions.py for how the starts are chosen.
"""

import argparse
import csv
from pathlib import Path

from world.start_positions import choose_starts, map_seed
from world.workspace import load_bmp_map


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--maps", nargs="+", required=True, help="folders with .bmp maps")
    parser.add_argument("--n-random", type=int, default=3)
    parser.add_argument("--base-seed", type=int, default=0,
                        help="added to every map's seed; change it to get other random starts")
    args = parser.parse_args()

    for folder in map(Path, args.maps):
        rows = []
        for bmp in sorted(folder.glob("*.bmp")):
            workspace = load_bmp_map(bmp)
            for label, (x, y) in choose_starts(workspace, map_seed(bmp.stem, args.base_seed),
                                               n_random=args.n_random):
                rows.append({"map": bmp.name, "label": label, "x": x, "y": y})
        out = folder / "starts.csv"
        with open(out, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["map", "label", "x", "y"])
            writer.writeheader()
            writer.writerows(rows)
        print(f"{out}: {len(rows)} starts for {len(rows) and len({r['map'] for r in rows})} maps")


if __name__ == "__main__":
    main()
