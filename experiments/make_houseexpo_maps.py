"""Convert HouseExpo JSON floor plans into .bmp grid maps (1 pixel = 1 cell).

From the project root:
    python -m experiments.make_houseexpo_maps --json-dir ..\\HouseExpo\\HouseExpo\\json --ids ..\\HouseExpo\\HouseExpo\\map_id_10.txt
    python -m experiments.make_houseexpo_maps --json-dir ... --ids ... --meters-per-cell 0.7
"""

import argparse
from pathlib import Path

from world.houseexpo import load_houseexpo_map
from world.workspace import save_bmp


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--json-dir", required=True, help="folder with <id>.json files")
    parser.add_argument("--ids", required=True, help="text file with one map id per line")
    parser.add_argument("--meters-per-cell", type=float, default=0.35)
    parser.add_argument("--free-fraction", type=float, default=1.0)
    parser.add_argument("--out", default="maps/houseexpo")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    ids = Path(args.ids).read_text().split()
    scale = f"{args.meters_per_cell:.2f}".replace(".", "")    # 0.35 -> "035"

    for map_id in ids:
        workspace = load_houseexpo_map(Path(args.json_dir) / f"{map_id}.json",
                                       meters_per_cell=args.meters_per_cell,
                                       free_fraction=args.free_fraction)
        out = out_dir / f"{map_id[:8]}_{scale}.bmp"
        save_bmp(workspace, out)
        print(f"{out}  {workspace.width} x {workspace.height} cells, "
              f"{len(workspace.free_cells())} free")


if __name__ == "__main__":
    main()