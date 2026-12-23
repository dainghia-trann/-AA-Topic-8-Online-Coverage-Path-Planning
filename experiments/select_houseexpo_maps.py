"""Pick N HouseExpo houses and convert them to grid maps (0.35 m per cell by default).

From the project root:
    python -m experiments.select_houseexpo_maps --json-dir ..\\HouseExpo\\HouseExpo\\json

How houses are picked (reproducible):
  1. All house ids are sorted, then shuffled with a fixed seed (--seed).
  2. Going through that order, a house is kept if
       - its longer side is between --min-side and --max-side cells, and
       - after conversion its free cells form ONE connected region
         (N/S/E/W steps), so every free cell can be covered.
  3. Stop after --count houses.
The chosen ids are written to <out>/ids.txt so the set can be rebuilt with
make_houseexpo_maps.py.
"""

import argparse
import json
import math
import random
from pathlib import Path

import numpy as np

from world.houseexpo import load_houseexpo_map
from world.random_maps import is_connected
from world.workspace import save_bmp


def house_side_cells(json_path, meters_per_cell):
    """Longer side of the house's bounding box, in cells (cheap: no rasterising)."""
    with open(json_path, "r", encoding="utf-8") as f:
        verts = np.array(json.load(f)["verts"], dtype=float)
    size = verts.max(axis=0) - verts.min(axis=0)
    return math.ceil(size.max() / meters_per_cell)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--json-dir", required=True, help="folder with <id>.json files")
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--meters-per-cell", type=float, default=0.35)
    parser.add_argument("--min-side", type=int, default=30, help="smallest longer side, in cells")
    parser.add_argument("--max-side", type=int, default=80, help="largest longer side, in cells")
    parser.add_argument("--seed", type=int, default=3000)
    parser.add_argument("--out", default="maps/indoor")
    args = parser.parse_args()

    json_dir, out_dir = Path(args.json_dir), Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    ids = sorted(p.stem for p in json_dir.glob("*.json"))
    random.Random(args.seed).shuffle(ids)
    scale = f"{args.meters_per_cell:.2f}".replace(".", "")      # 0.35 -> "035"

    chosen, checked, too_small_or_big, disconnected = [], 0, 0, 0
    for map_id in ids:
        if len(chosen) == args.count:
            break
        checked += 1
        path = json_dir / f"{map_id}.json"
        side = house_side_cells(path, args.meters_per_cell)
        if not args.min_side <= side <= args.max_side:
            too_small_or_big += 1
            continue
        workspace = load_houseexpo_map(path, meters_per_cell=args.meters_per_cell)
        if not is_connected(workspace.grid):
            disconnected += 1          # e.g. a door narrower than one cell splits the house
            continue
        save_bmp(workspace, out_dir / f"{map_id[:8]}_{scale}.bmp")
        chosen.append(map_id)
        print(f"{len(chosen):3d}  {map_id[:8]}  {workspace.width} x {workspace.height} cells, "
              f"{len(workspace.free_cells())} free")

    (out_dir / "ids.txt").write_text("\n".join(chosen) + "\n")
    print(f"kept {len(chosen)} of {checked} checked houses "
          f"({too_small_or_big} outside the size range, {disconnected} not connected)")


if __name__ == "__main__":
    main()
