"""Make the comb maps for E8 (see world/adversarial_maps.py), then their starts.

From the project root:
    python -m experiments.make_adversarial_maps
    python -m experiments.make_starts --maps maps/adversarial
"""

import argparse
from pathlib import Path

from world.adversarial_maps import comb_map
from world.workspace import save_bmp


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--teeth", type=int, nargs="+", default=[4, 8, 16, 32])
    parser.add_argument("--tooth-length", type=int, default=8)
    parser.add_argument("--tooth-width", type=int, default=3,
                        help="1-cell teeth force the same path for every method; 3 lets methods differ")
    parser.add_argument("--wall", type=int, default=2)
    parser.add_argument("--spine-width", type=int, default=3)
    parser.add_argument("--out", default="maps/adversarial")
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for orientation in ("vertical", "horizontal"):
        for teeth in args.teeth:
            ws = comb_map(teeth, tooth_length=args.tooth_length, tooth_width=args.tooth_width,
                          wall=args.wall, spine_width=args.spine_width, orientation=orientation)
            path = out / f"comb_{orientation}_t{teeth:02d}_l{args.tooth_length}_w{args.tooth_width}.bmp"
            save_bmp(ws, path)
            print(f"{path}  {ws.width} x {ws.height} cells, {len(ws.free_cells())} free")


if __name__ == "__main__":
    main()
