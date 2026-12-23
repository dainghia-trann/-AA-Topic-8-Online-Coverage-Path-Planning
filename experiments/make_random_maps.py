"""Make seeded random .bmp maps (1 pixel = 1 cell).

From the project root:
    python -m experiments.make_random_maps
    python -m experiments.make_random_maps --sizes 20 40 --seeds 0 1 2 3 4 --ratio 0.2
"""

import argparse
from pathlib import Path

from world.random_maps import random_map
from world.workspace import save_bmp


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes", type=int, nargs="+", default=[20, 40])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--ratio", type=float, default=0.2, help="share of obstacle cells")
    parser.add_argument("--max-size", type=int, default=None,
                        help="largest rectangle side (default: size // 5)")
    parser.add_argument("--out", default="maps/random")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    for size in args.sizes:
        max_size = args.max_size or max(1, size // 5)
        for seed in args.seeds:
            ws = random_map(size, size, seed, obstacle_ratio=args.ratio, max_size=max_size)
            out = out_dir / f"random_{size}x{size}_r{int(args.ratio * 100):02d}_s{seed}.bmp"
            save_bmp(ws, out)
            ratio = 1 - len(ws.free_cells()) / (size * size)
            print(f"{out}  obstacles {ratio * 100:.1f}%")


if __name__ == "__main__":
    main()