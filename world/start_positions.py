"""Start positions for the experiments.

A start position is NOT part of a map: an experiment instance is
(map, start). Several starts per map show how much a method's result
depends on where the robot begins.

For every map we use five starts:
    bottom_left  first free cell scanning x, then y (the run scripts' default)
    middle       free cell closest to the map centre (never an obstacle)
    random_1..3  seeded random free cells, all different from the others

All starts lie in the LARGEST connected free region (N/S/E/W steps), so the
robot never starts in a closed pocket it cannot leave.
"""

import random
import zlib
from collections import deque


def largest_free_region(workspace):
    """The biggest set of free cells connected by N/S/E/W steps."""
    unseen = set(workspace.free_cells())
    best = set()
    while unseen:
        first = unseen.pop()
        region = {first}
        queue = deque([first])
        while queue:
            x, y = queue.popleft()
            for n in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
                if n in unseen:
                    unseen.remove(n)
                    region.add(n)
                    queue.append(n)
        if len(region) > len(best):
            best = region
    return best


def map_seed(map_name, base_seed=0):
    """A fixed seed for one map, derived from its file name (same name -> same seed)."""
    return zlib.crc32(map_name.encode("utf-8")) + base_seed


def choose_starts(workspace, seed, n_random=3):
    """[(label, (x, y)), ...]: bottom_left, middle, then n_random random cells.

    Same workspace and seed -> same starts. If the region is too small for
    distinct random starts, fewer random starts are returned.
    """
    region = largest_free_region(workspace)
    if not region:
        raise ValueError("map has no free cell")

    bottom_left = min(region)                                  # smallest x, then smallest y
    cx, cy = (workspace.width - 1) / 2, (workspace.height - 1) / 2
    # Closest to the centre; ties go to the smaller (x, y) so the choice is fixed.
    middle = min(region, key=lambda c: ((c[0] - cx) ** 2 + (c[1] - cy) ** 2, c))

    starts = [("bottom_left", bottom_left)]
    if middle != bottom_left:
        starts.append(("middle", middle))

    used = {cell for _, cell in starts}
    candidates = sorted(region - used)                         # sorted: same order every time
    rng = random.Random(seed)
    picked = rng.sample(candidates, min(n_random, len(candidates)))
    starts += [(f"random_{i + 1}", cell) for i, cell in enumerate(picked)]
    return starts
