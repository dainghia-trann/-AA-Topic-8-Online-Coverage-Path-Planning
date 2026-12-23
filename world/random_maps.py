"""Seeded random grid maps: rectangular obstacles in a W x H room.

Same seed + same settings -> exactly the same map, so experiments can be repeated.
"""

from collections import deque

import numpy as np

from world.workspace import FREE, OBSTACLE, Workspace


def is_connected(grid):
    """True if every free cell can reach every other with N/S/E/W steps."""
    free = list(zip(*np.nonzero(grid == FREE)))
    if not free:
        return False
    width, height = grid.shape
    seen = {free[0]}
    queue = deque([free[0]])
    while queue:
        x, y = queue.popleft()
        for nx, ny in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
            if (0 <= nx < width and 0 <= ny < height
                    and grid[nx, ny] == FREE and (nx, ny) not in seen):
                seen.add((nx, ny))
                queue.append((nx, ny))
    return len(seen) == len(free)


def random_map(width, height, seed, obstacle_ratio=0.2, max_size=4, max_tries=10000):
    """Place random rectangles until about obstacle_ratio of the cells are obstacles.

    A rectangle is skipped if it would cut the free space into separate parts,
    so every free cell stays reachable.
    """
    rng = np.random.default_rng([seed, width, height])   # size is part of the seed
    grid = np.full((width, height), FREE, dtype=np.uint8)
    target = obstacle_ratio * width * height

    for _ in range(max_tries):
        if (grid == OBSTACLE).sum() >= target:
            break
        w = int(rng.integers(1, max_size + 1))
        h = int(rng.integers(1, max_size + 1))
        x = int(rng.integers(0, width - w + 1))
        y = int(rng.integers(0, height - h + 1))

        trial = grid.copy()
        trial[x:x + w, y:y + h] = OBSTACLE
        if is_connected(trial):
            grid = trial
    return Workspace(grid)