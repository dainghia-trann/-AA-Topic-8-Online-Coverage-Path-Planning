"""Progressive sampling (paper Section III-B, Defs. III.2-III.4) on a grid.

Laps are the grid columns, spaced w = 1 cell apart: the robot covers the cell
its centre passes through, so r_c = 0.5 cell and w <= 2 r_c gives w = 1.
With w = 1 every free cell of a lap is a sample (spacing delta * w = 1 cell).

Sampling front: the newly seen free cells that were never sampled before.
Only FRONTIER samples become graph nodes; samples in open space are dropped,
because the robot drives straight through them along a lap anyway.
"""


def frontier_samples(new_free_cells, known_map, sampled):
    """Sample the sampling front; return the frontier samples (the new node candidates).

    sampled: set of cells sampled so far; updated in place.
    """
    front = [cell for cell in new_free_cells if cell not in sampled]
    sampled.update(front)
    return [cell for cell in front if known_map.is_frontier(cell)]
