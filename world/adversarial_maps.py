"""Adversarial "comb" maps for the competitive-ratio experiment (E8).

A comb is a corridor (the spine) with many dead-end teeth branching off it.
Online methods cannot see which teeth exist until they get close, so they
tend to sweep into the spine, discover teeth late and backtrack a lot; the
offline reference plans one tour. Growing the number of teeth shows how the
online / offline length ratio develops with map size.

    orientation="vertical":   spine along the bottom, teeth going up (north)
    orientation="horizontal": spine along the left, teeth going right (east)
Teeth are `tooth_width` cells wide, `tooth_length` cells long and separated
by walls `wall` cells thick. Everything outside the comb is obstacle.
"""

import numpy as np

from world.workspace import FREE, OBSTACLE, Workspace


def comb_map(teeth, tooth_length=8, tooth_width=1, wall=1, spine_width=1, orientation="vertical"):
    span = teeth * tooth_width + (teeth - 1) * wall          # length of the spine
    width, height = span + 2, spine_width + tooth_length + 2  # +2: outer wall all round
    grid = np.full((width, height), OBSTACLE, dtype=np.uint8)
    grid[1:1 + span, 1:1 + spine_width] = FREE                # spine
    for t in range(teeth):
        x0 = 1 + t * (tooth_width + wall)
        grid[x0:x0 + tooth_width, 1 + spine_width:1 + spine_width + tooth_length] = FREE
    if orientation == "horizontal":
        grid = grid.T.copy()                                  # spine on the left, teeth to the east
    elif orientation != "vertical":
        raise ValueError("orientation must be 'vertical' or 'horizontal'")
    return Workspace(grid)
