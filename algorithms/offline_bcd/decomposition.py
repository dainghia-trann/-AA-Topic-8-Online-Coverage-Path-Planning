"""Step 1 of offline BCD: cut the free space into regions (Choset 2000, on a grid).

Terminology: a "cell" is one grid square; a "region" is a group of cells that
one boustrophedon zigzag can cover (BCD papers call regions "cells").

Column sweep, left to right:
  - In each column x, a SEGMENT is a maximal vertical run of free cells,
    e.g. column 5 may have the segments y = 0..7 and y = 12..20.
  - Two segments in neighbouring columns are LINKED if they share at least
    one row (the robot can step east/west between them).
  - A segment CONTINUES the region of the segment on its left only if the link
    is one-to-one: it touches exactly one segment on the left and that segment
    touches only it. Otherwise a NEW region starts. This happens at the
    critical points of BCD: an obstacle splits a segment (split), two segments
    join (merge), or a segment appears with no link (new area).
Every free cell (of the given free set) ends up in exactly one region.
Complexity: O(W * H), each cell is looked at once.
"""

from dataclasses import dataclass, field


@dataclass
class Region:
    """Consecutive columns; columns[i] = (x, y_low, y_high), x increasing by 1."""
    index: int
    columns: list = field(default_factory=list)

    def cells(self):
        return [(x, y) for x, lo, hi in self.columns for y in range(lo, hi + 1)]

    def size(self):
        return sum(hi - lo + 1 for _, lo, hi in self.columns)


def column_segments(is_free, x, height):
    """Maximal vertical runs of free cells in column x, as (y_low, y_high), bottom to top."""
    segments, y = [], 0
    while y < height:
        if is_free((x, y)):
            start = y
            while y + 1 < height and is_free((x, y + 1)):
                y += 1
            segments.append((start, y))
        y += 1
    return segments


def overlaps(a, b):
    """True if the y-ranges a = (lo, hi) and b = (lo, hi) share at least one row."""
    return max(a[0], b[0]) <= min(a[1], b[1])


def decompose(width, height, is_free):
    """Regions of the free cells; is_free(cell) decides which cells take part.

    Pass only the cells the robot can reach (e.g. `lambda c: c in reachable`),
    so no region lies in a pocket the robot cannot enter.
    """
    regions = []
    previous = []              # [(segment, region index)] of column x - 1
    for x in range(width):
        current = column_segments(is_free, x, height)
        # Links between this column's segments and the previous column's segments.
        left_of = [[j for j, (p, _) in enumerate(previous) if overlaps(s, p)] for s in current]
        right_of = [[i for i, s in enumerate(current) if overlaps(s, p)] for p, _ in previous]

        assigned = []
        for i, segment in enumerate(current):
            links = left_of[i]
            if len(links) == 1 and len(right_of[links[0]]) == 1:
                index = previous[links[0]][1]          # one-to-one: the region continues
            else:
                index = len(regions)                   # split, merge or new area: new region
                regions.append(Region(index))
            regions[index].columns.append((x, segment[0], segment[1]))
            assigned.append((segment, index))
        previous = assigned
    return regions
