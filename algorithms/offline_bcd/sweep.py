"""Step 2 of offline BCD: cover one region with a boustrophedon zigzag (offline BM).

The robot sweeps the region column by column, using only N/S/E/W one-cell
steps (like BM). In each column it first goes to the NEARER end, then to the
far end, so it ends at the far end and the next column is swept in the
opposite direction (the zigzag). Before stepping into the next column it
slides, inside the current column, to a row that both columns share.
When the next column is taller than the current one, a few cells are visited
twice; this is the usual small overlap of boustrophedon coverage.

A region can be swept in 4 ways: start at its left or right end, and at the
bottom or top of that first column. Each way gives an entry cell, an exit cell
and the list of cells to visit.
"""

from dataclasses import dataclass


@dataclass
class SweepOption:
    start_left: bool
    start_bottom: bool
    cells: list            # cells in visiting order; cells[0] = entry, cells[-1] = exit

    @property
    def entry(self):
        return self.cells[0]

    @property
    def exit(self):
        return self.cells[-1]


def _walk(cells, x, y_from, y_to):
    """Append the cells from (x, y_from) to (x, y_to), one step at a time (y_from excluded)."""
    step = 1 if y_to > y_from else -1
    for y in range(y_from + step, y_to + step, step):
        cells.append((x, y))


def sweep_cells(region, start_left, start_bottom):
    """Cells visited when sweeping `region` in one of its 4 ways."""
    columns = region.columns if start_left else list(reversed(region.columns))
    x, lo, hi = columns[0]
    y = lo if start_bottom else hi
    cells = [(x, y)]
    for k, (x, lo, hi) in enumerate(columns):
        if k > 0:
            cells.append((x, y))                       # step east/west into this column
        # Nearer end first (ties: bottom first), then the far end.
        first, last = (lo, hi) if y - lo <= hi - y else (hi, lo)
        _walk(cells, x, y, first)
        _walk(cells, x, first, last)
        y = last
        if k + 1 < len(columns):
            _, next_lo, next_hi = columns[k + 1]
            shared = min(max(y, max(lo, next_lo)), min(hi, next_hi))   # nearest row both columns have
            _walk(cells, x, y, shared)
            y = shared
    return cells


def sweep_options(region):
    """The 4 ways to sweep a region (fewer if some coincide, e.g. a single cell)."""
    options, seen = [], set()
    for start_left in (True, False):
        for start_bottom in (True, False):
            cells = sweep_cells(region, start_left, start_bottom)
            if tuple(cells) not in seen:
                seen.add(tuple(cells))
                options.append(SweepOption(start_left, start_bottom, cells))
    return options
