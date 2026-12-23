"""Ground-truth grid map. The robot and the algorithms never read it directly.

grid[x, y] holds FREE = 0 or OBSTACLE = 1.
x grows to the east, y grows to the north, (0, 0) is the bottom-left cell.
Everything outside the map counts as an obstacle.
"""

import numpy as np
from PIL import Image

FREE = 0
OBSTACLE = 1

class Workspace:
    def __init__(self, grid):
        self.grid = np.asarray(grid, dtype=np.uint8)
        self.width, self.height = self.grid.shape

    def in_bounds(self, cell):
        x, y = cell
        return 0 <= x < self.width and 0 <= y < self.height

    def is_obstacle(self, cell):
        return not self.in_bounds(cell) or self.grid[cell[0], cell[1]] == OBSTACLE

    def is_free(self, cell):
        return not self.is_obstacle(cell)

    def free_cells(self):
        return [(x, y) for x in range(self.width) for y in range(self.height)
                if self.grid[x, y] == FREE]


def load_bmp_map(path, cell_size=1, threshold=128):
    """Load a black-and-white image (black = obstacle) as a Workspace.

    cell_size: pixels per cell side. A cell is an obstacle if ANY of its
    pixels is dark. The image size must be a multiple of cell_size.
    """
    pixels = np.array(Image.open(path).convert("L"))     # pixels[row, column], row 0 = top
    height_px, width_px = pixels.shape
    if width_px % cell_size or height_px % cell_size:
        raise ValueError(f"image size {width_px} x {height_px} is not a multiple of cell_size {cell_size}")

    dark = pixels < threshold      # True = obstacle pixel
    dark = dark[::-1, :]           # flip rows: row 0 is now the BOTTOM of the image
    dark = dark.T                  # now dark[x, y]

    width, height = width_px // cell_size, height_px // cell_size
    blocks = dark.reshape(width, cell_size, height, cell_size)
    grid = blocks.any(axis=(1, 3)).astype(np.uint8)
    return Workspace(grid)


def workspace_from_rows(rows):
    """Build a Workspace from text rows ('#' or '1' = obstacle). The FIRST row is the TOP.

    Handy for tests, e.g. workspace_from_rows(["#..", "..."]).
    """
    height, width = len(rows), len(rows[0])
    grid = np.zeros((width, height), dtype=np.uint8)
    for row_index, row in enumerate(rows):
        y = height - 1 - row_index
        for x, ch in enumerate(row):
            grid[x, y] = OBSTACLE if ch in "#1" else FREE
    return Workspace(grid)


def save_bmp(workspace, path):
    """Save 1 pixel per cell, black = obstacle, so load_bmp_map(path) reads it back."""
    pixels = np.where(workspace.grid == OBSTACLE, 0, 255).astype(np.uint8)  # [x, y]
    pixels = pixels.T[::-1, :]               # -> [row, column] with row 0 = top
    Image.fromarray(pixels).save(path)