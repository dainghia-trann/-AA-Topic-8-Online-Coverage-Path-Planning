"""Turn HouseExpo floor plans (JSON, in meters) into grid Workspaces.

Inside the house outline is free, outside is an obstacle.
Same grid convention as workspace.py: grid[x, y], y up, (0, 0) bottom-left.
"""

import json
import math

import numpy as np
from PIL import Image, ImageDraw

from world.workspace import FREE, OBSTACLE, Workspace


def load_houseexpo_map(json_path, meters_per_cell=0.35, free_fraction=1.0,
                       shift=(0.0, 0.0), samples_per_cell=10):
    """Build a Workspace from one HouseExpo JSON file.

    meters_per_cell:  real size of one cell (robot diameter, default 0.35 m).
    free_fraction:    a cell is free if at least this share of it is inside
                      the house (1.0 = the whole cell must be inside).
    shift:            move the grid lines by (dx, dy) cells, e.g. (0.5, 0.5).
    samples_per_cell: each cell is checked with samples x samples points.
    """
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    verts = np.array(data["verts"], dtype=float)            # (N, 2), meters

    # Move the house so its lower-left corner is at (0, 0), then apply the shift.
    origin = verts.min(axis=0) - np.array(shift) * meters_per_cell
    verts = verts - origin

    width = math.ceil(verts[:, 0].max() / meters_per_cell)
    height = math.ceil(verts[:, 1].max() / meters_per_cell)

    # Draw the filled outline on a fine image: 1 pixel = 1 sample point.
    s = samples_per_cell
    pixel_size = meters_per_cell / s
    image = Image.new("L", (width * s, height * s), 0)
    points = [tuple(p) for p in verts / pixel_size]
    ImageDraw.Draw(image).polygon(points, fill=1)
    inside = np.array(image, dtype=float)                    # inside[y, x], row 0 = y 0

    # Share of each cell that lies inside the house.
    share = inside.reshape(height, s, width, s).mean(axis=(1, 3))
    free = share >= free_fraction - 1e-9

    grid = np.where(free, FREE, OBSTACLE).astype(np.uint8)  # grid[y, x]
    return Workspace(grid.T)                                 # -> grid[x, y]