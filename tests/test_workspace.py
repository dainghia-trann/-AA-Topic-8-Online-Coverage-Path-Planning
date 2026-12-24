import numpy as np
from PIL import Image

from world.workspace import OBSTACLE, FREE, load_bmp_map, workspace_from_rows


def test_rows_first_row_is_top():
    ws = workspace_from_rows(["#..",
                              "..."])
    assert ws.width == 3 and ws.height == 2
    assert ws.grid[0, 1] == OBSTACLE      # top-left
    assert ws.grid[0, 0] == FREE          # bottom-left


def test_outside_map_is_obstacle():
    ws = workspace_from_rows(["..", ".."])
    assert ws.is_obstacle((-1, 0))
    assert ws.is_obstacle((0, 2))
    assert ws.is_free((1, 1))


def test_load_bmp_flips_rows(tmp_path):
    pixels = np.full((2, 3), 255, dtype=np.uint8)
    pixels[0, 2] = 0                      # image row 0 (top), column 2 is black
    path = tmp_path / "m.bmp"
    Image.fromarray(pixels).save(path)
    ws = load_bmp_map(path)
    assert (ws.width, ws.height) == (3, 2)
    assert ws.is_obstacle((2, 1))         # top-right in (x, y) with y up
    assert ws.is_free((2, 0))


def test_load_bmp_cell_size(tmp_path):
    pixels = np.full((4, 4), 255, dtype=np.uint8)
    pixels[3, 0] = 0                      # one dark pixel in the bottom-left 2x2 block
    path = tmp_path / "m.bmp"
    Image.fromarray(pixels).save(path)
    ws = load_bmp_map(path, cell_size=2)
    assert (ws.width, ws.height) == (2, 2)
    assert ws.is_obstacle((0, 0))
    assert ws.free_cells() == [(0, 1), (1, 0), (1, 1)]


def test_test_map_loads():
    ws = load_bmp_map("maps/test.bmp")
    assert (ws.width, ws.height) == (30, 30)
    assert ws.is_obstacle((0, 0))         # outer wall
    assert ws.is_free((1, 1))
