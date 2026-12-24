import json

from world.houseexpo import load_houseexpo_map
from world.workspace import FREE, OBSTACLE, load_bmp_map, save_bmp

L_SHAPE = [[0, 0], [2, 0], [2, 1], [1, 1], [1, 2], [0, 2]]     # 2 x 2 m, top-right missing


def write_house(tmp_path, verts):
    path = tmp_path / "house.json"
    path.write_text(json.dumps({"id": "test", "verts": verts}))
    return path


def test_square_room_is_all_free(tmp_path):
    path = write_house(tmp_path, [[0, 0], [3.5, 0], [3.5, 1.75], [0, 1.75]])
    ws = load_houseexpo_map(path, meters_per_cell=0.35)
    assert (ws.width, ws.height) == (10, 5)
    assert (ws.grid == FREE).all()


def test_meters_per_cell_changes_size(tmp_path):
    path = write_house(tmp_path, [[0, 0], [3.5, 0], [3.5, 1.75], [0, 1.75]])
    ws = load_houseexpo_map(path, meters_per_cell=0.7)
    assert (ws.width, ws.height) == (5, 3)


def test_l_shape_missing_corner_is_obstacle(tmp_path):
    ws = load_houseexpo_map(write_house(tmp_path, L_SHAPE), meters_per_cell=1.0)
    assert ws.grid[1, 1] == OBSTACLE                          # top-right (y up)
    assert ws.grid[0, 0] == ws.grid[1, 0] == ws.grid[0, 1] == FREE


def test_save_bmp_then_load_gives_same_grid(tmp_path):
    ws = load_houseexpo_map(write_house(tmp_path, L_SHAPE), meters_per_cell=1.0)
    bmp = tmp_path / "map.bmp"
    save_bmp(ws, bmp)
    assert (load_bmp_map(bmp).grid == ws.grid).all()