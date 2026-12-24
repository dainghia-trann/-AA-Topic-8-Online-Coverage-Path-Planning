import numpy as np

from world.random_maps import is_connected, random_map
from world.workspace import FREE, OBSTACLE


def test_same_seed_gives_same_map():
    a = random_map(20, 20, seed=7)
    b = random_map(20, 20, seed=7)
    assert (a.grid == b.grid).all()


def test_different_seed_gives_different_map():
    a = random_map(20, 20, seed=1)
    b = random_map(20, 20, seed=2)
    assert not (a.grid == b.grid).all()


def test_size_and_obstacle_ratio():
    ws = random_map(40, 40, seed=0, obstacle_ratio=0.2, max_size=8)
    assert (ws.width, ws.height) == (40, 40)
    ratio = (ws.grid == OBSTACLE).mean()
    assert 0.2 <= ratio < 0.3


def test_free_space_stays_connected():
    for seed in range(5):
        assert is_connected(random_map(20, 20, seed=seed, obstacle_ratio=0.3).grid)


def test_is_connected_detects_a_wall():
    grid = np.full((3, 3), FREE, dtype=np.uint8)
    grid[1, :] = OBSTACLE                # vertical wall splits left and right
    assert not is_connected(grid)