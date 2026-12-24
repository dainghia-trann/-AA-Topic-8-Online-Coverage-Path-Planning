"""Tests for world/start_positions.py."""

from world.start_positions import choose_starts, largest_free_region, map_seed
from world.workspace import workspace_from_rows

ROOM = ["......",
        ".####.",
        ".#..#.",
        ".####.",
        "......"]   # the 2 cells inside the box are a closed pocket


def test_largest_region_skips_closed_pocket():
    ws = workspace_from_rows(ROOM)
    region = largest_free_region(ws)
    assert (2, 2) not in region and (3, 2) not in region
    assert len(region) == len(ws.free_cells()) - 2


def test_five_distinct_starts_in_the_largest_region():
    ws = workspace_from_rows(ROOM)
    starts = choose_starts(ws, seed=1)
    labels = [label for label, _ in starts]
    cells = [cell for _, cell in starts]
    assert labels == ["bottom_left", "middle", "random_1", "random_2", "random_3"]
    assert len(set(cells)) == 5
    region = largest_free_region(ws)
    assert all(cell in region for cell in cells)


def test_bottom_left_and_middle():
    ws = workspace_from_rows(["#....",
                              ".....",
                              "....."])
    starts = dict(choose_starts(ws, seed=0))
    assert starts["bottom_left"] == (0, 0)
    assert starts["middle"] == (2, 1)                      # exact centre of a 5 x 3 map


def test_middle_avoids_obstacle_at_centre():
    ws = workspace_from_rows(["...",
                              ".#.",
                              "..."])
    middle = dict(choose_starts(ws, seed=0))["middle"]
    assert middle != (1, 1) and ws.is_free(middle)


def test_same_seed_same_starts():
    ws = workspace_from_rows(ROOM)
    assert choose_starts(ws, seed=7) == choose_starts(ws, seed=7)
    assert map_seed("random_40x40_r20_s0") == map_seed("random_40x40_r20_s0")


def test_tiny_region_gives_fewer_random_starts():
    ws = workspace_from_rows(["..#",
                              "###"])
    starts = choose_starts(ws, seed=0)
    assert [c for _, c in starts] == [(0, 1), (1, 1)]     # only two free cells
