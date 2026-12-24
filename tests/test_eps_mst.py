from algorithms.epsilon_star.mst import build_levels, split_range, touching


def test_split_even_odd_and_too_small():
    assert split_range(0, 8) == [(0, 4), (4, 8)]
    assert split_range(0, 5) == [(0, 3), (3, 5)]
    assert split_range(0, 3) == [(0, 3)]


def test_8x8_has_two_coarse_levels():
    levels = build_levels(8, 8)
    assert len(levels) - 1 == 2
    assert len(levels[2]) == 4
    assert len(levels[1]) == 16
    assert all((x1 - x0, y1 - y0) == (2, 2) for (x0, x1), (y0, y1) in levels[1])


def test_every_level_covers_the_map_exactly():
    for level in build_levels(30, 17)[1:]:
        assert sum((x1 - x0) * (y1 - y0) for (x0, x1), (y0, y1) in level) == 30 * 17


def test_small_map_has_no_coarse_level():
    assert build_levels(3, 3) == [None]


def test_touching():
    a = ((0, 4), (0, 4))
    assert touching(a, ((4, 8), (4, 8)))
    assert not touching(a, ((5, 8), (0, 4)))
