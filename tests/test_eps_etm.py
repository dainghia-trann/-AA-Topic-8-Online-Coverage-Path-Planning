import random

from algorithms.epsilon_star.etm import CP0, ETM, FN, ST, InputVec, cp
from algorithms.epsilon_star.maps import Maps


def make_etm(width=8, height=8):
    maps = Maps(width, height)
    return maps, ETM(maps, 3, random.Random(0))


def test_st_goes_to_cp0_and_covers_the_start():
    maps, etm = make_etm()
    q, op = etm.delta(InputVec((0, 0)), ST, [])
    assert (q, op.cd) == (CP0, "id")
    assert maps.label_at((0, 0)) == "E"


def test_cp0_moves_to_the_best_cell():
    _, etm = make_etm()
    etm.delta(InputVec((0, 0)), ST, [])
    q, op = etm.delta(InputVec((0, 0)), CP0, [])
    assert (q, op.cd) == (CP0, "mv")
    assert (0, 1) in op.wp


def test_local_extremum_climbs_until_a_waypoint_is_found():
    maps, etm = make_etm()
    for x in range(4):
        for y in range(8):
            maps.mark_explored((x, y))
    q, op = etm.delta(InputVec((0, 0)), CP0, [])
    assert (q, op.cd) == (cp(1), "id")
    q, op = etm.delta(InputVec((0, 0)), q, [])
    assert (q, op.cd) == (cp(2), "id")
    q, op = etm.delta(InputVec((0, 0)), q, [])
    assert (q, op.cd) == (CP0, "mv")
    assert op.wp[0][0] >= 4


def test_everything_covered_ends_in_fn():
    maps, etm = make_etm(4, 4)
    for x in range(4):
        for y in range(4):
            maps.mark_explored((x, y))
    q, op = etm.delta(InputVec((0, 0)), CP0, [])
    while q != FN:
        q, op = etm.delta(InputVec((0, 0)), q, [])
    assert op.cd == "sp"
