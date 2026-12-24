from algorithms.epsilon_star.maps import EXPLORED, FORBIDDEN, OBSTACLE, Maps


def test_initial_potentials_follow_B():
    m = Maps(8, 8)
    assert m.potential0((0, 3)) == 8
    assert m.potential0((7, 0)) == 1
    assert m.potential(1, m.coarse_index(1, (0, 0))) == 7.5
    assert m.potential(2, m.coarse_index(2, (0, 0))) == 6.5


def test_explored_cell_is_zero_and_coarse_potential_drops():
    m = Maps(8, 8)
    m.mark_explored((0, 0))
    assert m.label_at((0, 0)) == EXPLORED
    assert m.potential0((0, 0)) == 0
    assert m.potential(1, m.coarse_index(1, (0, 0))) == 0.75 * 7.5


def test_obstacle_is_minus_one():
    m = Maps(8, 8)
    m.add_obstacles([(3, 3)], (0, 0))
    assert m.potential0((3, 3)) == -1


def test_forbidden_buffer():
    m = Maps(8, 8, forbidden_radius=1)
    m.add_obstacles([(3, 3)], (0, 0))
    assert m.label_at((4, 4)) == FORBIDDEN
    assert m.potential0((4, 4)) == -1


def test_flood_fill_closes_enclosed_unexplored_cells():
    m = Maps(8, 8)
    ring = [(x, y) for x in range(3, 6) for y in range(3, 6) if (x, y) != (4, 4)]
    m.add_obstacles(ring, (0, 0))
    assert m.label_at((4, 4)) == OBSTACLE


def test_outside_the_map_counts_as_obstacle():
    assert Maps(4, 4).is_obstacle((-1, 0))
