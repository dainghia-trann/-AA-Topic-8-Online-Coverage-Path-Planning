"""Goal selection (Alg. 1), state update (Alg. 2) and link nodes (Section III-D)."""

from algorithms.c_star.rcg import CLOSED


def select_goal(rcg, current, rng):
    """First OPEN neighbour in the order: left lap, up, down, right lap (Alg. 1).

    Several Open neighbours on a side lap: one is chosen at random (as in the
    paper), with the algorithm's seeded generator so runs are reproducible.
    Returns None at a dead end (Def. III.12: no Open neighbour).
    The left-first order makes the robot finish leftover laps on its left
    before moving right, giving lap-by-lap back-and-forth coverage.
    """
    left = [c for c in rcg.left(current) if rcg.is_open(c)]
    if left:
        return rng.choice(left)
    for cell in (rcg.up(current), rcg.down(current)):
        if rcg.is_open(cell):
            return cell
    right = [c for c in rcg.right(current) if rcg.is_open(c)]
    if right:
        return rng.choice(right)
    return None


def update_state(rcg, current):
    """Close the current node (Alg. 2), unless BOTH its up and down neighbours are Open.

    Keeping it Open in that case avoids breaking the back-and-forth pattern:
    the robot will come back through it to cover the other side.
    """
    if not (rcg.is_open(rcg.up(current)) and rcg.is_open(rcg.down(current))):
        rcg.nodes[current].state = CLOSED


def add_link_nodes(rcg, known_map, current, goal):
    """Moving to the LEFT lap from a just-closed node while an Open lap part remains
    above or below (farther than one cell): add a link node one cell away, so
    that uncovered lap part stays reachable and close to the trajectory.
    Returns the link nodes created."""
    if goal[0] != current[0] - 1 or rcg.is_open(current):
        return []
    created = []
    x, y = current
    for neighbour, step in ((rcg.up(current), 1), (rcg.down(current), -1)):
        if rcg.is_open(neighbour) and abs(neighbour[1] - y) > 1:
            link = (x, y + step)
            if link not in rcg.nodes and known_map.is_free(link):
                rcg.add_node(link, known_map, is_link=True)
                created.append(link)
    return created
