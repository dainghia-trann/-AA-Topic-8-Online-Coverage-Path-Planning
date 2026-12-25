"""RCG pruning (Def. III.8): keep only ESSENTIAL nodes.

A node is essential if
  1. it is next to unknown space (exploration continues from here), or
  2. it is a lap end (the cell above or below it is not free: the robot turns here), or
  3. it is the node used to step from a neighbouring lap's END node onto this lap:
     if that end node has one neighbour on this lap, that one; if it has
     several, the one closest to the wall the end node touches.
Every other node is removed and its upper and lower lap neighbours are joined
by one edge (RCG.remove_node), so the robot's motion along the lap is the same.

Pruning changes how many waypoints and nodes C* keeps (time and memory), not
the cells the robot covers.

Simplifications (decisions log):
  - also kept: the robot's current node and OPEN link nodes (still needed);
  - the extra removal of inessential edges between essential nodes
    (Def. III.9) is not done; the graph is already small.
"""


def is_lap_end(cell, known_map):
    x, y = cell
    return not known_map.is_free((x, y + 1)) or not known_map.is_free((x, y - 1))


def essential_nodes(rcg, known_map, protect=()):
    essential = set(protect)
    ends = []
    for cell, node in rcg.nodes.items():
        if node.is_link and node.state == "open":
            essential.add(cell)
        if known_map.touches_unknown(cell):
            essential.add(cell)                              # rule 1
        if is_lap_end(cell, known_map):
            essential.add(cell)                              # rule 2
            ends.append(cell)

    for end in ends:                                         # rule 3
        x, y = end
        wall_above = not known_map.is_free((x, y + 1))
        for dx in (-1, 1):
            candidates = [o for o in rcg.edges[end] if o[0] == x + dx]
            if len(candidates) == 1:
                essential.add(candidates[0])
            elif candidates:
                # closest to the wall that makes `end` a lap end
                pick = max(candidates, key=lambda c: c[1]) if wall_above else min(candidates, key=lambda c: c[1])
                essential.add(pick)
    return essential


def prune(rcg, known_map, protect=()):
    """Remove all inessential nodes; return how many were removed."""
    keep = essential_nodes(rcg, known_map, protect)
    removed = [cell for cell in rcg.nodes if cell not in keep]
    for cell in removed:
        rcg.remove_node(cell)
    return len(removed)
