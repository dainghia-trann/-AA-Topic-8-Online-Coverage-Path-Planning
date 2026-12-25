"""C* main loop (Alg. 4) on a grid.

Each iteration:
    (prune the graph)                                   pruning.py
    choose the goal: left, up, down, right              selection.py (Alg. 1)
      dead end -> escape to the nearest retreat node    escape.py
    update states, add link nodes                       selection.py (Alg. 2)
    (coverage hole next to the robot? -> TSP tour)      holes.py (Alg. 3)
    drive to the goal ONE CELL AT A TIME; after each cell:
        scan, update the known map, sample the new free cells,
        add frontier samples as nodes, add new edges    known_map.py, sampling.py, rcg.py

Online: C* only uses robot.go_to() and robot.lidar(); it never reads the true
map. The robot starts at (0, 0) of its own frame, so C* needs no coordinates
or map size. Driving cell by cell and scanning after each cell imitates the
paper's continuous sensing while moving, without changing the robot.

Randomness: ties between several Open neighbours on a side lap are broken at
random (as in the paper) with random.Random(seed), so a seed repeats a run.

Safety net (decision, not in the paper): when no Open node is left but the
algorithm still knows free cells it has not driven over, it adds them as Open
nodes and continues. Counted in the result; expected to stay 0 or small.
"""

import random
from dataclasses import dataclass, field

from algorithms.c_star.escape import escape_path
from algorithms.c_star.holes import close_hole_nodes, find_hole, hole_tour
from algorithms.c_star.known_map import NEIGHBOURS_8, KnownMap
from algorithms.c_star.pruning import prune
from algorithms.c_star.rcg import CLOSED, OPEN, RCG
from algorithms.c_star.sampling import frontier_samples
from algorithms.c_star.selection import add_link_nodes, select_goal, update_state


@dataclass
class CStarResult:
    waypoints: list = field(default_factory=list)       # goal nodes in the order reached
    escapes: list = field(default_factory=list)         # one path per dead-end escape
    fallback_escapes: int = 0                           # escapes over known cells, not the graph
    holes: list = field(default_factory=list)           # one driven tour per coverage hole
    safety_net_nodes: int = 0
    pruned_nodes: int = 0
    iterations: int = 0
    rcg: RCG = None
    known_map: KnownMap = None


class CStar:
    def __init__(self, seed=0, prune=True, holes=True, max_hole_cells=200, max_iterations=1_000_000):
        """prune / holes: switch pruning and coverage-hole tours on or off (for ablations)."""
        self.seed = seed
        self.use_pruning = prune
        self.use_holes = holes
        self.max_hole_cells = max_hole_cells
        self.max_iterations = max_iterations

    def run(self, robot, on_step=None):
        self.robot, self.on_step = robot, on_step
        self.rng = random.Random(self.seed)
        self.known, self.rcg = KnownMap(), RCG()
        self.sampled, self.covered, self.retreat = set(), set(), set()
        result = CStarResult(rcg=self.rcg, known_map=self.known)

        start = robot.position
        self.known.mark_free(start)
        self.sampled.add(start)
        self.covered.add(start)
        self._sense()
        self.rcg.add_node(start, self.known)
        current = start

        for _ in range(self.max_iterations):
            result.iterations += 1
            if self.use_pruning:
                result.pruned_nodes += prune(self.rcg, self.known, protect={current})

            goal = select_goal(self.rcg, current, self.rng)
            if goal is None:                                         # dead end (Def. III.12)
                self.rcg.nodes[current].state = CLOSED
                path, fallback = escape_path(self.rcg, self.known, current, self.retreat)
                if path is None and not self._safety_net(result):
                    return result                                    # coverage complete
                if path is None:
                    continue
                result.escapes.append(path)
                result.fallback_escapes += fallback
                self._drive(path)
                current = path[-1]
                continue

            update_state(self.rcg, current)                         # Alg. 2
            for link in add_link_nodes(self.rcg, self.known, current, goal):
                self._maybe_retreat(link)

            hole = (find_hole(self.rcg, self.known, self.covered, current, goal, self.max_hole_cells)
                    if self.use_holes else None)
            if hole:                                                 # Alg. 3: cover it now
                route = hole_tour(self.known, current, hole, goal)
                self._drive(route)
                close_hole_nodes(self.rcg, hole)
                result.holes.append(route)
            else:
                self._drive([current, goal])
            result.waypoints.append(goal)
            current = goal

        raise RuntimeError(f"C* did not finish within {self.max_iterations} iterations")

    # ------------------------------------------------------------------
    # Moving and sensing
    # ------------------------------------------------------------------
    def _drive(self, path):
        """Drive through the waypoints one cell at a time, scanning after every cell."""
        for a, b in zip(path, path[1:]):
            for cell in _unit_steps(a, b):
                self.robot.go_to(cell)
                self.covered.add(cell)
                self._sense()
                for dx, dy in NEIGHBOURS_8 + [(0, 0)]:                # retreat nodes near the trajectory
                    n = (cell[0] + dx, cell[1] + dy)
                    if self.rcg.is_open(n):
                        self.retreat.add(n)
                if self.on_step is not None:
                    self.on_step(self, self.robot)

    def _sense(self):
        """Scan, update the known map, sample, expand the graph (Sections III-B, III-C)."""
        new_free = self.known.update(self.robot.lidar())
        for cell in frontier_samples(new_free, self.known, self.sampled):
            self.rcg.add_node(cell, self.known)
            self._maybe_retreat(cell)
        self.rcg.refresh(new_free, self.known)

    def _maybe_retreat(self, cell):
        """A new Open node within sqrt(2) of the trajectory is a retreat node (Def. III.13)."""
        x, y = cell
        if any((x + dx, y + dy) in self.covered for dx, dy in NEIGHBOURS_8 + [(0, 0)]):
            self.retreat.add(cell)

    def _safety_net(self, result):
        """Add Open nodes on known-free cells not driven over yet; False if there are none."""
        missing = [c for c, v in self.known.cells.items() if self.known.is_free(c) and c not in self.covered]
        for cell in missing:
            node = self.rcg.add_node(cell, self.known)
            node.state = OPEN              # re-open it if it already exists
            node.is_link = True            # like a link node: pruning keeps it while it is Open
            self._maybe_retreat(cell)
        result.safety_net_nodes += len(missing)
        return bool(missing)


def _unit_steps(a, b):
    """Cells from a (excluded) to b, one step at a time.

    Lap edges are vertical (many steps); cross-lap edges and grid paths are
    single steps (|dx| <= 1, |dy| <= 1)."""
    dx, dy = b[0] - a[0], b[1] - a[1]
    if dx == 0 and abs(dy) > 1:
        step = 1 if dy > 0 else -1
        return [(a[0], a[1] + k * step) for k in range(1, abs(dy) + 1)]
    return [b]
