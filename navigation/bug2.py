"""Bug2 (Lumelsky & Stepanov 1987): sensor-based navigation to a target, on a grid.

Bug2 needs no map and no planning. It only uses what the lidar sees now:
  1. MOTION TO GOAL: follow the m-line, the straight line from where the
     navigation started to the target, one cell at a time.
  2. When the next m-line cell is blocked (the HIT point), FOLLOW THE BOUNDARY
     of the obstacle, keeping it on the robot's right hand.
  3. LEAVE the boundary when the robot is back on the m-line, farther along
     it than the hit point, closer to the target than at the hit point, and
     the next m-line cell is free. Then continue with step 1.
  4. Coming back to the hit point without leaving means the target cannot be
     reached: give up.

Grid details (decisions):
  - the m-line is the chain of cells on the straight segment start -> target
    (8-connected); a diagonal m-line step needs both corner cells free;
  - boundary following uses N/E/S/W steps (classic right-hand wall follower);
  - a cell counts as free only if the latest scan says FREE (unknown = blocked).

Usage: one Bug2 object per target; call next_step(position, scan) once per
move; it returns the next cell, or None when the target cannot be reached.
"""

from navigation.geometry import cell_at, distance, sample_segment

FREE_READING = 0                                     # same value as robot.robot.FREE
HEADINGS = [(0, 1), (1, 0), (0, -1), (-1, 0)]        # N, E, S, W (clockwise)


def m_line(start, goal):
    """Cells on the straight segment start -> goal, in order, without repeats."""
    cells = []
    for px, py in sample_segment(start, goal):
        c = cell_at(px, py)
        if not cells or cells[-1] != c:
            cells.append(c)
    return cells


class Bug2:
    def __init__(self, start, goal, max_steps=100_000):
        self.goal = tuple(goal)
        self.line = m_line(tuple(start), self.goal)
        self.index = {c: i for i, c in enumerate(self.line)}
        self.mode = "goal"                 # "goal" = motion to goal, "boundary" = follow boundary
        self.hit = None                    # (cell, m-line index, distance to goal) at the hit point
        self.heading = None                # boundary following: current N/E/S/W heading index
        self.left_hit = False              # moved away from the hit point at least once
        self.steps = 0
        self.max_steps = max_steps

    def next_step(self, position, scan):
        """Next cell to drive to, or None if the target is reached or unreachable.

        scan: {cell: FREE / OBSTACLE / UNKNOWN} from robot.lidar() at `position`.
        """
        position = tuple(position)
        if position == self.goal:
            return None
        self.steps += 1
        if self.steps > self.max_steps:
            return None

        def free(cell):
            return scan.get(cell) == FREE_READING

        if self.mode == "goal":
            step = self._next_on_line(position, free)
            if step is not None:
                return step
            # Hit point: start following the boundary with the obstacle on the right.
            self.mode = "boundary"
            self.hit = (position, self.index.get(position, -1), distance(position, self.goal))
            self.left_hit = False
            blocked = self.line[self.index[position] + 1] if position in self.index else self.goal
            self.heading = _heading_towards(position, blocked)
            self.heading = (self.heading - 1) % 4        # turn left: obstacle now on the right

        return self._follow_boundary(position, free)

    def _next_on_line(self, position, free):
        i = self.index.get(position)
        if i is None or i + 1 >= len(self.line):
            return None
        nxt = self.line[i + 1]
        if not free(nxt):
            return None
        dx, dy = nxt[0] - position[0], nxt[1] - position[1]
        if dx and dy and not (free((position[0] + dx, position[1])) and free((position[0], position[1] + dy))):
            return None                                   # diagonal would cut a corner
        return nxt

    def _follow_boundary(self, position, free):
        # Leave condition (step 3).
        i = self.index.get(position)
        if (self.left_hit and i is not None and i > self.hit[1]
                and distance(position, self.goal) < self.hit[2] - 1e-9):
            step = self._next_on_line(position, free)
            if step is not None:
                self.mode = "goal"
                return step
        if self.left_hit and position == self.hit[0]:
            return None                                   # back at the hit point: unreachable (step 4)

        # Right-hand wall follower: try right, straight, left, back.
        for turn in (1, 0, -1, 2):
            h = (self.heading + turn) % 4
            dx, dy = HEADINGS[h]
            cell = (position[0] + dx, position[1] + dy)
            if free(cell):
                self.heading = h
                self.left_hit = True
                return cell
        return None                                       # boxed in


def _heading_towards(a, b):
    """Index in HEADINGS of the N/E/S/W direction closest to a -> b."""
    dx, dy = b[0] - a[0], b[1] - a[1]
    if abs(dx) >= abs(dy):
        return 1 if dx > 0 else 3
    return 0 if dy > 0 else 2
