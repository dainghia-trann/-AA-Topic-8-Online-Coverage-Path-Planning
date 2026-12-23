"""The bridge between the robot and the ground-truth workspace.

- Holds the robot's TRUE position (world frame). The robot never sends its
  position here; it only asks to drive a displacement (dx, dy).
- Checks every straight segment against the true map (safety net, never plans)
  and raises IllegalMoveError if the robot would touch an obstacle.
- Answers lidar() with FREE / OBSTACLE / UNKNOWN (hidden behind an obstacle).
- Records what metrics need: trace, visited cells, path length, turns,
  turning angle, how often each cell was entered, coverage after each move,
  and how long the algorithm "thought" before each move.

Why measure here: every algorithm moves only through drive() and senses only
through lidar(). Measuring in the simulator therefore needs no change to any
algorithm, and all algorithms are measured in exactly the same way.

Timing (thinking time):
    The algorithm is thinking whenever control is OUTSIDE the simulator.
    The experiment calls start_clock() just before algorithm.run() and
    stop_clock() just after. In between, the simulator adds up the time
    between its own calls; the simulator's own work (safety check, lidar,
    bookkeeping) is never counted. One "step" = one drive() call = one
    straight segment; step_times[i] is the thinking time before move i.
    Note: callbacks run by the algorithm (e.g. an animation recorder) are
    counted as thinking, so timing is only meaningful when not recording.
"""

import math
import time

from navigation.geometry import (ROBOT_RADIUS, cells_on_segment, distance, heading,
                                 line_of_sight, sample_segment, cell_at, wrap_angle)

FREE = 0
OBSTACLE = 1
UNKNOWN = -1


class IllegalMoveError(RuntimeError):
    """The algorithm asked the robot to make an illegal move."""


class Simulator:
    def __init__(self, workspace, start, lidar_range=1, radius=ROBOT_RADIUS):
        if not workspace.is_free(start):
            raise ValueError(f"start {start} is not a free cell")
        self.workspace = workspace
        self.start = tuple(start)
        self.lidar_range = lidar_range
        self.radius = radius

        self.true_position = tuple(start)
        self.trace = [self.start]        # world cells where each segment ends
        self.visited = {self.start}      # cells the robot's centre has passed through
        self.path_length = 0.0           # in cells (= robot diameters)
        self.turn_count = 0
        self.heading = None              # radians; None until the first segment

        # --- extra records for the evaluation metrics (evaluation/metrics.py) ---
        # How many times the robot's centre ENTERED each cell; the start cell
        # counts as one visit. Used for overlap (cells covered more than once).
        self.visit_count = {self.start: 1}
        # Sum of the absolute turning angles, in degrees. Unlike turn_count,
        # a U-turn (180) weighs more than a small correction (e.g. 45).
        self.turn_angle = 0.0
        # One entry per move: (path length so far, number of covered cells so far).
        # The first entry is the start: nothing driven, one cell covered.
        # Stored as a count, not a percentage: what counts as "reachable" is
        # decided by the metrics, not by the simulator.
        self.coverage_log = [(0.0, 1)]

        # --- thinking-time stopwatch (see the module docstring) ---
        self.step_times = []             # seconds of thinking before each move
        self.tail_time = 0.0             # thinking after the last move (e.g. a final check)
        self._think = 0.0                # thinking collected since the last move
        self._last_exit = None           # time control last left the simulator; None = clock off

    # ------------------------------------------------------------------
    # Thinking-time stopwatch
    # ------------------------------------------------------------------
    def start_clock(self):
        """Start timing. Call right before algorithm.run()."""
        self.step_times = []
        self.tail_time = 0.0
        self._think = 0.0
        self._last_exit = time.perf_counter()

    def stop_clock(self):
        """Stop timing. Call right after algorithm.run() (also after a failed run).

        The thinking done after the last move is kept in tail_time.
        """
        self._enter()
        self.tail_time = self._think
        self._think = 0.0
        self._last_exit = None

    def _enter(self):
        """Control enters the simulator: the time since it last left was thinking."""
        if self._last_exit is not None:
            self._think += time.perf_counter() - self._last_exit

    def _exit(self):
        """Control leaves the simulator: the algorithm starts thinking again."""
        if self._last_exit is not None:
            self._last_exit = time.perf_counter()

    def _blocked(self, cell):
        return self.workspace.is_obstacle(cell)

    def drive(self, dx, dy):
        """Drive straight by (dx, dy) cells from the true position.

        Used by robot.move() and robot.go_to(). Raises IllegalMoveError if the
        segment touches an obstacle; then nothing changes.
        """
        if dx == 0 and dy == 0:
            return
        self._enter()
        try:
            self._drive(dx, dy)
        finally:
            # Runs after a legal AND an illegal move, so the clock stays consistent.
            self._exit()

    def _drive(self, dx, dy):
        a = self.true_position
        b = (a[0] + dx, a[1] + dy)
        if not line_of_sight(a, b, self._blocked, self.radius):
            raise IllegalMoveError(
                f"algorithm asked the robot to make an illegal move: "
                f"segment by ({dx}, {dy}) from its current position hits an obstacle")

        # The move is legal: the thinking that led to it becomes one step.
        if self._last_exit is not None:
            self.step_times.append(self._think)
            self._think = 0.0

        new_heading = heading(a, b)
        if self.heading is not None:
            # Size of the turn in (0, pi]; wrap_angle keeps it in (-pi, pi],
            # so turning 270 degrees left counts as 90 degrees right.
            turn = abs(wrap_angle(new_heading - self.heading))
            if turn > 1e-9:
                self.turn_count += 1
                self.turn_angle += math.degrees(turn)
        self.heading = new_heading

        # Cells ENTERED on this segment; the cell the robot leaves is not a new visit.
        entered = cells_on_segment(a, b) - {a}
        for cell in entered:
            self.visit_count[cell] = self.visit_count.get(cell, 0) + 1
        self.visited |= entered

        self.path_length += distance(a, b)
        self.true_position = b
        self.trace.append(b)
        self.coverage_log.append((self.path_length, len(self.visited)))

    def _visible(self, target):
        """True if no obstacle lies between the robot's centre and the target cell's centre."""
        here = self.true_position
        for px, py in sample_segment(here, target):
            cell = cell_at(px, py)
            if cell != here and cell != target and self._blocked(cell):
                return False
        return True

    def lidar(self):
        """Readings around the robot, keyed by OFFSET (dx, dy) from the robot.

        Every cell within lidar_range (a square) gets FREE, OBSTACLE or UNKNOWN.
        Time spent here is sensing, not thinking, so it is left out of the stopwatch.
        """
        self._enter()
        try:
            return self._scan()
        finally:
            self._exit()

    def _scan(self):
        x, y = self.true_position
        readings = {}
        r = self.lidar_range
        for dx in range(-r, r + 1):
            for dy in range(-r, r + 1):
                if dx == 0 and dy == 0:
                    continue
                target = (x + dx, y + dy)
                if not self._visible(target):
                    readings[(dx, dy)] = UNKNOWN
                elif self.workspace.is_obstacle(target):
                    readings[(dx, dy)] = OBSTACLE
                else:
                    readings[(dx, dy)] = FREE
        return readings

    def to_world(self, cell, robot_start=(0,0)):
        """Robot-frame cell -> world cell (drawing and metrics only)."""
        return (cell[0] - robot_start[0] + self.start[0],
                cell[1] - robot_start[1] + self.start[1])
