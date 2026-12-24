import random
from dataclasses import dataclass, field

from algorithms.epsilon_star.etm import CP0, ETM, FN, MOVE, ST, InputVec, cp
from algorithms.epsilon_star.maps import FORBIDDEN, Maps
from algorithms.epsilon_star.waypoint import pick_by_cost
from algorithms.astar import astar
from navigation.bug2 import Bug2
from navigation.geometry import heading
from robot.robot import OBSTACLE as LIDAR_OBSTACLE


@dataclass
class EpsilonStarResult:
    states: list = field(default_factory=list)
    targets: list = field(default_factory=list)
    escapes: int = 0
    iterations: int = 0
    bug2_steps: int = 0         # moves driven by Bug2 (navigator="bug2")


class EpsilonStar:
    def __init__(self, width, height, half_window=3, c_travel=1.0, c_turn=1 / 45,
                 forbidden_radius=0, seed=0, max_iterations=None, navigator="bug2"):
        """navigator: how the robot drives to an ESCAPE waypoint (one chosen at a
        coarse MAPS level, state CP_l with l >= 1):
            "bug2":  Bug2, using only the current lidar scan (navigation/bug2.py), as
                     in the epsilon* paper, which refers to bug algorithms (Ng & Braunl 2007) for this (default);
            "astar": shortest path on epsilon*'s own map, re-planned every step (ablation).
        Waypoints at level 0 always use "astar" (they are in direct line of sight)."""
        if navigator not in ("astar", "bug2"):
            raise ValueError(f"unknown navigator {navigator!r}")
        self.width = width
        self.height = height
        self.half_window = half_window
        self.c_travel = c_travel
        self.c_turn = c_turn
        self.forbidden_radius = forbidden_radius
        self.seed = seed
        self.max_iterations = max_iterations
        self.navigator = navigator
        self.maps = None
        self.etm = None

    def run(self, robot, on_step=None):
        self.maps = Maps(self.width, self.height, self.forbidden_radius)
        self.etm = ETM(self.maps, self.half_window, random.Random(self.seed))
        result = EpsilonStarResult()
        limit = self.max_iterations or 20 * self.width * self.height
        q, wp_prev, current_heading = ST, [], None
        bug2 = None                 # Bug2 navigator of the current escape waypoint (navigator="bug2")
        while q != FN:
            if result.iterations >= limit:
                raise RuntimeError(f"epsilon* did not finish within {limit} iterations")
            ol = self._obstacles(robot) if q in (ST, CP0) else []
            ip = InputVec(robot.position, ol)
            q_next, op = self.etm.delta(ip, q, wp_prev)
            target = None
            if op.cd == MOVE:
                target = pick_by_cost(op.wp, robot.position, current_heading, self.c_travel, self.c_turn)
                escaping = q.startswith("CP") and q != CP0
                if self.navigator == "bug2" and escaping:
                    bug2 = Bug2(robot.position, target)          # new escape waypoint
                if self.navigator == "bug2" and bug2 is not None and bug2.goal == target:
                    step = bug2.next_step(robot.position, robot.lidar())
                    result.bug2_steps += step is not None
                else:
                    bug2 = None
                    step = self._next_step(robot.position, target)
                if step is None:
                    self.maps.set_label(target, FORBIDDEN)
                    wp_prev = []
                else:
                    current_heading = heading(robot.position, step)
                    robot.go_to(step)
                    wp_prev = [target]
            else:
                wp_prev = []
            if q == CP0 and q_next == cp(1):
                result.escapes += 1
            result.states.append(q)
            result.targets.append(target)
            result.iterations += 1
            if on_step:
                on_step(self, ip, q, q_next, op, target)
            q = q_next
        result.states.append(FN)
        return result

    def _obstacles(self, robot):
        return [cell for cell, value in robot.lidar().items() if value == LIDAR_OBSTACLE]

    def _next_step(self, start, goal):
        def blocked(cell):
            return cell not in (start, goal) and self.maps.is_blocked(cell)

        path = astar(start, goal, blocked)
        if path and len(path) > 1:
            return path[1]
        return None
