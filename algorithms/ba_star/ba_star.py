"""BA* main loop (paper's Algorithm 1).

repeat:
    BM until a critical point          -> one region
    L = backtracking points            -> stop if L is empty
    best point (Eq. 9)
    A* over covered tiles, then A*SPT
    follow the smoothed path
"""

from dataclasses import dataclass, field

from algorithms.astar import astar
from algorithms.ba_star.astar_spt import smooth_path
from algorithms.ba_star.backtracking import backtracking_list, best_backtracking_point
from algorithms.ba_star.bm import boustrophedon_motion
from algorithms.ba_star.tiling_model import TilingModel
from navigation.path_following import follow


@dataclass
class BAStarResult:
    regions: list = field(default_factory=list)              # one list of cells per BM (robot frame)
    backtracking_paths: list = field(default_factory=list)   # one smoothed path per backtracking
    model: TilingModel = None


class BAStar:
    def __init__(self, cost="euclidean", max_cycles=10000):
        self.cost = cost
        self.max_cycles = max_cycles

    def run(self, robot, on_step=None, on_event=None):
        model = TilingModel()
        result = BAStarResult(model=model)

        def emit(kind, info=None):
            if on_event is not None:
                on_event(kind, robot, model, info or {})

        def bm_step(r, m):
            if on_step is not None:
                on_step(r, m)
            emit("bm")

        for _ in range(self.max_cycles):
            emit("bm_start")
            region = boustrophedon_motion(robot, model, bm_step)
            result.regions.append(region)

            L = backtracking_list(model)
            emit("critical", {"L": L})
            if not L:
                emit("done")
                return result                       # coverage complete

            critical_point = robot.position
            start_point = best_backtracking_point(model, L, critical_point, self.cost)
            raw_path = astar(critical_point, start_point, model.is_outside_M)
            if raw_path is None:
                raise RuntimeError(f"no path over covered tiles from {critical_point} to {start_point}")
            path = smooth_path(raw_path, model.is_outside_M)
            emit("plan", {"best": start_point, "astar": raw_path, "spt": path})
            follow(robot, path, on_segment=lambda cell: emit("follow"))
            result.backtracking_paths.append(path)

        raise RuntimeError(f"BA* did not finish within {self.max_cycles} cycles")
