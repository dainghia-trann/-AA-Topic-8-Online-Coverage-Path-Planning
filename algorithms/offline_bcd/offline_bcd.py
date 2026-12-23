"""Offline BCD: the OFFLINE reference method for the online algorithms.

Unlike BA* and epsilon*, this method reads the TRUE map (that is what
"offline" means: the whole map is known before the robot moves). It still
moves only through the robot, so the simulator measures its path, turns,
overlap and timing exactly like the online methods.

    1. decompose the reachable free space into regions   (decomposition.py)
    2. repeat until every region is swept:
         choose the region with the closest entry       (ordering.py, greedy)
         drive there: shortest path + A*SPT smoothing   (same smoothing as BA*)
         sweep it with a zigzag of N/S/E/W steps         (sweep.py, offline BM)

Used for the competitive ratio: online path length / offline path length.
The greedy order is a heuristic, so this is a good offline path, not the
optimal one; the lower bound N - 1 (N = reachable free cells) is reported
separately.
"""

from dataclasses import dataclass, field

from algorithms.ba_star.astar_spt import smooth_path
from algorithms.offline_bcd.decomposition import decompose
from algorithms.offline_bcd.ordering import closest_option, path_to, shortest_paths_from
from algorithms.offline_bcd.sweep import sweep_options
from evaluation.metrics import reachable_free_cells
from navigation.path_following import follow


@dataclass
class OfflineBCDResult:
    regions: list = field(default_factory=list)          # Region objects (world frame)
    order: list = field(default_factory=list)            # region indices in visiting order
    sweeps: list = field(default_factory=list)           # cells visited in each region, same order
    transitions: list = field(default_factory=list)      # smoothed path driven to each region


class OfflineBCD:
    def __init__(self, workspace):
        """workspace: the TRUE map (allowed only because this method is offline)."""
        self.workspace = workspace

    def run(self, robot, on_step=None):
        """Cover the map. The robot must use world coordinates: Robot(simulator, start=start)."""
        ws = self.workspace
        reachable = reachable_free_cells(ws, robot.position)
        regions = decompose(ws.width, ws.height, lambda cell: cell in reachable)
        options = {r.index: sweep_options(r) for r in regions}
        result = OfflineBCDResult(regions=regions)

        remaining = set(options)
        while remaining:
            dist, parent = shortest_paths_from(robot.position, ws.is_obstacle)
            index, option = closest_option(options, remaining, dist)

            path = smooth_path(path_to(parent, option.entry), ws.is_obstacle)
            follow(robot, path)
            for cell in option.cells[1:]:                  # zigzag: one N/S/E/W step each
                robot.go_to(cell)
                if on_step is not None:
                    on_step(robot, index)

            remaining.remove(index)
            result.order.append(index)
            result.sweeps.append(option.cells)
            result.transitions.append(path)
        return result
