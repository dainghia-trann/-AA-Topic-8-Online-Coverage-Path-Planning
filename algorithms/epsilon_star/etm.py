from dataclasses import dataclass, field

from algorithms.epsilon_star.waypoint import waypoint_level, waypoint_level0

ST = "ST"
CP0 = "CP0"
FN = "FN"
IDLE = "id"
MOVE = "mv"
STOP = "sp"


def cp(level):
    return f"CP{level}"


def level_of(q):
    return int(q[2:])


@dataclass
class InputVec:
    lam: tuple
    ol: list = field(default_factory=list)


@dataclass
class OutputVec:
    cd: str
    wp: list = field(default_factory=list)


def o_p1():
    return OutputVec(IDLE)


def o_p3(wp):
    return OutputVec(MOVE, list(wp))


def o_p4():
    return OutputVec(STOP)


class ETM:
    def __init__(self, maps, half_window, rng):
        self.maps = maps
        self.half_window = half_window
        self.rng = rng
        self.computing_set = []
        self.chosen_coarse = None

    def states(self):
        return [ST] + [cp(level) for level in range(self.maps.L + 1)] + [FN]

    def delta(self, ip, q, wp_prev):
        maps = self.maps
        self.computing_set, self.chosen_coarse = [], None
        if q == ST:
            maps.init_unexplored()
            maps.add_obstacles(ip.ol, ip.lam)
            maps.mark_explored(ip.lam)
            return CP0, o_p1()
        if q == CP0:
            maps.add_obstacles(ip.ol, ip.lam)
            maps.mark_explored(ip.lam)
            wp, self.computing_set = waypoint_level0(maps, ip.lam, wp_prev, self.half_window)
            if wp:
                return CP0, o_p3(wp)
            if maps.L >= 1:
                return cp(1), o_p1()
            return FN, o_p4()
        if q.startswith("CP"):
            level = level_of(q)
            wp, self.computing_set, self.chosen_coarse = waypoint_level(maps, level, ip.lam, self.rng)
            if wp:
                return CP0, o_p3(wp)
            if level < maps.L:
                return cp(level + 1), o_p1()
            return FN, o_p4()
        raise ValueError(f"delta is not defined for state {q}")
