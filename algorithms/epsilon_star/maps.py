from collections import deque

import numpy as np

from algorithms.epsilon_star.mst import build_levels, touching
from algorithms.astar import neighbors

OBSTACLE = "O"
FORBIDDEN = "F"
EXPLORED = "E"
UNEXPLORED = "U"


class Maps:
    def __init__(self, width, height, forbidden_radius=0):
        self.width = width
        self.height = height
        self.forbidden_radius = forbidden_radius
        self.B = np.array([[width - x] * height for x in range(width)], dtype=float)
        self.levels = build_levels(width, height)
        self.L = len(self.levels) - 1
        self.parent = [None]
        self.size = [None]
        self.mean_B = [None]
        self.near = [None]
        for level in range(1, self.L + 1):
            rects = self.levels[level]
            parent = np.zeros((width, height), dtype=int)
            sizes, means = [], []
            for index, ((x0, x1), (y0, y1)) in enumerate(rects):
                parent[x0:x1, y0:y1] = index
                sizes.append((x1 - x0) * (y1 - y0))
                means.append(float(self.B[x0:x1, y0:y1].mean()))
            self.parent.append(parent)
            self.size.append(sizes)
            self.mean_B.append(means)
            self.near.append([[j for j, b in enumerate(rects) if touching(a, b)] for a in rects])
        self.init_unexplored()

    def init_unexplored(self):
        self.label = np.full((self.width, self.height), UNEXPLORED, dtype="<U1")
        self.unexplored = [None] + [list(self.size[level]) for level in range(1, self.L + 1)]

    def in_map(self, cell):
        x, y = cell
        return 0 <= x < self.width and 0 <= y < self.height

    def label_at(self, cell):
        return str(self.label[cell[0], cell[1]]) if self.in_map(cell) else OBSTACLE

    def set_label(self, cell, new):
        if not self.in_map(cell):
            return
        old = self.label_at(cell)
        if old == new:
            return
        self.label[cell[0], cell[1]] = new
        change = int(new == UNEXPLORED) - int(old == UNEXPLORED)
        if change:
            for level in range(1, self.L + 1):
                self.unexplored[level][self.coarse_index(level, cell)] += change

    def potential0(self, cell):
        label = self.label_at(cell)
        if label == UNEXPLORED:
            return float(self.B[cell[0], cell[1]])
        if label == EXPLORED:
            return 0.0
        return -1.0

    def coarse_index(self, level, cell):
        return int(self.parent[level][cell[0], cell[1]])

    def potential(self, level, index):
        return self.unexplored[level][index] / self.size[level][index] * self.mean_B[level][index]

    def coarse_neighborhood(self, level, cell):
        return self.near[level][self.coarse_index(level, cell)]

    def coarse_cells(self, level, index):
        (x0, x1), (y0, y1) = self.levels[level][index]
        return [(x, y) for x in range(x0, x1) for y in range(y0, y1)]

    def unexplored_cells(self, level, index):
        return [cell for cell in self.coarse_cells(level, index) if self.label_at(cell) == UNEXPLORED]

    def window(self, center, half):
        cx, cy = center
        return [(x, y) for x in range(cx - half, cx + half + 1)
                for y in range(cy - half, cy + half + 1) if self.in_map((x, y))]

    def is_obstacle(self, cell):
        return self.label_at(cell) == OBSTACLE

    def is_blocked(self, cell):
        return self.label_at(cell) in (OBSTACLE, FORBIDDEN)

    def mark_explored(self, cell):
        if self.label_at(cell) == UNEXPLORED:
            self.set_label(cell, EXPLORED)

    def add_obstacles(self, cells, robot_cell):
        new = [cell for cell in cells if self.in_map(cell) and not self.is_obstacle(cell)]
        for cell in new:
            self.set_label(cell, OBSTACLE)
        r = self.forbidden_radius
        for x, y in new:
            for nx in range(x - r, x + r + 1):
                for ny in range(y - r, y + r + 1):
                    if self.label_at((nx, ny)) == UNEXPLORED:
                        self.set_label((nx, ny), FORBIDDEN)
        if new:
            self.flood_fill(robot_cell)
        return new

    def flood_fill(self, start):
        def blocked(cell):
            return cell != start and self.is_blocked(cell)

        seen = {start}
        queue = deque([start])
        while queue:
            for n in neighbors(queue.popleft(), blocked):
                if n not in seen:
                    seen.add(n)
                    queue.append(n)
        for x in range(self.width):
            for y in range(self.height):
                if self.label[x, y] == UNEXPLORED and (x, y) not in seen:
                    self.set_label((x, y), OBSTACLE)

    def count(self, label):
        return int((self.label == label).sum())
