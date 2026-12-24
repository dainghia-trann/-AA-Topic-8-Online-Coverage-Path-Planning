def split_range(lo, hi):
    n = hi - lo
    if n < 4:
        return [(lo, hi)]
    first = (n + 1) // 2
    return [(lo, lo + first), (lo + first, hi)]


def build_levels(width, height):
    levels = []
    cells = [((0, width), (0, height))]
    while True:
        split = []
        for x_range, y_range in cells:
            split.extend((xs, ys) for xs in split_range(*x_range) for ys in split_range(*y_range))
        if len(split) == len(cells):
            break
        cells = split
        levels.append(cells)
    levels.reverse()
    return [None] + levels


def touching(a, b):
    (ax0, ax1), (ay0, ay1) = a
    (bx0, bx1), (by0, by1) = b
    return ax0 <= bx1 and bx0 <= ax1 and ay0 <= by1 and by0 <= ay1
