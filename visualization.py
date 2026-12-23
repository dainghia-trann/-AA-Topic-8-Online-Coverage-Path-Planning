"""Drawing helpers. Cells are drawn centred on integer (x, y), y up."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap


def draw_grid(workspace, ax=None, title="", visited=None):
    """Obstacles in dark gray, free in white, visited cells (world frame) in light green."""
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 7))
    image = workspace.grid.astype(int).copy()          # 0 free, 1 obstacle
    for x, y in (visited or ()):
        if image[x, y] == 0:
            image[x, y] = 2
    cmap = ListedColormap(["white", "dimgray", "#c8f0c8"])
    ax.imshow(image.T, origin="lower", cmap=cmap, vmin=0, vmax=2,
              extent=(-0.5, workspace.width - 0.5, -0.5, workspace.height - 0.5))
    ax.set_xticks(np.arange(-0.5, workspace.width, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, workspace.height, 1), minor=True)
    ax.grid(which="minor", color="lightgray", linewidth=0.4)
    ax.tick_params(which="minor", length=0)
    ax.set_title(title)
    ax.set_aspect("equal")
    return ax


def draw_coverage(workspace, simulator, regions, backtracking_paths, title="", ax=None, robot_start=(0, 0)):
    """Each BM region as a coloured line with S_n / E_n labels; backtracking paths as -*-."""
    ax = draw_grid(workspace, ax=ax, title=title, visited=simulator.visited)
    colors = plt.cm.tab10.colors
    to_world = lambda c: simulator.to_world(c, robot_start)

    for n, region in enumerate(regions, start=1):
        pts = np.array([to_world(c) for c in region])
        color = colors[(n - 1) % len(colors)]
        ax.plot(pts[:, 0], pts[:, 1], "-", color=color, linewidth=1.8)
        endpoint_marker(ax, pts[0], f"S{n}", color, size=18, fontsize=7)
        endpoint_marker(ax, pts[-1], f"E{n}", color, size=18, fontsize=7)

    for path in backtracking_paths:
        pts = np.array([to_world(c) for c in path])
        ax.plot(pts[:, 0], pts[:, 1], "-*", color="black", linewidth=1.2, markersize=6)
    return ax


def draw_trace(workspace, simulator, title="", ax=None):
    ax = draw_grid(workspace, ax=ax, title=title, visited=simulator.visited)
    pts = np.array(simulator.trace)
    ax.plot(pts[:, 0], pts[:, 1], "-", color="tab:red", linewidth=1.2)
    endpoint_marker(ax, pts[0], "S", "tab:green")
    endpoint_marker(ax, pts[-1], "E", "tab:blue")
    return ax


def endpoint_marker(ax, xy, letter, color, size=15, fontsize=9):
    circle, = ax.plot([xy[0]], [xy[1]], "o", markersize=size, markerfacecolor="white",
                      markeredgecolor=color, markeredgewidth=2.2, zorder=9)
    label = ax.text(xy[0], xy[1], letter, color=color, fontsize=fontsize, fontweight="bold",
                    ha="center", va="center", zorder=10)
    return circle, label


def style_grid(ax, width, height):
    ax.set_xticks(np.arange(-0.5, width, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, height, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=0.3)
    ax.tick_params(which="minor", length=0)
    ax.set_aspect("equal")


def attach_player(fig, n_frames, update, interval=120, gif_path=None, gif_every=1,
                  slider_box=(0.32, 0.035, 0.58, 0.03)):
    from matplotlib.animation import FuncAnimation, PillowWriter
    from matplotlib.widgets import Button, Slider

    for key, name in (("left", "keymap.back"), ("right", "keymap.forward"), ("home", "keymap.home")):
        plt.rcParams[name] = [k for k in plt.rcParams[name] if k != key]

    b_prev = Button(fig.add_axes([0.04, 0.025, 0.06, 0.045]), "Prev")
    b_play = Button(fig.add_axes([0.11, 0.025, 0.07, 0.045]), "Play")
    b_next = Button(fig.add_axes([0.19, 0.025, 0.06, 0.045]), "Next")
    slider = Slider(fig.add_axes(list(slider_box)), "k", 0, max(n_frames - 1, 1), valinit=0, valstep=1)
    state = {"i": 0, "playing": False}

    def show(i):
        state["i"] = max(0, min(n_frames - 1, int(i)))
        update(state["i"])
        slider.eventson = False
        slider.set_val(state["i"])
        slider.eventson = True
        fig.canvas.draw_idle()

    def set_playing(playing):
        state["playing"] = playing
        b_play.label.set_text("Pause" if playing else "Play")
        fig.canvas.draw_idle()

    def tick():
        if state["playing"]:
            if state["i"] < n_frames - 1:
                show(state["i"] + 1)
            else:
                set_playing(False)

    def step(delta):
        set_playing(False)
        show(state["i"] + delta)

    def on_key(event):
        if event.key == " ":
            set_playing(not state["playing"])
        elif event.key == "right":
            step(1)
        elif event.key == "left":
            step(-1)
        elif event.key == "home":
            set_playing(False)
            show(0)
        elif event.key == "end":
            set_playing(False)
            show(n_frames - 1)

    b_prev.on_clicked(lambda _: step(-1))
    b_next.on_clicked(lambda _: step(1))
    b_play.on_clicked(lambda _: set_playing(not state["playing"]))
    slider.on_changed(lambda value: (set_playing(False), show(value)))
    fig.canvas.mpl_connect("key_press_event", on_key)

    if gif_path:
        animation = FuncAnimation(fig, show, frames=range(0, n_frames, gif_every), blit=False)
        animation.save(gif_path, writer=PillowWriter(fps=max(1, round(1000 / interval))))

    show(0)
    timer = fig.canvas.new_timer(interval=interval)
    timer.add_callback(tick)
    timer.start()
    return show, state, (timer, b_prev, b_play, b_next, slider)



POTENTIAL_BLUE = (0.05, 0.16, 0.40)
EXPLORED_COLOR = (0.88, 0.96, 0.93)
HIDDEN_COLOR = (0.80, 0.80, 0.80)
OUTPUT_NAMES = {"id": "o_p1 = (id, -)  idle", "mv": "o_p3 = (mv, wp)  move", "sp": "o_p4 = (sp, -)  stop"}


def shown_levels(L):
    if L <= 4:
        return list(range(1, L + 1))
    return [1, 2, 3, L]


def potential_cmap(bmax):
    base = plt.get_cmap("YlOrBr")
    colors = []
    for v in np.linspace(-1, bmax, 512):
        if v < -0.5:
            colors.append((*POTENTIAL_BLUE, 1.0))
        elif v < 0.5:
            colors.append((*EXPLORED_COLOR, 1.0))
        else:
            colors.append(base(0.1 + 0.9 * (v - 0.5) / max(bmax - 0.5, 1e-9)))
    return ListedColormap(colors)


def potential_rgb(values, bmax, cmap):
    values = np.asarray(values, dtype=float)
    norm = (np.clip(np.maximum(values, np.where(values > 0, 0.5, values)), -1, bmax) + 1) / (bmax + 1)
    rgb = cmap(norm)[..., :3].copy()
    rgb[values < 0] = POTENTIAL_BLUE
    rgb[values == 0] = EXPLORED_COLOR
    return rgb


def level0_potentials(labels, B):
    return np.where(labels == "U", B, np.where(labels == "E", 0.0, -1.0))


def record_frame(algorithm, robot, ip, q, q_next, op, target):
    maps, etm = algorithm.maps, algorithm.etm
    level = int(q[2:]) if q.startswith("CP") else 0
    coarse = {}
    for shown in shown_levels(maps.L):
        values = np.zeros((maps.width, maps.height))
        for index, ((x0, x1), (y0, y1)) in enumerate(maps.levels[shown]):
            values[x0:x1, y0:y1] = maps.potential(shown, index)
        coarse[shown] = values
    return {
        "q": q,
        "q_next": q_next,
        "level": level,
        "lam": tuple(ip.lam),
        "ol": len(ip.ol),
        "position": robot.position,
        "labels": maps.label.copy(),
        "cd": op.cd,
        "wp": list(op.wp),
        "target": target,
        "computing_set": list(etm.computing_set),
        "chosen_coarse": etm.chosen_coarse,
        "coarse": coarse,
        "explored": maps.count("E"),
    }


def animate_epsilon_star(workspace, algorithm, frames, interval=120, gif_path=None, gif_every=1):
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize
    from matplotlib.patches import Patch, Rectangle

    maps = algorithm.maps
    width, height = maps.width, maps.height
    hidden = workspace.grid == 1
    half = algorithm.half_window
    levels = shown_levels(maps.L)
    bmax = float(maps.B.max())
    cmap = potential_cmap(bmax)
    extent = (-0.5, width - 0.5, -0.5, height - 0.5)
    xs = [frames[0]["lam"][0]] + [f["position"][0] for f in frames]
    ys = [frames[0]["lam"][1]] + [f["position"][1] for f in frames]

    def level0_image(labels):
        rgb = potential_rgb(level0_potentials(labels, maps.B), bmax, cmap)
        rgb[(labels == "U") & hidden] = HIDDEN_COLOR
        return rgb.transpose(1, 0, 2)

    fig = plt.figure(figsize=(15, 8.5))
    gs = fig.add_gridspec(3, 3, width_ratios=[1.7, 1, 1], height_ratios=[1, 1, 0.95], left=0.04,
                          right=0.92, top=0.95, bottom=0.12, wspace=0.2, hspace=0.35)
    ax = fig.add_subplot(gs[:, 0])
    slots = [(0, 1), (0, 2), (1, 1), (1, 2)]
    axt = fig.add_subplot(gs[2, 1:])
    axt.axis("off")

    def style(a):
        style_grid(a, width, height)

    image = ax.imshow(level0_image(frames[0]["labels"]), origin="lower", extent=extent)
    style(ax)
    trail, = ax.plot([], [], "-", color="tab:red", linewidth=1.2, zorder=3)
    window = Rectangle((0, 0), 1, 1, fill=False, edgecolor="tab:blue", linestyle="--", linewidth=1.5, zorder=4)
    ax.add_patch(window)
    dset = ax.scatter([], [], s=14, color="#0F6E56", zorder=5)
    wps = ax.scatter([], [], s=110, marker="s", facecolors="none", edgecolors="#534AB7", linewidths=1.8, zorder=6)
    tgt, = ax.plot([], [], "X", color="#534AB7", markersize=11, zorder=7)
    lam, = ax.plot([], [], "o", markerfacecolor="none", markeredgecolor="black", markersize=12, zorder=7)
    robot_dot, = ax.plot([], [], "o", color="#D85A30", markersize=9, zorder=8)
    endpoint_marker(ax, (xs[0], ys[0]), "S", "tab:green")
    end_artists = endpoint_marker(ax, (xs[-1], ys[-1]), "E", "tab:blue")
    ax.legend(handles=[
        Patch(color=cmap(0.6), label="U (potential B)"),
        Patch(color=EXPLORED_COLOR, label="E (0)"),
        Patch(color=POTENTIAL_BLUE, label="O / F (-1)"),
        Patch(color=HIDDEN_COLOR, label="hidden obstacle"),
    ], loc="upper center", bbox_to_anchor=(0.5, -0.04), ncol=4, fontsize=8, frameon=False)

    panels = {}
    for level, (r, c) in zip(levels, slots):
        a = fig.add_subplot(gs[r, c])
        img = a.imshow(np.zeros((height, width, 3)), origin="lower", extent=extent)
        style(a)
        dot, = a.plot([], [], "o", color="#D85A30", markersize=6)
        panels[level] = (a, img, dot)
    cax = fig.add_axes([0.94, 0.42, 0.012, 0.5])
    bar = fig.colorbar(ScalarMappable(norm=Normalize(-1, bmax), cmap=cmap), cax=cax)
    bar.set_label("potential")
    bar.set_ticks(sorted({-1, 0} | {int(t) for t in np.linspace(0, bmax, 6)}))
    coarse_patches = []
    text = axt.text(0, 1, "", va="top", ha="left", family="monospace", fontsize=9.5, transform=axt.transAxes)

    def update(i):
        f = frames[i]
        image.set_data(level0_image(f["labels"]))
        for artist in end_artists:
            artist.set_visible(i == len(frames) - 1)
        trail.set_data(xs[:i + 2], ys[:i + 2])
        robot_dot.set_data([f["position"][0]], [f["position"][1]])
        lam.set_data([f["lam"][0]], [f["lam"][1]])
        show_window = f["q"] == "CP0"
        window.set_visible(show_window)
        if show_window:
            window.set_xy((f["lam"][0] - half - 0.5, f["lam"][1] - half - 0.5))
            window.set_width(2 * half + 1)
            window.set_height(2 * half + 1)
        level0_set = f["computing_set"] if f["level"] == 0 else []
        dset.set_offsets(np.array(level0_set, dtype=float).reshape(-1, 2))
        wps.set_offsets(np.array(f["wp"], dtype=float).reshape(-1, 2))
        tgt.set_data(*(([f["target"][0]], [f["target"][1]]) if f["target"] else ([], [])))
        ax.set_title(f"Level 0  |  k = {i}  |  state {f['q']}")

        for patch in coarse_patches:
            patch.remove()
        coarse_patches.clear()
        for level, (a, img, dot) in panels.items():
            img.set_data(potential_rgb(f["coarse"][level], bmax, cmap).transpose(1, 0, 2))
            dot.set_data([f["position"][0]], [f["position"][1]])
            is_head = f["level"] == level
            a.set_title(f"Level {level} of {maps.L}" + ("  <- head" if is_head else ""),
                        color="tab:red" if is_head else "black", fontsize=10)
            for spine in a.spines.values():
                spine.set_edgecolor("tab:red" if is_head else "black")
                spine.set_linewidth(2.5 if is_head else 0.8)
            if is_head:
                rects = maps.levels[level]
                for index in f["computing_set"]:
                    (x0, x1), (y0, y1) = rects[index]
                    coarse_patches.append(a.add_patch(Rectangle((x0 - 0.5, y0 - 0.5), x1 - x0, y1 - y0,
                                                                fill=False, edgecolor="#0F6E56", linewidth=2)))
                if f["chosen_coarse"] is not None:
                    (x0, x1), (y0, y1) = rects[f["chosen_coarse"]]
                    coarse_patches.append(a.add_patch(Rectangle((x0 - 0.5, y0 - 0.5), x1 - x0, y1 - y0,
                                                                fill=False, edgecolor="#534AB7", linewidth=3)))

        wp = f["wp"]
        wp_text = ", ".join(str(c) for c in wp[:4]) + (f" ... (+{len(wp) - 4})" if len(wp) > 4 else "")
        text.set_text("\n".join([
            f"k            {i} / {len(frames) - 1}",
            f"q            {f['q']}  ->  {f['q_next']}",
            f"head level   {f['level']}   (levels shown: {', '.join(map(str, levels)) or 'none'})",
            f"input i_p1   lambda = {f['lam']}, ol = {f['ol']} cell(s)",
            f"output       {OUTPUT_NAMES.get(f['cd'], f['cd'])}",
            f"wp           {wp_text or 'empty'}",
            f"Eq. 5 pick   {f['target'] if f['target'] else '-'}",
            f"|D|          {len(f['computing_set'])}",
            f"robot now    {f['position']}",
            f"explored     {f['explored']} cells",
            "",
            "Play / Next / Prev, or keys: space, left/right, home/end",
        ]))
        return []

    show, state, controls = attach_player(fig, len(frames), update, interval, gif_path, gif_every,
                                          slider_box=(0.32, 0.035, 0.58, 0.03))
    fig.eps_controls = controls
    fig.eps_show = show
    fig.eps_state = state
    fig.eps_end = end_artists
    return fig


BA_COVERED = (0.78, 0.94, 0.78)
BA_KNOWN_FREE = (1.0, 1.0, 1.0)
BA_UNKNOWN = (0.94, 0.94, 0.94)
BA_OBSTACLE = (0.27, 0.27, 0.25)
BA_PHASES = {
    "bm_start": "start a new BM",
    "bm": "BM: boustrophedon motion (N, S, E, W)",
    "critical": "critical point: list L (Eq. 6, 7)",
    "plan": "best point (Eq. 9), A* then A*SPT",
    "follow": "follow the A*SPT path",
    "done": "L is empty: coverage complete",
}


class BAStarRecorder:
    def __init__(self, simulator, robot):
        self.simulator = simulator
        self.robot = robot
        self.frames = []
        self.regions = []
        self.astar_paths = []
        self.spt_paths = []
        self.follow_progress = 0
        self.L = []
        self.best = None

    def world(self, cell):
        return tuple(self.simulator.to_world(cell, self.robot.start))

    def __call__(self, kind, robot, model, info):
        from robot.robot import FREE, OBSTACLE
        if kind == "bm_start":
            self.regions.append([self.world(robot.position)])
            self.L, self.best = [], None
        elif kind == "bm":
            self.regions[-1].append(self.world(robot.position))
        elif kind == "critical":
            self.L = [self.world(c) for c in info["L"]]
        elif kind == "plan":
            self.best = self.world(info["best"])
            self.astar_paths.append([self.world(c) for c in info["astar"]])
            self.spt_paths.append([self.world(c) for c in info["spt"]])
            self.follow_progress = 1
        elif kind == "follow":
            self.follow_progress += 1
        self.frames.append({
            "kind": kind,
            "n": len(self.regions),
            "position": self.world(robot.position),
            "covered": frozenset(self.world(c) for c in model.model_M),
            "free": frozenset(self.world(c) for c, v in model.cells.items() if v == FREE),
            "obstacles": frozenset(self.world(c) for c, v in model.cells.items() if v == OBSTACLE),
            "region_lengths": tuple(len(r) for r in self.regions),
            "paths": len(self.spt_paths),
            "follow_progress": self.follow_progress,
            "L": list(self.L),
            "best": self.best,
        })


def ba_star_image(workspace, frame):
    image = np.empty((workspace.width, workspace.height, 3))
    image[:] = BA_UNKNOWN
    image[workspace.grid == 1] = HIDDEN_COLOR
    for group, color in (("free", BA_KNOWN_FREE), ("obstacles", BA_OBSTACLE), ("covered", BA_COVERED)):
        for x, y in frame[group]:
            if 0 <= x < workspace.width and 0 <= y < workspace.height:
                image[x, y] = color
    return image.transpose(1, 0, 2)


def animate_ba_star(workspace, recorder, interval=120, gif_path=None, gif_every=1):
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from navigation.geometry import distance

    frames = recorder.frames
    width, height = workspace.width, workspace.height
    extent = (-0.5, width - 0.5, -0.5, height - 0.5)
    colors = list(plt.cm.tab10.colors) + list(plt.cm.Dark2.colors)

    fig = plt.figure(figsize=(13, 8))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.6, 1], left=0.04, right=0.97, top=0.94,
                          bottom=0.14, wspace=0.1)
    ax = fig.add_subplot(gs[0])
    axt = fig.add_subplot(gs[1])
    axt.axis("off")
    image = ax.imshow(ba_star_image(workspace, frames[0]), origin="lower", extent=extent)
    style_grid(ax, width, height)
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])
    robot_dot, = ax.plot([], [], "o", color="#D85A30", markersize=9, zorder=8)
    axt.legend(handles=[
        Patch(color=BA_COVERED, label="covered (model M)"),
        Patch(facecolor=BA_KNOWN_FREE, edgecolor="gray", label="sensed free"),
        Patch(color=BA_UNKNOWN, label="unknown"),
        Patch(color=BA_OBSTACLE, label="obstacle"),
        Patch(color=HIDDEN_COLOR, label="hidden obstacle"),
        Line2D([], [], color=colors[0], linewidth=1.8, label="BM region n"),
        Line2D([], [], color="black", marker="*", linewidth=1.6, label="A*SPT path"),
        Line2D([], [], color="gray", linestyle=":", linewidth=1.2, label="raw A* path"),
        Line2D([], [], color="#534AB7", marker="x", linestyle="none", label="L"),
        Line2D([], [], color="#534AB7", marker="*", markersize=12, linestyle="none", label="best point"),
    ], loc="lower left", ncol=2, fontsize=9, frameon=False)
    text = axt.text(0, 0.95, "", va="top", ha="left", family="monospace", fontsize=10, transform=axt.transAxes)
    dynamic = []

    def update(i):
        f = frames[i]
        image.set_data(ba_star_image(workspace, f))
        for artist in dynamic:
            artist.remove()
        dynamic.clear()

        for n, length in enumerate(f["region_lengths"]):
            cells = recorder.regions[n][:length]
            color = colors[n % len(colors)]
            pts = np.array(cells)
            if len(cells) > 1:
                dynamic.extend(ax.plot(pts[:, 0], pts[:, 1], "-", color=color, linewidth=1.8, zorder=3))
            dynamic.extend(endpoint_marker(ax, cells[0], f"S{n + 1}", color, size=18, fontsize=7))
            if n + 1 < f["n"] or f["kind"] not in ("bm_start", "bm"):
                dynamic.extend(endpoint_marker(ax, cells[-1], f"E{n + 1}", color, size=18, fontsize=7))

        for p in range(f["paths"]):
            pts = np.array(recorder.spt_paths[p])
            if p == f["paths"] - 1 and f["kind"] in ("plan", "follow"):
                dynamic.extend(ax.plot(pts[:, 0], pts[:, 1], "--", color="black", linewidth=1, zorder=4))
                done = pts[:f["follow_progress"]]
                if len(done) > 1:
                    dynamic.extend(ax.plot(done[:, 0], done[:, 1], "-*", color="black",
                                           linewidth=1.6, markersize=7, zorder=5))
                if f["kind"] == "plan":
                    raw = np.array(recorder.astar_paths[p])
                    dynamic.extend(ax.plot(raw[:, 0], raw[:, 1], ":", color="gray", linewidth=1.2, zorder=4))
            else:
                dynamic.extend(ax.plot(pts[:, 0], pts[:, 1], "-*", color="black",
                                       linewidth=1.6, markersize=7, zorder=5))

        if f["kind"] in ("critical", "plan") and f["L"]:
            L = np.array(f["L"])
            dynamic.append(ax.scatter(L[:, 0], L[:, 1], marker="x", color="#534AB7", s=30, zorder=6))
        if f["best"] is not None and f["kind"] in ("plan", "follow"):
            dynamic.extend(ax.plot([f["best"][0]], [f["best"][1]], "*", color="#534AB7", markersize=16,
                                   markeredgecolor="white", zorder=7))
        robot_dot.set_data([f["position"][0]], [f["position"][1]])
        ax.set_title(f"BA*  |  k = {i}  |  BM {f['n']}  |  {f['kind']}")

        path_text = "-"
        if f["paths"]:
            spt = recorder.spt_paths[f["paths"] - 1]
            length = sum(distance(a, b) for a, b in zip(spt, spt[1:]))
            path_text = f"{len(spt)} waypoints, {length:.2f} cells"
        text.set_text("\n".join([
            f"k              {i} / {len(frames) - 1}",
            f"phase          {BA_PHASES[f['kind']]}",
            f"BM run         {f['n']}",
            f"robot          {f['position']}",
            f"covered |M|    {len(f['covered'])} tiles",
            f"|L|            {len(f['L']) if f['kind'] in ('critical', 'plan') else '-'}",
            f"best point     {f['best'] if f['best'] is not None else '-'}",
            f"last A*SPT     {path_text}",
            f"backtrackings  {f['paths']}",
            "",
            "Play / Next / Prev, or keys:",
            "space, left/right, home/end",
        ]))
        return []

    show, state, controls = attach_player(fig, len(frames), update, interval, gif_path, gif_every,
                                          slider_box=(0.32, 0.035, 0.6, 0.03))
    fig.ba_controls = controls
    fig.ba_show = show
    fig.ba_state = state
    return fig


def draw_offline_bcd(workspace, simulator, result, title="", ax=None):
    """Offline BCD (like the BA* paper's Fig. 9): each region filled in its own
    light colour and numbered in visiting order; the zigzag inside each region
    as a coloured line; trips between regions as black -*- lines."""
    ax = draw_grid(workspace, ax=ax, title=title)
    colors = plt.cm.tab20.colors
    fill = np.full((workspace.width, workspace.height, 4), 0.0)
    for region in result.regions:
        r, g, b = colors[region.index % len(colors)]
        for x, y in region.cells():
            fill[x, y] = (r, g, b, 0.35)
    ax.imshow(fill.transpose(1, 0, 2), origin="lower",
              extent=(-0.5, workspace.width - 0.5, -0.5, workspace.height - 0.5), zorder=2)

    for n, (index, cells, path) in enumerate(zip(result.order, result.sweeps, result.transitions), 1):
        color = colors[index % len(colors)]
        if len(path) > 1:
            pts = np.array(path)
            ax.plot(pts[:, 0], pts[:, 1], "-*", color="black", linewidth=1.0, markersize=5, zorder=4)
        pts = np.array(cells)
        ax.plot(pts[:, 0], pts[:, 1], "-", color=color, linewidth=1.6, zorder=3)
        cx, cy = np.mean(result.regions[index].cells(), axis=0)
        ax.text(cx, cy, str(n), fontsize=8, fontweight="bold", ha="center", va="center",
                color="black", zorder=5,
                bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor=color, alpha=0.85))
    endpoint_marker(ax, simulator.trace[0], "S", "tab:green")
    endpoint_marker(ax, simulator.trace[-1], "E", "tab:blue")
    return ax


def draw_c_star(workspace, simulator, result, title="", ax=None, robot_start=(0, 0)):
    """C*: the robot's trajectory, the final Rapidly Covering Graph (edges in gray,
    Open nodes green, Closed nodes gray, link/safety-net nodes as diamonds),
    dead-end escape paths as black -*- and coverage-hole tours in orange."""
    ax = draw_grid(workspace, ax=ax, title=title, visited=simulator.visited)
    to_world = lambda c: simulator.to_world(c, robot_start)
    pts = np.array(simulator.trace)
    ax.plot(pts[:, 0], pts[:, 1], "-", color="tab:red", linewidth=1.0, zorder=3)

    rcg = result.rcg
    for a, neighbours in rcg.edges.items():
        for b in neighbours:
            if a < b:
                (x1, y1), (x2, y2) = to_world(a), to_world(b)
                ax.plot([x1, x2], [y1, y2], "-", color="gray", linewidth=0.5, alpha=0.6, zorder=4)
    for cell, node in rcg.nodes.items():
        x, y = to_world(cell)
        ax.plot(x, y, "D" if node.is_link else "o", markersize=3.5, zorder=5,
                color="tab:green" if node.state == "open" else "dimgray")

    for path in result.escapes:
        p = np.array([to_world(c) for c in path])
        ax.plot(p[:, 0], p[:, 1], "-*", color="black", linewidth=1.0, markersize=5, zorder=6)
    for route in result.holes:
        p = np.array([to_world(c) for c in route])
        ax.plot(p[:, 0], p[:, 1], "-", color="tab:orange", linewidth=2.0, zorder=6)
    endpoint_marker(ax, pts[0], "S", "tab:green")
    endpoint_marker(ax, pts[-1], "E", "tab:blue")
    return ax
