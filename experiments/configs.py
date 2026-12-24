"""Definitions of the experiments E1-E10 (see the experiment plan in the report).

Each experiment lists:
    maps:     folder with .bmp maps and starts.csv (from experiments/make_starts.py)
    runs:     list of (method, lidar range, starts) groups; starts = "all" or a list of
              start labels from starts.csv ("bottom_left", "middle", "random_1", ...)
    seeds:    seeds for randomized methods (deterministic methods always use seed 0);
              a dict {map width: seeds} gives different seeds per map size
    filter:   optional text a map file name must contain (e.g. "_r20_" = 20% density)
    memory:   True to also measure peak memory (one extra run per job, slower)
    note:     shown by `python -m experiments.batch --list`

E2 (coverage over time) and E9 (start sensitivity) need no runs of their own:
they are computed from E1's results. E5 (profiling) has its own script,
experiments/profile_methods.py; E7's exact optimum comes from
experiments/exact_optimum.py.
"""

from experiments.methods import MAIN_METHODS

MAIN_LIDAR = 3                     # lidar range of the main experiments (E6 compares 1 vs 3)
SEEDS = list(range(30))            # 30 runs per instance for randomized methods (Section 3.3)

EXPERIMENTS = {
    "E1": {
        "maps": "maps/main",
        "runs": [("ba_star", MAIN_LIDAR, "all"), ("offline_bcd", MAIN_LIDAR, "all"),
                 ("epsilon_star", MAIN_LIDAR, ["bottom_left", "middle"]),
                 ("c_star", MAIN_LIDAR, ["bottom_left", "middle"])],
        "seeds": SEEDS,
        "note": "main comparison: 100 random 40x40 maps; BA*, BCD on 5 starts, eps*, C* on 2 starts x 30 seeds",
    },
    "E3": {
        "maps": "maps/indoor",
        "runs": [("ba_star", MAIN_LIDAR, "all"), ("offline_bcd", MAIN_LIDAR, "all"),
                 ("epsilon_star", MAIN_LIDAR, ["bottom_left"]),
                 ("c_star", MAIN_LIDAR, ["bottom_left"])],
        "seeds": SEEDS,
        "note": "indoor HouseExpo maps; randomized methods on 1 start per map to save time",
    },
    "E4": {
        "maps": "maps/scaling",
        "runs": [(m, MAIN_LIDAR, ["bottom_left"]) for m in MAIN_METHODS],
        "seeds": {10: SEEDS, 20: SEEDS, 40: SEEDS, 80: list(range(5)), 160: [0]},
        "memory": True,
        "note": "scaling 10..160; run with fewer workers (e.g. --workers 2) for cleaner timing",
    },
    "E6": {
        "maps": "maps/main",
        "filter": "_r20_",
        "runs": [("ba_star_astar_cost", MAIN_LIDAR, ["bottom_left"]),
                 ("epsilon_star_astar", MAIN_LIDAR, ["bottom_left"]),
                 ("c_star_no_prune", MAIN_LIDAR, ["bottom_left"]),
                 ("c_star_no_holes", MAIN_LIDAR, ["bottom_left"])],
        "seeds": SEEDS,
        "note": "design-choice ablations on the 33 maps at 20% density (compared with E1 rows, bottom_left, lidar 3)",
    },
    "E11": {
        "maps": "maps/main",
        "filter": "_r20_",
        "runs": [(m, lidar, ["bottom_left"]) for lidar in (1, 5)
                 for m in ("ba_star", "epsilon_star", "c_star")],
        "seeds": SEEDS,
        "note": "sensor range: lidar 1 and 5 on the 33 maps at 20% density (lidar 3 comes from E1); "
                "offline BCD is left out because it does not use the lidar",
    },
    "E7": {
        "maps": "maps/tiny",
        "runs": [(m, MAIN_LIDAR, "all") for m in MAIN_METHODS],
        "seeds": SEEDS,
        "note": "tiny 6x6 maps; exact optimum from experiments/exact_optimum.py",
    },
    "E8": {
        "maps": "maps/adversarial",
        "runs": [(m, MAIN_LIDAR, ["bottom_left"]) for m in MAIN_METHODS],
        "seeds": SEEDS,
        "note": "comb maps of growing size (make them with experiments/make_adversarial_maps.py)",
    },
    "E10": {
        "maps": "maps/paper",
        "runs": [("ba_star", MAIN_LIDAR, ["bottom_left"])],
        "seeds": [0],
        "note": "BA* on grid copies of the paper's maps (put .bmp files + starts.csv in maps/paper)",
    },
}
