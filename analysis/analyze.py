"""Make the report's tables (.tex + .csv) and figures (.pdf) from the batch results.

From the project root, after the runs:
    python -m analysis.analyze E1            # also covers E2 (coverage over time) and E9 (starts)
    python -m analysis.analyze E3 E4 E6 E7 E8 E11
    python -m analysis.analyze all --out ../Report/generated

Every table is saved twice: <name>.tex (for \\input in the report) and
<name>.csv (to read the exact numbers). Figures are PDF (sharp at any zoom).
Values are "median [Q1, Q3]" over successful runs; failed runs are counted
separately. Comparisons between methods use per-instance medians (see
analysis/stats.py) and the Wilcoxon signed-rank test.
"""

import argparse
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analysis.latex import write_table
from analysis.stats import mann_whitney, median_iqr, summary_table, wilcoxon_pairs
from experiments.methods import MAIN_METHODS

RESULTS = Path(os.environ.get("OCPP_RESULTS", "results"))   # same folder as experiments.batch
QUALITY = ["coverage_rate", "path_length", "path_ratio", "turns", "turn_angle_deg", "overlap",
           "completion_time_s", "energy"]
COMPUTE = ["computation_time_s", "step_time_median_s", "step_time_max_s"]
TESTED = ["path_length", "turns", "overlap", "completion_time_s", "computation_time_s"]
NAMES = {"ba_star": "BA*", "epsilon_star": "eps*", "c_star": "C*", "offline_bcd": "Offline BCD",
         "ba_star_astar_cost": "BA* (A*SPT cost)", "epsilon_star_astar": "eps* (A* escapes)",
         "c_star_no_prune": "C* (no pruning)", "c_star_no_holes": "C* (no holes)"}
HEADERS = {"path_length": "Length", "path_ratio": "Length / (N-1)", "turn_angle_deg": "Turn angle",
           "completion_time_s": "Time [s]", "computation_time_s": "CPU [s]", "coverage_rate": "Coverage",
           "step_time_median_s": "Step med. [s]", "step_time_max_s": "Step max [s]"}


def load(name):
    path = RESULTS / name / "runs.csv"
    if not path.exists():
        raise SystemExit(f"{path} not found: run python -m experiments.batch {name} first")
    runs = pd.read_csv(path)
    runs["success"] = runs["success"].astype(str)
    runs["path_ratio"] = runs["path_length"] / runs["lower_bound"].clip(lower=1)
    return runs


def save(df, out, name, caption, digits=2):
    df = df.copy()
    if "method" in df:
        df["method"] = df["method"].map(lambda m: NAMES.get(m, m))
    flat = pd.DataFrame(index=df.index)                 # CSV: (median, q1, q3) -> three columns
    for col in df.columns:
        if df[col].map(lambda v: isinstance(v, tuple)).any():
            for i, part in enumerate(("median", "q1", "q3")):
                flat[f"{col}_{part}"] = df[col].map(lambda v: float(v[i]) if isinstance(v, tuple) else np.nan)
        else:
            flat[col] = df[col]
    flat.to_csv(out / f"{name}.csv", index=False)
    write_table(df, out / f"{name}.tex", caption, f"tab:{name}", digits, HEADERS)


def figure(out, name):
    plt.tight_layout()
    plt.savefig(out / f"{name}.pdf")
    plt.close()


# ---------------------------------------------------------------------------
def analyze_E1(out):
    runs = load("E1")
    methods = [m for m in MAIN_METHODS if m in set(runs["method"])]
    save(summary_table(runs, QUALITY, ["density", "method"]), out, "E1_quality",
         "E1: path quality on the main maps (median [Q1, Q3])")
    save(summary_table(runs, COMPUTE, ["density", "method"]), out, "E1_compute",
         "E1: computation per run and per step (median [Q1, Q3])", digits=4)
    tests = pd.concat([wilcoxon_pairs(runs, m, methods) for m in TESTED], ignore_index=True)
    save(tests, out, "E1_wilcoxon", "E1: paired Wilcoxon signed-rank tests (per-instance medians)", digits=4)

    densities = sorted(runs["density"].dropna().unique())
    ok = runs[runs["success"] == "True"]
    fig, axes = plt.subplots(1, len(densities), figsize=(4 * len(densities), 3.5), sharey=True)
    for ax, dens in zip(np.atleast_1d(axes), densities):
        data = [ok[(ok["density"] == dens) & (ok["method"] == m)]["path_ratio"] for m in methods]
        ax.boxplot(data, showfliers=False)
        ax.set_xticks(range(1, len(methods) + 1), [NAMES[m] for m in methods], rotation=20)
        ax.set_title(f"{int(dens)}% obstacles")
    np.atleast_1d(axes)[0].set_ylabel("path length / (N - 1)")
    figure(out, "E1_path_ratio_box")
    analyze_E2(out, runs, methods)
    analyze_E9(out, runs, methods)


def analyze_E2(out, runs, methods):
    """Coverage over time: median path length (in units of N - 1) needed to reach each coverage level."""
    curves = pd.read_csv(RESULTS / "E1" / "curves.csv")
    data = runs[runs["success"] == "True"][["job_id", "method", "lower_bound"]].merge(curves, on="job_id")
    levels = list(range(1, 101))
    plt.figure(figsize=(5.5, 4))
    milestones = []
    for m in methods:
        sub = data[data["method"] == m]
        lengths = [(sub[f"c{lv}"] / sub["lower_bound"]).median() for lv in levels]
        plt.plot(lengths, levels, label=NAMES[m])
        milestones.append({"method": m, **{f"to {lv}%": median_iqr(sub[f"c{lv}"] / sub["lower_bound"])
                                          for lv in (50, 90, 95, 100)}})
    plt.plot([0, 1], [0, 100], "k:", linewidth=1, label="ideal (1 new cell per cell driven)")
    plt.xlabel("path length / (N - 1)")
    plt.ylabel("coverage [%]")
    plt.legend(fontsize=8)
    figure(out, "E2_coverage_over_time")
    save(pd.DataFrame(milestones), out, "E2_milestones",
         "E2: path length (in units of N - 1) needed to reach a coverage level")


def analyze_E9(out, runs, methods):
    """Start sensitivity: results per start label."""
    save(summary_table(runs, ["path_ratio", "overlap"], ["method", "start_label"]), out, "E9_starts",
         "E9: results per start position (median [Q1, Q3])")


def analyze_E3(out):
    indoor = load("E3")
    save(summary_table(indoor, QUALITY + COMPUTE, ["method"]), out, "E3_indoor",
         "E3: results on the indoor (HouseExpo) maps (median [Q1, Q3])")
    methods = [m for m in MAIN_METHODS if m in set(indoor["method"])]
    tests = pd.concat([wilcoxon_pairs(indoor, m, methods) for m in TESTED], ignore_index=True)
    save(tests, out, "E3_wilcoxon", "E3: paired Wilcoxon tests on the indoor maps", digits=4)
    if (RESULTS / "E1" / "runs.csv").exists():
        main = load("E1")
        rows = [{"method": m,
                 "random": median_iqr(main[(main["method"] == m) & (main["success"] == "True")]["path_ratio"]),
                 "indoor": median_iqr(indoor[(indoor["method"] == m) & (indoor["success"] == "True")]["path_ratio"]),
                 "p_value (Mann-Whitney)": mann_whitney(main[main["method"] == m]["path_ratio"],
                                                        indoor[indoor["method"] == m]["path_ratio"])}
                for m in methods]
        save(pd.DataFrame(rows), out, "E3_random_vs_indoor",
             "E3: path length / (N - 1) on random vs indoor maps", digits=3)


def analyze_E4(out):
    runs = load("E4")
    ok = runs[runs["success"] == "True"]
    methods = [m for m in MAIN_METHODS if m in set(ok["method"])]
    rows = []
    plt.figure(figsize=(5.5, 4))
    for m in methods:
        sub = ok[ok["method"] == m].groupby("reachable_cells")["computation_time_s"].median()
        sub = sub[sub > 0]
        if len(sub) >= 2:
            slope, intercept = np.polyfit(np.log(sub.index), np.log(sub.values), 1)
            plt.loglog(sub.index, sub.values, "o-", label=f"{NAMES[m]} (slope {slope:.2f})")
            rows.append({"method": m, "fitted slope": slope, "sizes": len(sub)})
    plt.xlabel("reachable free cells N")
    plt.ylabel("computation time per run [s]")
    plt.legend(fontsize=8)
    figure(out, "E4_runtime_loglog")
    save(pd.DataFrame(rows), out, "E4_slopes", "E4: fitted log-log slope of computation time vs N", digits=2)
    save(summary_table(runs, COMPUTE + ["peak_memory_mb"], ["width", "method"]), out, "E4_scaling",
         "E4: computation time, time per step and peak memory per map size (median [Q1, Q3])", digits=4)


def analyze_E6(out):
    abl = load("E6")
    if not (RESULTS / "E1" / "runs.csv").exists():
        raise SystemExit("E6 is compared with E1 (lidar 3, bottom_left): run E1 first")
    main = load("E1")
    maps = set(abl["map"])
    base = main[main["map"].isin(maps) & (main["start_label"] == "bottom_left")]
    both = pd.concat([base, abl], ignore_index=True)
    pairs = [("ba_star", "ba_star_astar_cost"), ("epsilon_star", "epsilon_star_astar"),
             ("c_star", "c_star_no_prune"), ("c_star", "c_star_no_holes")]
    tests = []
    for a, b in pairs:
        sub = both[both["method"].isin([a, b]) & (both["lidar_range"] == 3)]
        for metric in TESTED:
            tests.append(wilcoxon_pairs(sub, metric, [a, b]))
    save(pd.concat(tests, ignore_index=True), out, "E6_ablations",
         "E6: design-choice ablations (paired Wilcoxon, 20% density maps, bottom-left start)", digits=4)
    save(summary_table(both, QUALITY + COMPUTE, ["method"]), out, "E6_summary",
         "E6: all ablation variants (median [Q1, Q3])")


def analyze_E11(out):
    """Sensor range: lidar 1 and 5 (E11) against lidar 3 (E1, same maps and start)."""
    rng = load("E11")
    if not (RESULTS / "E1" / "runs.csv").exists():
        raise SystemExit("E11 is compared with E1 (lidar 3, bottom_left): run E1 first")
    main = load("E1")
    base = main[main["map"].isin(set(rng["map"])) & (main["start_label"] == "bottom_left")
                & main["method"].isin(set(rng["method"]))]
    both = pd.concat([base, rng], ignore_index=True)
    save(summary_table(both, QUALITY + COMPUTE, ["method", "lidar_range"]), out, "E11_summary",
         "E11: results per lidar range (median [Q1, Q3])")

    tests = []
    methods = [m for m in MAIN_METHODS if m in set(rng["method"])]
    for m in methods:
        sub = both[both["method"] == m].copy()
        sub["method"] = m + "_lidar" + sub["lidar_range"].astype(str)
        sub["lidar_range"] = 0                          # pair the ranges on the same (map, start)
        names = [f"{m}_lidar{r}" for r in (1, 3, 5)]
        for metric in TESTED:
            tests.append(wilcoxon_pairs(sub, metric, names))
    save(pd.concat(tests, ignore_index=True), out, "E11_wilcoxon",
         "E11: lidar ranges compared pairwise (paired Wilcoxon)", digits=4)

    ok = both[both["success"] == "True"]
    plt.figure(figsize=(5, 3.5))
    for m in methods:
        med = ok[ok["method"] == m].groupby("lidar_range")["path_ratio"].median()
        plt.plot(med.index, med.values, "o-", label=NAMES[m])
    plt.xticks([1, 3, 5])
    plt.xlabel("lidar range [cells]")
    plt.ylabel("path length / (N - 1)")
    plt.legend(fontsize=8)
    figure(out, "E11_lidar_range")


def analyze_E7(out):
    runs = load("E7")
    opt_path = RESULTS / "E7" / "optimum.csv"
    if not opt_path.exists():
        raise SystemExit(f"{opt_path} not found: run python -m experiments.exact_optimum first")
    opt = pd.read_csv(opt_path)[["map", "start_label", "optimal_length"]]
    data = runs[runs["success"] == "True"].merge(opt, on=["map", "start_label"])
    data["gap"] = data["path_length"] / data["optimal_length"] - 1
    rows = [{"method": m, "gap": median_iqr(data[data["method"] == m]["gap"]),
             "max gap": data[data["method"] == m]["gap"].max(),
             "below optimum": int((data[data["method"] == m]["gap"] < -1e-9).sum())}
            for m in MAIN_METHODS if m in set(data["method"])]
    lb = pd.read_csv(opt_path)
    rows.append({"method": "lower bound N - 1",
                 "gap": median_iqr(lb["lower_bound"] / lb["optimal_length"] - 1),
                 "max gap": (lb["lower_bound"] / lb["optimal_length"] - 1).min(), "below optimum": ""})
    save(pd.DataFrame(rows), out, "E7_optimality_gap",
         "E7: optimality gap (length / optimum - 1) on the tiny maps", digits=3)


def analyze_E8(out):
    runs = load("E8")
    ok = runs[runs["success"] == "True"].copy()
    ok["teeth"] = ok["map"].str.extract(r"_t(\d+)_").astype(int)
    ok["orientation"] = ok["map"].str.extract(r"comb_(\w+?)_t")
    bcd = ok[ok["method"] == "offline_bcd"].set_index(["map", "start_label"])["path_length"]
    ok["ratio_bcd"] = ok.apply(lambda r: r["path_length"] / bcd.get((r["map"], r["start_label"]), np.nan), axis=1)
    rows = []
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), sharey=True)
    for ax, orient in zip(axes, ["vertical", "horizontal"]):
        for m in [m for m in MAIN_METHODS if m != "offline_bcd"]:
            sub = ok[(ok["method"] == m) & (ok["orientation"] == orient)].groupby("teeth")["path_ratio"].median()
            ax.plot(sub.index, sub.values, "o-", label=NAMES[m])
            for teeth, val in sub.items():
                rows.append({"orientation": orient, "teeth": teeth, "method": m, "length / (N-1)": val,
                             "length / BCD": ok[(ok["method"] == m) & (ok["orientation"] == orient)
                                                & (ok["teeth"] == teeth)]["ratio_bcd"].median()})
        ax.set_title(f"{orient} comb")
        ax.set_xlabel("number of teeth")
    axes[0].set_ylabel("path length / (N - 1)")
    axes[0].legend(fontsize=8)
    figure(out, "E8_comb_ratio")
    save(pd.DataFrame(rows), out, "E8_competitive", "E8: online / offline length ratios on comb maps", digits=3)


ANALYSES = {"E1": analyze_E1, "E3": analyze_E3, "E4": analyze_E4, "E6": analyze_E6, "E11": analyze_E11,
            "E7": analyze_E7, "E8": analyze_E8}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("experiments", nargs="+", help="E1 E3 E4 E6 E7 E8 E11, or all")
    parser.add_argument("--out", default="results/report")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    names = list(ANALYSES) if args.experiments == ["all"] else args.experiments
    for name in names:
        try:
            ANALYSES[name](out)
            print(f"{name}: tables and figures saved in {out}")
        except SystemExit as missing:
            print(f"{name}: skipped ({missing})")


if __name__ == "__main__":
    main()
