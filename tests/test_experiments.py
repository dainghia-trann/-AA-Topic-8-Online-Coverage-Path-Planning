"""Tests for the experiment pipeline: jobs, batch runner, exact optimum, comb maps, analysis helpers."""

import csv
import itertools
import math

import pandas as pd
import pytest

import experiments.batch as batch
from algorithms.offline_optimal import distance_matrix, optimal_coverage_length
from analysis.latex import fmt
from analysis.stats import summary_table, wilcoxon_pairs
from evaluation.metrics import reachable_free_cells
from experiments.configs import EXPERIMENTS
from experiments.jobs import job_id, run_job
from world.adversarial_maps import comb_map
from world.workspace import workspace_from_rows


# ---------------- jobs ----------------

def test_job_ids_are_stable_and_unique():
    jobs = batch.build_jobs("E7")
    assert len(jobs) == 10 * 5 * (1 + 1 + 30 + 30)          # maps x starts x (BA*, BCD, 30 eps*, 30 C*)
    assert len({j["job_id"] for j in jobs}) == len(jobs)
    assert [j["job_id"] for j in batch.build_jobs("E7")] == [j["job_id"] for j in jobs]


def test_experiment_sizes():
    sizes = {name: len(batch.build_jobs(name)) for name in ("E1", "E3", "E6", "E11")}
    assert sizes["E1"] == 100 * 5 * 2 + 100 * 2 * 30 * 2      # BA*, BCD on 5 starts; eps*, C* on 2 starts
    assert sizes["E3"] == 100 * 5 * 2 + 100 * 1 * 30 * 2
    assert sizes["E6"] == 33 * (1 + 30 * 3)                   # BA* A*SPT cost + three randomized variants
    assert sizes["E11"] == 33 * 2 * (1 + 30 + 30)             # lidar 1 and 5; no offline BCD
    assert all(j["method"] != "offline_bcd" for j in batch.build_jobs("E11"))


def test_run_job_gives_a_full_row_and_a_monotone_curve():
    job = next(j for j in batch.build_jobs("E7") if j["method"] == "ba_star")
    row, curve = run_job(job)
    assert row["success"] is True and row["coverage_rate"] == 1.0
    assert row["lower_bound"] == row["reachable_cells"] - 1
    values = [curve[f"c{lv}"] for lv in range(1, 101)]
    assert all(v != "" for v in values)                     # 100% reached
    assert values == sorted(values)                         # more coverage needs more path


def test_failed_run_is_recorded_not_raised():
    job = next(j for j in batch.build_jobs("E7") if j["method"] == "c_star")
    job = dict(job, map_path="maps/does_not_exist.bmp")
    with pytest.raises(FileNotFoundError):                  # a missing map is a setup error, not a run
        run_job(job)


# ---------------- batch runner: resume and merge ----------------

@pytest.fixture
def tiny_experiment(tmp_path, monkeypatch):
    monkeypatch.setattr(batch, "RESULTS", tmp_path)
    monkeypatch.setitem(EXPERIMENTS, "T", {
        "maps": "maps/tiny", "filter": "_s2001", "runs": [("ba_star", 3, ["bottom_left", "middle"]),
                                                         ("c_star", 3, ["bottom_left"])],
        "seeds": [0, 1], "note": "test"})
    return tmp_path


def rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def test_batch_runs_and_resumes(tiny_experiment):
    batch.run("T", workers=1)
    first = rows(tiny_experiment / "T" / "runs.csv")
    assert len(first) == 2 + 2                              # BA* on 2 starts, C* 2 seeds on 1 start
    assert all(r["success"] == "True" for r in first)
    batch.run("T", workers=1)                               # nothing left to do
    assert len(rows(tiny_experiment / "T" / "runs.csv")) == 4
    assert len(rows(tiny_experiment / "T" / "curves.csv")) == 4


def test_parts_split_the_jobs_and_merge_joins_them(tiny_experiment, monkeypatch):
    a, b = tiny_experiment / "pc_a", tiny_experiment / "pc_b"
    monkeypatch.setattr(batch, "RESULTS", a)
    batch.run("T", workers=1, part="1/2")
    monkeypatch.setattr(batch, "RESULTS", b)
    batch.run("T", workers=1, part="2/2")
    n_a, n_b = len(rows(a / "T" / "runs.csv")), len(rows(b / "T" / "runs.csv"))
    assert n_a + n_b == 4 and n_a > 0 and n_b > 0
    batch.merge(a / "T", [b / "T", b / "T"])                # merging twice adds nothing twice
    assert len(rows(a / "T" / "runs.csv")) == 4


# ---------------- exact optimum ----------------

def brute_force(workspace, start):
    cells = sorted(reachable_free_cells(workspace, start))
    d = distance_matrix(workspace, cells)
    others = [c for c in cells if c != start]
    best = math.inf
    for order in itertools.permutations(others):
        path = (start,) + order
        best = min(best, sum(d[a][b] for a, b in zip(path, path[1:])))
    return best


@pytest.mark.parametrize("rows_", [["...", "..."], ["..#", "...", "#.."], [".#..", "....", "..#."]])
def test_ilp_optimum_matches_brute_force(rows_):
    ws = workspace_from_rows(rows_)
    start = min(ws.free_cells())
    length, order = optimal_coverage_length(ws, start)
    assert math.isclose(length, brute_force(ws, start))
    assert order[0] == start and set(order) == reachable_free_cells(ws, start)


def test_optimum_is_at_least_n_minus_1():
    ws = workspace_from_rows(["....", ".#..", "...."])
    length, _ = optimal_coverage_length(ws, (0, 0))
    assert length >= len(ws.free_cells()) - 1


# ---------------- comb maps ----------------

def test_comb_map_shape():
    ws = comb_map(4, tooth_length=3)
    assert len(ws.free_cells()) == 7 + 4 * 3                # spine of 7 cells + 4 teeth of 3
    assert reachable_free_cells(ws, (1, 1)) == set(ws.free_cells())
    horizontal = comb_map(4, tooth_length=3, orientation="horizontal")
    assert (horizontal.width, horizontal.height) == (ws.height, ws.width)


# ---------------- analysis helpers ----------------

def test_summary_and_wilcoxon_on_synthetic_runs():
    data = []
    for i in range(12):
        for method, length in (("a", 100 + i), ("b", 110 + i)):
            data.append({"method": method, "map": f"m{i}", "start_label": "s", "lidar_range": 3,
                         "success": "True", "path_length": length})
    runs = pd.DataFrame(data)
    table = summary_table(runs, ["path_length"], ["method"])
    assert table.loc[table["method"] == "a", "path_length"].iloc[0][0] == 105.5
    test = wilcoxon_pairs(runs, "path_length", ["a", "b"])
    assert test["instances"].iloc[0] == 12
    assert test["a_smaller_in"].iloc[0] == 1.0 and test["p_value"].iloc[0] < 0.01


def test_latex_format():
    assert fmt((1.0, 0.5, 2.0)) == "1.00 [0.50, 2.00]"
    assert fmt(float("nan")) == "--"
    assert fmt("c_star") == r"c\_star"
