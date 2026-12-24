"""Statistics helpers: medians with IQR, per-instance aggregation, Wilcoxon / Mann-Whitney.

Instance = (map, start, lidar range). Randomized methods (epsilon*, C*) have
30 runs (seeds) per instance; before two methods are compared, each method's
runs on an instance are reduced to their median, so every instance counts
once and the Wilcoxon signed-rank test is paired by instance.
"""

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, wilcoxon

INSTANCE = ["map", "start_label", "lidar_range"]


def median_iqr(series):
    """(median, first quartile, third quartile) of a numeric series."""
    s = pd.to_numeric(series, errors="coerce").dropna()
    if s.empty:
        return np.nan, np.nan, np.nan
    return s.median(), s.quantile(0.25), s.quantile(0.75)


def summary_table(runs, metrics, by):
    """One row per group in `by`: run count, failures and median [Q1, Q3] of each metric."""
    rows = []
    for key, group in runs.groupby(by, sort=True):
        key = key if isinstance(key, tuple) else (key,)
        row = dict(zip(by, key))
        ok = group[group["success"].astype(str) == "True"]
        row["runs"] = len(group)
        row["failed"] = len(group) - len(ok)
        for m in metrics:
            row[m] = median_iqr(ok[m])
        rows.append(row)
    return pd.DataFrame(rows)


def per_instance(runs, metric):
    """Median of `metric` over seeds, per (method, instance), successful runs only."""
    ok = runs[runs["success"].astype(str) == "True"].copy()
    ok[metric] = pd.to_numeric(ok[metric], errors="coerce")
    return ok.groupby(["method"] + INSTANCE)[metric].median()


def wilcoxon_pairs(runs, metric, methods):
    """Paired Wilcoxon signed-rank test for every pair of methods (per-instance medians)."""
    values = per_instance(runs, metric)
    rows = []
    for i, a in enumerate(methods):
        for b in methods[i + 1:]:
            if a not in values.index.get_level_values(0) or b not in values.index.get_level_values(0):
                continue
            pair = pd.concat([values.loc[a], values.loc[b]], axis=1, keys=[a, b]).dropna()
            if len(pair) < 2 or (pair[a] - pair[b]).abs().sum() == 0:
                p = np.nan
            else:
                p = wilcoxon(pair[a], pair[b]).pvalue
            rows.append({"metric": metric, "method_a": a, "method_b": b, "instances": len(pair),
                         "median_a": pair[a].median(), "median_b": pair[b].median(),
                         "a_smaller_in": float((pair[a] < pair[b]).mean()) if len(pair) else np.nan,
                         "p_value": p})
    return pd.DataFrame(rows)


def mann_whitney(x, y):
    """Two-sided Mann-Whitney U test between two independent samples."""
    x, y = pd.to_numeric(x, errors="coerce").dropna(), pd.to_numeric(y, errors="coerce").dropna()
    if len(x) < 2 or len(y) < 2:
        return np.nan
    return mannwhitneyu(x, y, alternative="two-sided").pvalue
