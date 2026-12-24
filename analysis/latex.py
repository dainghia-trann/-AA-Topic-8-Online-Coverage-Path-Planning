"""Write small LaTeX tables (booktabs) without extra dependencies."""

import math


def fmt(value, digits=2):
    """Number -> text; (median, q1, q3) -> 'median [q1, q3]'; NaN -> '--'."""
    if isinstance(value, tuple):
        med, q1, q3 = value
        if any(isinstance(v, float) and math.isnan(v) for v in value):
            return "--"
        return f"{med:.{digits}f} [{q1:.{digits}f}, {q3:.{digits}f}]"
    if isinstance(value, float):
        if math.isnan(value):
            return "--"
        if value != 0 and abs(value) < 10 ** -digits:
            return f"{value:.1e}"
        return f"{value:.{digits}f}"
    return str(value).replace("_", r"\_").replace("%", r"\%")


def write_table(df, path, caption, label, digits=2, headers=None):
    """Save DataFrame `df` as a LaTeX table at `path` (to be \\input in the report)."""
    cols = list(df.columns)
    head = [fmt(headers.get(c, c)) if headers else fmt(c) for c in cols]
    lines = [r"\begin{table}[ht]", r"\centering", r"\small",
             r"\begin{tabular}{" + "l" * len(cols) + "}", r"\toprule",
             " & ".join(head) + r" \\", r"\midrule"]
    for _, row in df.iterrows():
        lines.append(" & ".join(fmt(row[c], digits) for c in cols) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", rf"\caption{{{caption}}}", rf"\label{{{label}}}", r"\end{table}"]
    path.write_text("\n".join(lines) + "\n")
