"""Re-verify every headline number in the paper against the result files.

The constants below are transcribed from the tables of main.tex, not computed.
The script recomputes each one from results/ and prints PASS or FAIL. A reader
who changes a number in the paper without re-running the pipeline, or re-runs
the pipeline without updating the paper, will see this script fail.

    PYTHONPATH=src python src/verify_core.py

History, and the reason this file is worth reading twice. An earlier version of
this script carried the numbers of a panel that was later re-pinned (commit
d14efc7, superseded by d713b9a). The results files and the paper were updated
together; this script was not, so it reported 5 of 37 checks passing against
data that in fact matched the manuscript exactly. The failure was in the
verifier, not in the result -- which is its own small lesson about trusting a
check that nobody runs. It is now regenerated from the manuscript's tables and
is run by build.sh.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
EXCLUDE = {"parkinsons", "sonar"}          # pilot overlap, pre-specified

PANELS = {"A": "multiplicity_panel.csv",
          "B": "multiplicity_panel_fixedval.csv",
          "C": "multiplicity_panel_singlefam.csv",
          "D": "multiplicity_panel_fixedval_singlefam.csv"}

# ---------------------------------------------------------------- Table 1 ----
# cell, rule, higher-at-small-n, mean difference, p, median rho, singleton share
TABLE_1 = [
    ("A", "top_3",    30, +0.0455, 1.9e-09, -0.914,  0.0),
    ("A", "top_5",    29, +0.0677, 1.0e-07, -0.943,  0.0),
    ("A", "eps_0.05", 20, +0.0108, 0.070,   -0.229, 17.1),
    ("A", "eps_0.01", 19, +0.0094, 0.015,   -0.600, 51.3),
    ("B", "top_3",    29, +0.0440, 5.6e-09, -0.943,  0.0),
    ("B", "top_5",    29, +0.0647, 1.3e-07, -0.943,  0.0),
    ("B", "eps_0.05", 18, +0.0100, 0.055,   -0.171, 18.9),
    ("B", "eps_0.01",  8, -0.0067, 0.0081,  +0.229, 46.6),
    ("C", "top_3",    27, +0.0256, 4.7e-08, -0.829,  0.0),
    ("C", "eps_0.05", 27, +0.0168, 3.5e-05, -0.514,  6.4),
    ("C", "eps_0.01", 26, +0.0138, 3.9e-07, -0.771, 30.1),
    ("D", "top_3",    27, +0.0184, 8.0e-08, -0.714,  0.0),
    ("D", "eps_0.05", 26, +0.0176, 1.1e-05, -0.771,  7.4),
    ("D", "eps_0.01", 19, +0.0039, 0.039,   -0.257, 26.2),
]

# ---------------------------------------------------------------- Table 2 ----
# cell, rule, higher-at-small-n, mean difference, p  -- on discrepancy
TABLE_2 = [
    ("A", "top_3",    30, +0.0418, 1.9e-09),
    ("A", "eps_0.01", 20, +0.0067, 0.043),
    ("B", "top_3",    30, +0.0397, 1.9e-09),
    ("B", "eps_0.01", 13, -0.0036, 0.135),
    ("C", "top_3",    27, +0.0241, 4.7e-08),
    ("C", "eps_0.01", 26, +0.0140, 1.0e-07),
    ("D", "top_3",    27, +0.0167, 1.3e-07),
    ("D", "eps_0.01", 18, +0.0040, 0.028),
]

# ---------------------------------------------------------------- Table 3 ----
DECOMPOSITION = {"observed": (-0.00669, 0.0081),
                 "collapse": (-0.00792, 2.4e-05),
                 "disagreement": (+0.00123, 0.70),
                 "q_small": 0.497, "q_large": 0.427,
                 "c_small": 0.1241, "c_large": 0.1247}

# ---------------------------------------------------------------- Table 4 ----
# cell, rule, q small, q large, collapse term, disagreement term, observed
TABLE_4 = [
    ("A", "eps_0.01", 0.501, 0.497, -0.0008, +0.0102, +0.0094),
    ("A", "eps_0.05", 0.200, 0.153, -0.0105, +0.0213, +0.0108),
    ("B", "eps_0.01", 0.497, 0.427, -0.0079, +0.0012, -0.0067),
    ("B", "eps_0.05", 0.204, 0.167, -0.0075, +0.0175, +0.0100),
    ("C", "eps_0.01", 0.298, 0.271, -0.0007, +0.0146, +0.0138),
    ("C", "eps_0.05", 0.094, 0.045, -0.0056, +0.0224, +0.0168),
    ("D", "eps_0.01", 0.299, 0.216, -0.0045, +0.0084, +0.0039),
    ("D", "eps_0.05", 0.097, 0.059, -0.0038, +0.0214, +0.0176),
]

# The claim Section 6 makes about Table 4, which is what a reader will quote.
COLLAPSE_NEGATIVE_IN = 8
COLLAPSE_SIGNIFICANT_IN = 6

results: list[bool] = []


def load(cell: str) -> pd.DataFrame:
    d = pd.read_csv(RESULTS / PANELS[cell])
    return d[~d.dataset.isin(EXCLUDE)].copy()


def small_vs_large(d: pd.DataFrame, rule: str, col: str):
    sub = d[d.rule == rule]
    rows = []
    for ds, g in sub.groupby("dataset"):
        m = g.groupby("n_train")[col].mean()
        rows.append(m.loc[m.index.min()] - m.loc[m.index.max()])
    a = np.asarray(rows)
    return int((a > 0).sum()), a.mean(), wilcoxon(a, method="exact").pvalue


def median_rho(d: pd.DataFrame, rule: str, col: str) -> float:
    sub = d[d.rule == rule]
    out = []
    for ds, g in sub.groupby("dataset"):
        m = g.groupby("n_train")[col].mean().reset_index()
        if m[col].nunique() < 2:
            out.append(np.nan)
        else:
            out.append(spearmanr(m.n_train, m[col]).statistic)
    return float(np.nanmedian(out))


def check(label: str, claimed, got, tol, fmt: str = "{:.4g}") -> bool:
    ok = abs(float(claimed) - float(got)) <= tol
    results.append(ok)
    print(f"  {'PASS' if ok else 'FAIL'}  {label:<42} "
          f"paper {fmt.format(claimed):>11}   computed {fmt.format(got):>11}")
    return ok


def main() -> None:
    print("=" * 88)
    print("TABLE 1  the selection rule decides what you measure (ambiguity)")
    print("=" * 88)
    for cell, rule, c_hi, c_diff, c_p, c_rho, c_single in TABLE_1:
        d = load(cell)
        hi, diff, p = small_vs_large(d, rule, "ambiguity")
        rho = median_rho(d, rule, "ambiguity")
        single = (d[d.rule == rule].rashomon_size == 1).mean() * 100
        print(f"\ncell {cell} / {rule}")
        check("higher at small n (/30)", c_hi, hi, 0, "{:.0f}")
        check("mean difference", c_diff, diff, 5e-4)
        check("Wilcoxon p", c_p, p, abs(c_p) * 0.06, "{:.2e}")
        check("median rho vs n", c_rho, rho, 0.01)
        check("singleton share (%)", c_single, single, 0.06, "{:.1f}")

    print()
    print("=" * 88)
    print("TABLE 2  the same comparison on discrepancy")
    print("=" * 88)
    for cell, rule, c_hi, c_diff, c_p in TABLE_2:
        hi, diff, p = small_vs_large(load(cell), rule, "discrepancy")
        print(f"\ncell {cell} / {rule}")
        check("higher at small n (/30)", c_hi, hi, 0, "{:.0f}")
        check("mean difference", c_diff, diff, 5e-4)
        check("Wilcoxon p", c_p, p, abs(c_p) * 0.06, "{:.2e}")

    print()
    print("=" * 88)
    print("TABLE 3  the reversal decomposed (cell B, eps=0.01)")
    print("=" * 88)
    from analyse_decomposition import decomposition
    r, observed, collapse, disagree = decomposition()
    for key, series in (("observed", observed), ("collapse", collapse),
                        ("disagreement", disagree)):
        c_mean, c_p = DECOMPOSITION[key]
        print(f"\n{key} term")
        check("mean", c_mean, series.mean(), 5e-5, "{:.5f}")
        check("Wilcoxon p", c_p, wilcoxon(series, method="exact").pvalue,
              max(abs(c_p) * 0.06, 1e-6), "{:.2e}")
    print()
    check("degeneracy rate at smallest n", DECOMPOSITION["q_small"], r.q_s.mean(), 5e-4, "{:.3f}")
    check("degeneracy rate at largest n", DECOMPOSITION["q_large"], r.q_l.mean(), 5e-4, "{:.3f}")
    check("conditional ambiguity, smallest n", DECOMPOSITION["c_small"], r.c_s.mean(), 5e-5, "{:.4f}")
    check("conditional ambiguity, largest n", DECOMPOSITION["c_large"], r.c_l.mean(), 5e-5, "{:.4f}")

    print()
    print("=" * 88)
    print("TABLE 4  the same split in every cell, at both tolerances")
    print("=" * 88)
    from analyse_decomposition import decomposition_all
    t = decomposition_all()
    cellname = {"A": "A base", "B": "B fixed val.",
                "C": "C single fam.", "D": "D both"}
    for cell, rule, c_qs, c_ql, c_coll, c_dis, c_obs in TABLE_4:
        row = t[(t.cell == cellname[cell]) & (t.rule == rule)].iloc[0]
        print(f"\ncell {cell} / {rule}")
        check("degeneracy rate, smallest n", c_qs, row.q_s, 5e-4, "{:.3f}")
        check("degeneracy rate, largest n", c_ql, row.q_l, 5e-4, "{:.3f}")
        check("collapse term", c_coll, row.collapse, 5e-5, "{:.4f}")
        check("disagreement term", c_dis, row.disagree, 5e-5, "{:.4f}")
        check("observed difference", c_obs, row.observed, 5e-5, "{:.4f}")
    print("\nthe claim Section 6 makes about this table")
    check("collapse term negative in (/8)", COLLAPSE_NEGATIVE_IN,
          int((t.collapse < 0).sum()), 0, "{:.0f}")
    check("collapse term significant in (/8)", COLLAPSE_SIGNIFICANT_IN,
          int((t.p_collapse < 0.05).sum()), 0, "{:.0f}")

    print()
    print("=" * 88)
    print(f"SUMMARY: {sum(results)}/{len(results)} checks passed")
    print("=" * 88)
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
