"""The pre-registered 2x2 analysis (PREREG-V-E4.md section 3).

Primary outcome : ambiguity under top-3
Unit            : the dataset
Test            : Wilcoxon signed-rank, smallest n against largest n
Also reported   : discrepancy, top-5, both epsilon rules, degeneracy rate

All four cells read from `results/`, so the table reproduces from a clean clone
of this repository. An earlier version pointed cells A and "Nov (orig)" at files
in a scratch directory outside the repository; that directory is cleared between
sessions, so the paper's headline cell silently stopped being reproducible. The
November panel column is dropped with it: that run is the non-reproducible one
described in REPRODUCIBILITY-DEFECT.md and is not a committed artefact.
"""
import sys
import pandas as pd, numpy as np
from scipy.stats import spearmanr, wilcoxon

EXCLUDE = {"parkinsons", "sonar"}
CELLS = {
    "A base":      "results/multiplicity_panel.csv",
    "B fixedval":  "results/multiplicity_panel_fixedval.csv",
    "C singlefam": "results/multiplicity_panel_singlefam.csv",
    "D both":      "results/multiplicity_panel_fixedval_singlefam.csv",
}


def load(path):
    d = pd.read_csv(path)
    return d[~d.dataset.isin(EXCLUDE)]


def small_vs_large(df, rule, col):
    """Paired test, dataset as the unit: value at smallest n vs largest n."""
    sub = df[df.rule == rule]
    rows = []
    for d, g in sub.groupby("dataset"):
        m = g.groupby("n_train")[col].mean()
        if len(m) < 2:
            continue
        rows.append((d, m.loc[m.index.min()], m.loc[m.index.max()]))
    r = pd.DataFrame(rows, columns=["dataset", "small", "large"])
    if len(r) < 6:
        return None
    diff = r["small"] - r["large"]
    try:
        stat, p = wilcoxon(r["small"], r["large"], method="exact")
    except ValueError:
        return None
    rhos = []
    for d, g in sub.groupby("dataset"):
        m = g.groupby("n_train")[col].mean()
        if m.nunique() > 1:
            rhos.append(spearmanr(m.index.to_numpy(float), m.to_numpy()).statistic)
    return dict(n=len(r), higher=int((diff > 0).sum()), mean=diff.mean(),
                p=p, rho=float(np.nanmedian(rhos)))


def table(title, rule, col):
    print()
    print("=" * 94)
    print(f"{title}   [{rule} / {col}]")
    print("=" * 94)
    print(f"{'cell':<14}{'datasets':>9}{'higher at small n':>19}{'mean diff':>12}{'Wilcoxon p':>14}{'median rho':>13}")
    print("-" * 94)
    for name, path in CELLS.items():
        try:
            r = small_vs_large(load(path), rule, col)
        except FileNotFoundError:
            print(f"{name:<14}{'file missing':>9}")
            continue
        if r is None:
            print(f"{name:<14}{'--':>9}{'not computable':>19}")
            continue
        star = " *" if r["p"] < 0.05 else "  "
        print(f"{name:<14}{r['n']:>9}{r['higher']:>13}/{r['n']:<5}{r['mean']:>12.4f}{r['p']:>12.3e}{star}{r['rho']:>13.4f}")


table("PRIMARY OUTCOME", "top_3", "ambiguity")
table("secondary", "top_3", "discrepancy")
table("secondary", "top_5", "ambiguity")
table("secondary", "eps_0.05", "ambiguity")
table("secondary", "eps_0.01", "ambiguity")

print()
print("=" * 94)
print("EFFECT SIZE IN CONTEXT  --  mean ambiguity at the smallest n (top-3)")
print("=" * 94)
print(f"{'cell':<14}{'mean amb @ n_min':>18}{'mean amb @ n_max':>18}{'relative drop':>16}")
print("-" * 94)
for name, path in CELLS.items():
    try:
        d = load(path)
    except FileNotFoundError:
        continue
    sub = d[d.rule == "top_3"]
    lo, hi = [], []
    for ds, g in sub.groupby("dataset"):
        m = g.groupby("n_train").ambiguity.mean()
        lo.append(m.loc[m.index.min()]); hi.append(m.loc[m.index.max()])
    lo, hi = np.mean(lo), np.mean(hi)
    print(f"{name:<14}{lo:>18.4f}{hi:>18.4f}{(lo-hi)/lo*100:>15.1f}%")

print()
print("=" * 94)
print("DEGENERACY  --  share of cells where the Rashomon set holds one model")
print("=" * 94)
print(f"{'cell':<14}{'eps_0.01':>12}{'eps_0.05':>12}{'top_3':>10}{'top_5':>10}")
print("-" * 94)
for name, path in CELLS.items():
    try:
        d = load(path)
    except FileNotFoundError:
        continue
    vals = []
    for rule in ["eps_0.01", "eps_0.05", "top_3", "top_5"]:
        s = d[d.rule == rule]
        vals.append(f"{(s.rashomon_size == 1).mean()*100:.1f}%")
    print(f"{name:<14}{vals[0]:>12}{vals[1]:>12}{vals[2]:>10}{vals[3]:>10}")
