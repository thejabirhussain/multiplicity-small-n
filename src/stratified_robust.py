"""
Robustness of the stratified result.

The first pass treated each (dataset, set-size) stratum as an independent unit. That
violates the study's own rule that the DATASET is the unit of analysis: a dataset with
many strata would carry more weight than one with few. This re-does it properly and
stress-tests the result.

Checks:
  1. Dataset as the unit (median rho over that dataset's strata, then Wilcoxon over 30).
  2. Minimum distinct n per stratum raised from 3 to 4 to 5.
  3. Minimum cells per stratum, so a stratum is not built from a handful of draws.
  4. Support: how many strata, how many cells, per rule.
"""
import pandas as pd, numpy as np
from scipy.stats import spearmanr, wilcoxon

df = pd.read_csv("results/multiplicity_panel.csv")
df = df[~df.dataset.isin({"parkinsons", "sonar"})]
RULES = ["eps_0.01", "eps_0.05", "top_3", "top_5"]


def stratified(rule, min_n_levels=3, min_cells_per_n=1):
    """Return per-dataset median rho(n, ambiguity) within constant-set-size strata."""
    sub = df[df.rule == rule]
    per_ds = {}
    strata_count = {}
    for d, gd in sub.groupby("dataset"):
        rhos = []
        for size, g in gd.groupby("rashomon_size"):
            counts = g.groupby("n_train").size()
            keep = counts[counts >= min_cells_per_n].index
            g = g[g.n_train.isin(keep)]
            if g.n_train.nunique() < min_n_levels:
                continue
            a = g.groupby("n_train").ambiguity.mean()
            if a.nunique() < 2:
                continue
            r = spearmanr(a.index.to_numpy(float), a.to_numpy()).statistic
            if not pd.isna(r):
                rhos.append(r)
        strata_count[d] = len(rhos)
        per_ds[d] = np.median(rhos) if rhos else np.nan
    return pd.Series(per_ds), pd.Series(strata_count)


print("=" * 94)
print("DATASET AS THE UNIT OF ANALYSIS  --  rho(n, ambiguity) within constant-set-size strata")
print("Negative rho = ambiguity still falls with n even when set size is held fixed.")
print("=" * 94)

for min_cells in [1, 5, 10]:
    print(f"\n--- minimum cells per (stratum, n) = {min_cells} ---")
    print(f"{'rule':<10}{'min n levels':>13}{'datasets':>10}{'median rho':>13}{'neg':>9}{'Wilcoxon p':>14}")
    print("-" * 94)
    for rule in RULES:
        for lv in [3, 4, 5]:
            s, cnt = stratified(rule, lv, min_cells)
            v = s.dropna()
            if len(v) < 6:
                print(f"{rule:<10}{lv:>13}{len(v):>10}{'--':>13}{'--':>9}{'too few datasets':>14}")
                continue
            p = wilcoxon(v, method="exact").pvalue
            print(f"{rule:<10}{lv:>13}{len(v):>10}{v.median():>13.4f}{int((v<0).sum()):>6}/{len(v):<3}{p:>14.3e}")

print()
print("=" * 94)
print("SUPPORT  --  how much data sits behind each rule's strata")
print("=" * 94)
print(f"{'rule':<10}{'distinct set sizes':>20}{'mean strata/dataset':>22}{'cells total':>14}")
print("-" * 94)
for rule in RULES:
    sub = df[df.rule == rule]
    s, cnt = stratified(rule, 3, 1)
    print(f"{rule:<10}{sub.rashomon_size.nunique():>20}{cnt.mean():>22.2f}{len(sub):>14}")

print()
print("=" * 94)
print("SET SIZE DISTRIBUTION  --  is there enough spread for strata to be meaningful?")
print("=" * 94)
for rule in RULES:
    sub = df[df.rule == rule]
    vc = sub.rashomon_size.value_counts().sort_index()
    top = ", ".join(f"{int(k)}:{v}" for k, v in vc.head(10).items())
    print(f"{rule:<10} sizes(count) -> {top}")
