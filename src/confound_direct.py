"""
Direct test of the confound, replacing an inferred chain with a measured one.

The inferred argument was:
    n changes set size  AND  set size correlates with ambiguity
    => the epsilon-rule's n-trend is contaminated by set size.

The direct test is:
    does the epsilon-rule's n-trend survive when set size is HELD FIXED?

Two independent ways of holding it fixed:
  (A) Spearman partial correlation  rho(n, ambiguity | rashomon_size), per dataset.
  (B) Stratification: inside each (dataset, rashomon_size) stratum, does ambiguity
      still fall with n? Uses only strata containing >= 3 distinct n values.

top-k is included as a positive control: it fixes set size by construction, so its
n-trend should be essentially UNCHANGED by the same adjustment.
"""
import pandas as pd, numpy as np
from scipy.stats import spearmanr, wilcoxon

df = pd.read_csv("results/multiplicity_panel.csv")
df = df[~df.dataset.isin({"parkinsons", "sonar"})]
datasets = sorted(df.dataset.unique())


def partial_spearman(x, y, z):
    """Spearman partial correlation of x,y controlling for z: residual method on ranks."""
    rx, ry, rz = (pd.Series(v).rank().to_numpy(float) for v in (x, y, z))
    if np.std(rz) == 0:
        return np.nan
    # residualise x and y on z by least squares
    A = np.column_stack([np.ones_like(rz), rz])
    ex = rx - A @ np.linalg.lstsq(A, rx, rcond=None)[0]
    ey = ry - A @ np.linalg.lstsq(A, ry, rcond=None)[0]
    if np.std(ex) == 0 or np.std(ey) == 0:
        return np.nan
    return float(np.corrcoef(ex, ey)[0, 1])


print("=" * 92)
print("(A)  PARTIAL CORRELATION   rho(n, ambiguity)  before and after controlling set size")
print("     Computed on raw cells, per dataset. Negative rho = ambiguity falls as n rises.")
print("=" * 92)
print(f"{'rule':<10}{'median rho(n,amb)':>20}{'median partial':>18}{'attenuation':>14}{'neg/30':>10}")
print("-" * 92)

summary = {}
for rule in ["eps_0.01", "eps_0.05", "top_3", "top_5"]:
    sub = df[df.rule == rule]
    raw, par = {}, {}
    for d in datasets:
        g = sub[sub.dataset == d]
        if g.ambiguity.nunique() < 2:
            raw[d] = par[d] = np.nan
            continue
        raw[d] = spearmanr(g.n_train, g.ambiguity).statistic
        par[d] = partial_spearman(g.n_train, g.ambiguity, g.rashomon_size)
    raw, par = pd.Series(raw), pd.Series(par)
    summary[rule] = (raw, par)
    att = "n/a" if pd.isna(raw.median()) else f"{(1 - par.median() / raw.median()) * 100:5.1f}%"
    print(f"{rule:<10}{raw.median():>20.4f}{par.median():>18.4f}{att:>14}{int((par.dropna() < 0).sum()):>7}/{len(par.dropna()):<3}")

print()
print("  Reading: if controlling set size WIPES OUT the epsilon rules' trend but leaves")
print("  top-k's trend intact, the confound is demonstrated directly, not inferred.")

print()
print("=" * 92)
print("(B)  STRATIFIED TEST   inside strata of CONSTANT Rashomon set size, does ambiguity")
print("     still fall with n?  Strata need >= 3 distinct n values.")
print("=" * 92)
print(f"{'rule':<10}{'strata':>8}{'median rho':>14}{'neg strata':>13}{'Wilcoxon p':>14}")
print("-" * 92)

for rule in ["eps_0.01", "eps_0.05", "top_3", "top_5"]:
    sub = df[df.rule == rule]
    rhos = []
    for (d, size), g in sub.groupby(["dataset", "rashomon_size"]):
        if g.n_train.nunique() < 3 or g.ambiguity.nunique() < 2:
            continue
        a = g.groupby("n_train").ambiguity.mean()
        if a.nunique() < 2:
            continue
        rhos.append(spearmanr(a.index.to_numpy(float), a.to_numpy()).statistic)
    rhos = pd.Series([r for r in rhos if not pd.isna(r)])
    if len(rhos) < 5:
        print(f"{rule:<10}{len(rhos):>8}{'--':>14}{'--':>13}{'too few strata':>14}")
        continue
    try:
        p = wilcoxon(rhos, method="exact").pvalue
    except Exception:
        p = np.nan
    print(f"{rule:<10}{len(rhos):>8}{rhos.median():>14.4f}{int((rhos < 0).sum()):>9}/{len(rhos):<3}{p:>14.3e}")

print()
print("=" * 92)
print("(C)  HOW MUCH DOES SET SIZE ACTUALLY MOVE?  (if it barely moves, there is little")
print("     to confound; if it moves a lot, the channel is wide open)")
print("=" * 92)
print(f"{'rule':<10}{'mean size @ n_min':>20}{'mean size @ n_max':>20}{'median % change':>18}")
print("-" * 92)
for rule in ["eps_0.01", "eps_0.05", "top_3", "top_5"]:
    sub = df[df.rule == rule]
    lo, hi, pct = [], [], []
    for d in datasets:
        g = sub[sub.dataset == d].groupby("n_train").rashomon_size.mean()
        a, b = g.loc[g.index.min()], g.loc[g.index.max()]
        lo.append(a); hi.append(b)
        if a > 0:
            pct.append((b - a) / a * 100)
    print(f"{rule:<10}{np.mean(lo):>20.3f}{np.mean(hi):>20.3f}{np.median(pct):>17.1f}%")
