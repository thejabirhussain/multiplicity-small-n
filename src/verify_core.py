"""
Independent re-verification of every number the paper's framing rests on.
Reads results/multiplicity_panel.csv only. Nothing is taken from prior notes.

Each claim is printed with: the claimed value, the computed value, and PASS/FAIL.
"""
import pandas as pd, numpy as np
from scipy.stats import spearmanr, wilcoxon

PANEL = "results/multiplicity_panel.csv"
EXCLUDE = {"parkinsons", "sonar"}  # pilot overlap, pre-specified exclusion

df = pd.read_csv(PANEL)
print(f"panel rows                 : {len(df)}")
print(f"datasets in panel          : {df.dataset.nunique()}")
df = df[~df.dataset.isin(EXCLUDE)].copy()
print(f"datasets after exclusion   : {df.dataset.nunique()}")
print(f"n_train range              : {df.n_train.min()} to {df.n_train.max()}")
print(f"sizes per dataset (modal)  : {df.groupby('dataset').n_train.nunique().mode().tolist()}")
print()

datasets = sorted(df.dataset.unique())

def per_dataset_rho(rule, xcol, ycol):
    """Spearman rho between xcol and ycol, computed per dataset on cell means."""
    out = {}
    sub = df[df.rule == rule]
    for d in datasets:
        cols = [c for c in (xcol, ycol) if c != "n_train"]
        g = sub[sub.dataset == d].groupby("n_train")[cols].mean().reset_index()
        if g[ycol].nunique() < 2 or g[xcol].nunique() < 2:
            out[d] = np.nan
            continue
        out[d] = spearmanr(g[xcol], g[ycol]).statistic
    return pd.Series(out)

def small_vs_large(rule, col):
    """Paired comparison: value at smallest n vs largest n, dataset as unit."""
    sub = df[df.rule == rule]
    rows = []
    for d in datasets:
        g = sub[sub.dataset == d].groupby("n_train")[col].mean()
        rows.append((d, g.loc[g.index.min()], g.loc[g.index.max()]))
    r = pd.DataFrame(rows, columns=["dataset", "small", "large"])
    r["diff"] = r["small"] - r["large"]
    higher = int((r["diff"] > 0).sum())
    stat, p = wilcoxon(r["small"], r["large"])
    return r, higher, r["diff"].mean(), p

def check(label, claimed, computed, tol=None, fmt="{:.4g}"):
    if tol is None:
        ok = (claimed == computed)
    else:
        ok = abs(float(claimed) - float(computed)) <= tol
    print(f"  {'PASS' if ok else 'FAIL'}  {label:<46} claimed {fmt.format(claimed) if not isinstance(claimed,str) else claimed:>12}   got {fmt.format(computed) if not isinstance(computed,str) else computed:>12}")
    return ok

results = []

print("=" * 96)
print("CLAIM 1  Headline: ambiguity & discrepancy higher at small n (top-k rules)")
print("=" * 96)
for rule, measure, c_higher, c_diff, c_p, c_rho in [
    ("top_3", "ambiguity",   28, 0.0373, 4.712e-07, -0.935),
    ("top_3", "discrepancy", 27, 0.0342, 3.856e-07, -0.943),
    ("top_5", "ambiguity",   28, 0.0599, 5.718e-07, -0.943),
    ("top_5", "discrepancy", 28, 0.0452, 1.991e-06, -0.943),
]:
    r, higher, mdiff, p = small_vs_large(rule, measure)
    rho = per_dataset_rho(rule, "n_train", measure).median()
    print(f"\n{rule} / {measure}")
    results.append(check("higher at small n (/30)", c_higher, higher, 0, "{:.0f}"))
    results.append(check("mean difference", c_diff, mdiff, 5e-4))
    results.append(check("Wilcoxon p", c_p, p, abs(c_p) * 0.05, "{:.3e}"))
    results.append(check("median rho vs n", c_rho, rho, 0.01))

print()
print("=" * 96)
print("CLAIM 2  The epsilon rules do NOT reproduce it")
print("=" * 96)
for rule, measure, c_higher, c_p in [
    ("eps_0.01", "ambiguity",   20, 0.021),
    ("eps_0.01", "discrepancy", 20, 0.026),
    ("eps_0.05", "ambiguity",   18, 0.152),
    ("eps_0.05", "discrepancy", 21, 0.007),
]:
    r, higher, mdiff, p = small_vs_large(rule, measure)
    print(f"\n{rule} / {measure}")
    results.append(check("higher at small n (/30)", c_higher, higher, 0, "{:.0f}"))
    results.append(check("Wilcoxon p", c_p, p, abs(c_p) * 0.10, "{:.4f}"))

print()
print("=" * 96)
print("CLAIM 3  THE CONFOUND -- Rashomon set size moves with n, in OPPOSITE directions")
print("=" * 96)
for rule, c_dir, c_count, c_rho in [
    ("eps_0.05", "grows",   28, 0.604),
    ("eps_0.01", "shrinks", 24, -0.433),
]:
    rho = per_dataset_rho(rule, "n_train", "rashomon_size")
    if c_dir == "grows":
        cnt = int((rho > 0).sum())
    else:
        cnt = int((rho < 0).sum())
    print(f"\n{rule}: set size {c_dir} with n")
    results.append(check(f"datasets where it {c_dir} (/30)", c_count, cnt, 0, "{:.0f}"))
    results.append(check("median rho(n, set size)", c_rho, rho.median(), 0.01))

print()
print("=" * 96)
print("CLAIM 4  Ambiguity tracks Rashomon set size (the mechanism)")
print("=" * 96)
for rule, c_rho, c_pos in [("eps_0.01", 0.910, 30), ("eps_0.05", 0.769, 30)]:
    rho = per_dataset_rho(rule, "rashomon_size", "ambiguity")
    valid = rho.dropna()
    print(f"\n{rule}: rho(set size, ambiguity)")
    results.append(check("median rho", c_rho, rho.median(), 0.01))
    results.append(check("positive in (/30)", c_pos, int((valid > 0).sum()), 0, "{:.0f}"))
    print(f"        (non-NaN datasets: {len(valid)})")

print()
print("=" * 96)
print("CLAIM 5  Score spread declines with n  -- the link to Neurocomputing 2026")
print("=" * 96)
r, higher, mdiff, p = small_vs_large("top_3", "score_spread")
rho = per_dataset_rho("top_3", "n_train", "score_spread").median()
results.append(check("higher at small n (/30)", 22, higher, 0, "{:.0f}"))
results.append(check("Wilcoxon p", 2.8e-04, p, 2.8e-04 * 0.20, "{:.3e}"))
results.append(check("median rho vs n", -0.714, rho, 0.02))

print()
print("=" * 96)
print("CLAIM 6  Accuracy rises with n  -- the objection E3 must answer")
print("=" * 96)
rho = per_dataset_rho("top_3", "n_train", "best_test")
results.append(check("median rho(n, best_test)", 0.943, rho.median(), 0.01))
results.append(check("positive in (/30)", 27, int((rho.dropna() > 0).sum()), 0, "{:.0f}"))

print()
print("=" * 96)
print(f"SUMMARY: {sum(results)}/{len(results)} checks passed")
print("=" * 96)
