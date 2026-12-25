import glob
import numpy as np, pandas as pd
from scipy.stats import wilcoxon

import os
D = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
PILOT = ["parkinsons", "sonar"]
d = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{D}/selection_rules.csv"))])
d = d[~d.dataset.isin(PILOT)]
ns = sorted(d.n_train.unique())
print(f"{len(d):,} cells, {d.dataset.nunique()} datasets, n_train {ns[0]}..{ns[-1]}\n")

print("-- granularity of the selection metric --")
print(f"  distinct balanced-accuracy values among {int(d.n_models.median())} models: "
      f"median {d.nuniq_ba.median():.0f}   distinct AUC values: median {d.nuniq_auc.median():.0f}")
print(f"  models tied exactly for best: mean {d.ntied_best_ba.mean():.2f}, median {d.ntied_best_ba.median():.0f}")
print(f"  gap to second best: median {d.gap2_ba.median():.4f}; exceeds 0.01 in "
      f"{(d.gap2_ba > 0.01).mean()*100:.1f}% of cells")

def paired(col):
    out = []
    for _, g in d.groupby("dataset"):
        gg = g.groupby("n_train")[col].mean().sort_index()
        if len(gg) >= 3:
            out.append(gg.iloc[0] - gg.iloc[-1])
    a = np.asarray(out)
    return len(a), int((a > 0).sum()), a.mean(), wilcoxon(a, method="exact").pvalue

RULES = ["top_3", "top_5", "floor3", "eps_ba_0.01", "eps_ba_0.05",
         "eps_auc_0.01", "eps_auc_0.05", "eps_se", "eps_ci", "confset"]

print(f"\n{'rule':13s} {'degen%':>7s} {'med|R|':>7s} {'dir':>7s} {'mean amb':>10s} "
      f"{'p':>10s}  {'q small->large':>16s}  verdict")
for r in RULES:
    sz, am = f"size__{r}", f"amb__{r}"
    if sz not in d.columns:
        continue
    q = (d[sz] == 1).mean() * 100
    qs = (d[d.n_train == ns[0]][sz] == 1).mean() * 100
    ql = (d[d.n_train == ns[-1]][sz] == 1).mean() * 100
    n, k, m, p = paired(am)
    v = "agrees" if (m > 0 and p < 0.05) else ("REVERSES" if (m < 0 and p < 0.05) else "null")
    print(f"{r:13s} {q:6.1f}% {d[sz].median():7.0f} {k:3d}/{n:<3d} {m:+10.4f} "
          f"{p:10.3g}  {qs:5.1f}% -> {ql:5.1f}%  {v}")

print("\n-- the same, on discrepancy --")
for r in RULES:
    dc = f"disc__{r}"
    if dc not in d.columns:
        continue
    n, k, m, p = paired(dc)
    v = "agrees" if (m > 0 and p < 0.05) else ("REVERSES" if (m < 0 and p < 0.05) else "null")
    print(f"{r:13s} {k:3d}/{n:<3d} {m:+10.4f} {p:10.3g}  {v}")

print("\n-- decomposition under each rule (collapse term vs disagreement term) --")
for r in RULES:
    sz, am = f"size__{r}", f"amb__{r}"
    if sz not in d.columns:
        continue
    rows = []
    for _, g in d.groupby("dataset"):
        rec = {}
        ok = True
        dns = sorted(g.n_train.unique())      # the grid is capped per dataset
        for tag, n in (("s", dns[0]), ("l", dns[-1])):
            c = g[g.n_train == n]
            rec[f"q_{tag}"] = (c[sz] == 1).mean()
            nd = c[c[sz] >= 2]
            if not len(nd):
                ok = False
                break
            rec[f"c_{tag}"] = nd[am].mean()
        if ok:
            rows.append(rec)
    t = pd.DataFrame(rows)
    if len(t) < 10:
        print(f"{r:13s} (too few datasets with non-degenerate cells at both ends)")
        continue
    cbar, qbar = (t.c_s + t.c_l) / 2, (t.q_s + t.q_l) / 2
    coll, dis = (t.q_l - t.q_s) * cbar, (t.c_s - t.c_l) * (1 - qbar)
    print(f"{r:13s} collapse {coll.mean():+.5f} (p={wilcoxon(coll, method='exact').pvalue:.2g})   "
          f"disagreement {dis.mean():+.5f} (p={wilcoxon(dis, method='exact').pvalue:.2g})   n={len(t)}")
