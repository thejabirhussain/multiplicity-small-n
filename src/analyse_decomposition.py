"""Decompose the measured size effect into collapse and disagreement.

Mean ambiguity over the cells of a (dataset, size) group is

    A = (1 - q) * c

with q the share of cells whose selected set held one model and c the mean
ambiguity over the cells where it held at least two. The difference between two
sizes therefore splits into a term from the change in q and a term from the
change in c. The split is an identity: no cell is excluded and nothing is
matched, which is what distinguishes it from the exclusion analysis in
analyse_degeneracy.py.

Produces Table 3 of the paper, the conditional-on-set-size paragraph, the
leave-one-out robustness line, and the discrepancy comparison.

    PYTHONPATH=src python src/analyse_decomposition.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"

CELLS = {"A base": "multiplicity_panel.csv",
         "B fixed val.": "multiplicity_panel_fixedval.csv",
         "C single fam.": "multiplicity_panel_singlefam.csv",
         "D both": "multiplicity_panel_fixedval_singlefam.csv"}

# Both appear in an earlier seven-dataset pilot by the same author and are kept
# out of every across-dataset test so that those tests stay out of sample.
PILOT = ["parkinsons", "sonar"]


def load(cell: str) -> pd.DataFrame:
    d = pd.read_csv(RESULTS / CELLS[cell])
    return d[~d.dataset.isin(PILOT)]


def paired(d: pd.DataFrame, rule: str, col: str):
    """Smallest minus largest training size, one value per dataset."""
    g = d[d.rule == rule].groupby(["dataset", "n_train"])[col].mean().reset_index()
    out = []
    for _, gg in g.groupby("dataset"):
        gg = gg.sort_values("n_train")
        out.append(gg[col].iloc[0] - gg[col].iloc[-1])
    a = np.asarray(out)
    return a, (len(a), int((a > 0).sum()), a.mean(), wilcoxon(a, method="exact").pvalue)


def decomposition(cell: str = "B fixed val.", rule: str = "eps_0.01"):
    """Split the size difference in mean ambiguity into its two exact parts.

    Mean ambiguity over a (dataset, size) group is (1 - q) * c, with q the share
    of cells whose selected set held one model and c the ambiguity over the rest.
    The difference between the smallest and largest size therefore splits into a
    term carried by the change in q and a term carried by the change in c, both
    evaluated at the midpoint so that they sum to the observed difference up to a
    vanishing interaction. Nothing is excluded and nothing is matched.
    """
    d = load(cell); d = d[d.rule == rule]
    rows = []
    for _, g in d.groupby("dataset"):
        ns = sorted(g.n_train.unique()); rec = {}
        for tag, n in (("s", ns[0]), ("l", ns[-1])):
            c = g[g.n_train == n]
            rec[f"q_{tag}"] = (c.rashomon_size == 1).mean()
            nd = c[c.rashomon_size >= 2]
            rec[f"c_{tag}"] = nd.ambiguity.mean() if len(nd) else np.nan
            rec[f"m_{tag}"] = c.ambiguity.mean()
        rows.append(rec)
    r = pd.DataFrame(rows).dropna()
    observed = r.m_s - r.m_l
    qbar, cbar = (r.q_s + r.q_l) / 2, (r.c_s + r.c_l) / 2
    collapse = (r.q_l - r.q_s) * cbar
    disagree = (r.c_s - r.c_l) * (1 - qbar)
    return r, observed, collapse, disagree


def decomposition_all():
    """Table 4: the same split for every cell and every epsilon.

    The point of running it everywhere is that the collapse term is negative in
    all eight configurations, so the bias has a fixed direction; whether it
    reverses the sign of the reported difference depends on how large the
    disagreement term happens to be.
    """
    out = []
    for cell in CELLS:
        for rule in ("eps_0.01", "eps_0.05"):
            r, obs, coll, dis = decomposition(cell, rule)
            out.append({
                "cell": cell, "rule": rule, "n": len(r),
                "q_s": r.q_s.mean(), "q_l": r.q_l.mean(),
                "dq": r.q_l.mean() - r.q_s.mean(),
                "collapse": coll.mean(), "p_collapse": wilcoxon(coll, method='exact').pvalue,
                "disagree": dis.mean(), "p_disagree": wilcoxon(dis, method='exact').pvalue,
                "observed": obs.mean(), "p_observed": wilcoxon(obs, method='exact').pvalue,
            })
    return pd.DataFrame(out)


def main() -> None:
    r, observed, collapse, disagree = decomposition()
    print("== decomposition: cell B, eps=0.01, %d datasets ==" % len(r))
    for lab, v in (("observed", observed), ("collapse term", collapse),
                   ("disagreement term", disagree)):
        print(f"  {lab:20s} {v.mean():+.5f}  p={wilcoxon(v, method='exact').pvalue:.3g}")
    print(f"  {'residual':20s} {(observed - collapse - disagree).mean():+.5f}")
    print(f"  degeneracy rate       {r.q_s.mean():.3f} -> {r.q_l.mean():.3f}")
    print(f"  conditional ambiguity {r.c_s.mean():.4f} -> {r.c_l.mean():.4f}")

    print("\n== the same split in every cell and at both tolerances ==")
    t = decomposition_all()
    print(f"  {'cell':14s} {'rule':9s} {'q small':>8s} {'q large':>8s} {'dq':>7s} "
          f"{'collapse':>10s} {'p':>9s} {'disagree':>10s} {'p':>9s} {'observed':>10s}")
    for _, x in t.iterrows():
        print(f"  {x['cell']:14s} {x['rule']:9s} {x.q_s:8.3f} {x.q_l:8.3f} {x.dq:+7.3f} "
              f"{x.collapse:+10.5f} {x.p_collapse:9.2g} {x.disagree:+10.5f} "
              f"{x.p_disagree:9.2g} {x.observed:+10.5f}")
    print(f"  collapse term negative in {int((t.collapse < 0).sum())}/{len(t)} configurations, "
          f"significant in {int((t.p_collapse < 0.05).sum())}/{len(t)}")

    print("\n== ambiguity against n within a fixed selected-set size ==")
    d = load("B fixed val."); d = d[d.rule == "eps_0.01"]
    for size in (2, 3, 4):
        diffs = []
        for _, g in d[d.rashomon_size == size].groupby("dataset"):
            gg = g.groupby("n_train").ambiguity.mean().sort_index()
            if len(gg) >= 3:
                diffs.append(gg.iloc[0] - gg.iloc[-1])
        a = np.asarray(diffs)
        print(f"  |R|={size}: {int((a>0).sum())}/{len(a)}  {a.mean():+.4f}  "
              f"p={wilcoxon(a, method='exact').pvalue:.3g}")

    print("\n== the reversal is not one dataset's doing ==")
    a, (n, k, m, p) = paired(load("B fixed val."), "eps_0.01", "ambiguity")
    loo = [wilcoxon(np.delete(a, i)).pvalue for i in range(len(a))]
    print(f"  full panel p={p:.4g}; worst leave-one-out p={max(loo):.4g}; "
          f"above 0.05: {sum(v > 0.05 for v in loo)}/{len(loo)}")

    print("\n== the same comparison on discrepancy ==")
    for cell in CELLS:
        d = load(cell)
        for rule in ("top_3", "eps_0.01"):
            bits = []
            for col in ("ambiguity", "discrepancy"):
                _, (n, k, m, p) = paired(d, rule, col)
                bits.append(f"{col[:4]} {k:2d}/{n} {m:+.4f} p={p:.3g}")
            print(f"  {cell:14s} {rule:9s} " + "   ".join(bits))

    print("\n== does a dataset's own degeneracy rate predict the measurement bias? ==")
    for cell in CELLS:
        d = load(cell)
        for rule in ("eps_0.01", "eps_0.05"):
            e, t = d[d.rule == rule], d[d.rule == "top_3"]
            q, bias = [], []
            for ds, g in e.groupby("dataset"):
                ns = sorted(g.n_train.unique())
                ed = (g[g.n_train == ns[0]].ambiguity.mean()
                      - g[g.n_train == ns[-1]].ambiguity.mean())
                tg = t[t.dataset == ds]
                td = (tg[tg.n_train == ns[0]].ambiguity.mean()
                      - tg[tg.n_train == ns[-1]].ambiguity.mean())
                q.append((g.rashomon_size == 1).mean()); bias.append(ed - td)
            rho = spearmanr(q, bias)
            print(f"  {cell:14s} {rule:9s} rho={rho.statistic:+.2f} p={rho.pvalue:.3f}")

    print("\n== the individual view is not the aggregate view restated ==")
    d = load("D both"); d = d[d.rule == "top_3"]
    out = []
    for _, g in d.groupby("dataset"):
        ns = sorted(g.n_train.unique())
        g = g[g.n_train.isin([ns[0], ns[-1]])].copy()
        if g.score_spread.nunique() < 4:
            continue
        g["bin"] = pd.qcut(g.score_spread, 4, labels=False, duplicates="drop")
        per_bin = [gb[gb.n_train == ns[0]].ambiguity.mean()
                   - gb[gb.n_train == ns[-1]].ambiguity.mean()
                   for _, gb in g.groupby("bin")]
        per_bin = [v for v in per_bin if np.isfinite(v)]
        if per_bin:
            out.append(float(np.mean(per_bin)))
    a = np.asarray(out)
    print(f"  matched on within-set score spread: {int((a>0).sum())}/{len(a)}, "
          f"{a.mean():+.4f}, p={wilcoxon(a, method='exact').pvalue:.3g}")


if __name__ == "__main__":
    main()
