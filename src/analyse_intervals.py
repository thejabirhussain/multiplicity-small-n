"""Bootstrap confidence intervals and Holm-adjusted p-values for the 2x2.

Every comparison in the paper is reported as a direction count, a mean and a
p-value. This adds the two things a reader needs to judge precision and
multiple testing: a percentile bootstrap interval over the 30 datasets, and a
Holm correction over the sixteen tests of the factorial.

    PYTHONPATH=src python src/analyse_intervals.py
"""
from __future__ import annotations

import numpy as np
from scipy.stats import wilcoxon

from analyse_decomposition import CELLS, load, paired

N_BOOT = 10_000
SEED = 20261103


def ci(values: np.ndarray, n_boot: int = N_BOOT, seed: int = SEED):
    """Percentile bootstrap interval for the mean, resampling datasets."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(n_boot, len(values)))
    means = values[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def holm(pvals: list[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values, in the order given."""
    m = len(pvals)
    order = np.argsort(pvals)
    adjusted = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * pvals[i])
        adjusted[i] = min(running, 1.0)
    return adjusted.tolist()


def main() -> None:
    rules = ["top_3", "top_5", "eps_0.05", "eps_0.01"]
    labels, pvals, lines = [], [], []

    for cell in CELLS:
        d = load(cell)
        for rule in rules:
            if not (d.rule == rule).any():
                continue
            a, (n, k, m, p) = paired(d, rule, "ambiguity")
            lo, hi = ci(a)
            labels.append(f"{cell} / {rule}")
            pvals.append(p)
            lines.append((cell, rule, k, n, m, lo, hi, p))

    adj = holm(pvals)
    print(f"{'Cell':14s} {'Rule':9s} {'dir':>6s} {'mean':>9s} "
          f"{'95% CI':>20s} {'p':>10s} {'Holm p':>10s}")
    for (cell, rule, k, n, m, lo, hi, p), pa in zip(lines, adj):
        print(f"{cell:14s} {rule:9s} {k:3d}/{n:<2d} {m:+9.4f} "
              f"[{lo:+.4f}, {hi:+.4f}] {p:10.3g} {pa:10.3g}")

    print("\nNote: the primary outcome fixed in PREREG-V-E4.md is ambiguity under")
    print("top-3. The Holm correction above is over all sixteen tests of the")
    print("factorial and is therefore conservative for that primary outcome.")


if __name__ == "__main__":
    main()
