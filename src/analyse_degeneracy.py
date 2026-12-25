"""Does excluding degenerate cells change the epsilon-rule's answer?

The claim under test is that the epsilon-ball's result is produced by cells in
which the selected set collapsed to a single model. In such a cell ambiguity is
zero by arithmetic: there is no second model to disagree with, so the number
records set occupancy and not disagreement.

The test is a removal, not an adjustment. Recompute the identical smallest-n
against largest-n comparison on the subset of cells whose selected set held at
least two models. If collapse is the cause, the answer should change. If the
epsilon-ball were measuring something real that top-k misses, it should not.

top-3 is the control: its set holds three models in every cell, so the exclusion
removes nothing and its row must be unchanged. A change there would mean the
exclusion is doing something other than what it claims.
"""
import pandas as pd
import numpy as np
from scipy.stats import wilcoxon

EXCLUDE = {"parkinsons", "sonar"}
CELLS = {
    "A base":      "results/multiplicity_panel.csv",
    "B fixedval":  "results/multiplicity_panel_fixedval.csv",
    "C singlefam": "results/multiplicity_panel_singlefam.csv",
    "D both":      "results/multiplicity_panel_fixedval_singlefam.csv",
}
RULES = ["eps_0.01", "eps_0.05", "top_3"]


def small_vs_large(sub: pd.DataFrame, col: str = "ambiguity"):
    """Paired Wilcoxon on per-dataset means, smallest n against largest n.

    Identical in form to analyse_2x2.small_vs_large. A dataset is dropped if the
    exclusion left it with fewer than two distinct training sizes, and the count
    of such drops is returned so the loss is visible rather than silent.
    """
    rows, lost = [], 0
    for d, g in sub.groupby("dataset"):
        m = g.groupby("n_train")[col].mean()
        if len(m) < 2:
            lost += 1
            continue
        rows.append((m.loc[m.index.min()], m.loc[m.index.max()]))
    if len(rows) < 6:
        return None
    r = pd.DataFrame(rows, columns=["small", "large"])
    diff = r["small"] - r["large"]
    if diff.abs().sum() == 0:
        return None
    _, p = wilcoxon(r["small"], r["large"], method="exact")
    return dict(n=len(r), higher=int((diff > 0).sum()), mean=diff.mean(),
                p=p, lost=lost)


def fmt(res) -> str:
    if res is None:
        return "not computable"
    return f"{res['higher']:>2}/{res['n']:<2}  p={res['p']:>9.3g}  mean={res['mean']:+.4f}"


def main() -> None:
    print("=" * 100)
    print("Smallest n against largest n, before and after excluding cells whose")
    print("selected set held exactly one model. Dataset as the unit.")
    print("=" * 100)
    print(f"{'cell':<13}{'rule':<10}{'singleton':>10}   {'all cells':<34}{'>= 2 models':<34}")
    print("-" * 100)

    for name, path in CELLS.items():
        df = pd.read_csv(path)
        df = df[~df.dataset.isin(EXCLUDE)]
        for rule in RULES:
            sub = df[df.rule == rule]
            if sub.empty:
                continue
            share = float((sub.rashomon_size <= 1).mean())
            before = small_vs_large(sub)
            after = small_vs_large(sub[sub.rashomon_size >= 2])
            note = ""
            if after is not None and after["lost"]:
                note = f"  [{after['lost']} dataset(s) lost]"
            print(f"{name:<13}{rule:<10}{share:>9.1%}   {fmt(before):<34}{fmt(after):<34}{note}")
        print()


if __name__ == "__main__":
    main()
