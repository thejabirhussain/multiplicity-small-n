"""The arm-L against arm-L comparison: does the cause of the error change multiplicity?

This is the identified comparison in the paper. Both conditions sit at the same
dataset, the same training-set size, and the same calibrated accuracy. They
differ only in how the training data was degraded, so the difference between
them is attributable to the mechanism alone and arm S plays no part.

`analyse_e3.py` reports arm S against each arm L. It does not report the two
arm-L conditions against each other, which is the comparison that avoids the
size/degradation entanglement. This script does that, reusing the guard and the
calibration from `analyse_e3.py` unchanged so the two agree by construction.

A dataset enters only if it calibrates under BOTH mechanisms, since otherwise
the two conditions are not matched on accuracy.
"""
from pathlib import Path

import pandas as pd
from scipy.stats import wilcoxon

from analyse_e3 import EXCLUDE, TOL, calibrate, guard
from datafiles import e3

ROOT = Path(__file__).resolve().parent.parent


def mechanism_table(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    """Join the two calibrated arm-L conditions on the datasets common to both."""
    lab = calibrate(df, rule, "label")
    fea = calibrate(df, rule, "feature")
    if lab.empty or fea.empty:
        return pd.DataFrame()
    lab = lab[lab.gap <= TOL]
    fea = fea[fea.gap <= TOL]
    j = lab.merge(fea, on="dataset", suffixes=("_lab", "_fea"))
    return j


def main() -> None:
    for pool, path in {"mixed": e3("e3_mixed"),
                       "single": e3("e3_single")}.items():
        if not path.exists():
            print(f"[{pool}] not run yet: {path.name}")
            continue
        df = pd.read_csv(path)
        df = df[~df.dataset.isin(EXCLUDE)]
        df, _ = guard(df)

        print()
        print("=" * 92)
        print(f"POOL: {pool}   arm L(label flips) against arm L(feature noise)")
        print("  same dataset, same n_train, same calibrated accuracy; only the mechanism differs")
        print("=" * 92)
        print(f"{'rule':<8}{'datasets':>9}{'label higher':>14}{'mean diff':>11}"
              f"{'Wilcoxon p':>13}{'acc diff':>10}{'families':>20}")
        print("-" * 92)

        for rule in ["top_3", "top_5"]:
            j = mechanism_table(df, rule)
            if j.empty or len(j) < 6:
                print(f"{rule:<8}{'not computable':>9}")
                continue
            diff = j.amb_l_lab - j.amb_l_fea
            _, p = wilcoxon(j.amb_l_lab, j.amb_l_fea, method="exact")
            acc = (j.acc_l_lab - j.acc_l_fea).mean()
            tacc = (j.test_l_lab - j.test_l_fea).mean()
            print(f"{rule:<8}{len(j):>9}{int((diff > 0).sum()):>10}/{len(j):<3}"
                  f"{diff.mean():>11.4f}{p:>11.3e}{'  *' if p < 0.05 else '   '}"
                  f"{acc:>+9.4f}{tacc:>+9.4f}"
                  f"{j.fam_l_lab.mean():>9.2f} vs {j.fam_l_fea.mean():.2f}")

        # Per-dataset detail for the headline rule, so the counter-examples are visible.
        j = mechanism_table(df, "top_3")
        if not j.empty:
            d = (j.assign(diff=j.amb_l_lab - j.amb_l_fea)
                  .loc[:, ["dataset", "amb_l_lab", "amb_l_fea", "diff"]]
                  .sort_values("diff"))
            print(f"\n  per-dataset, top_3 (ascending). Negative = feature arm more ambiguous:")
            for _, r in d.iterrows():
                flag = "  <-- counter-example" if r["diff"] <= 0 else ""
                print(f"    {r.dataset:<34}{r.amb_l_lab:>8.4f}{r.amb_l_fea:>9.4f}"
                      f"{r['diff']:>+10.4f}{flag}")


if __name__ == "__main__":
    main()
