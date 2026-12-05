"""E3 analysis: calibrate the degradation, then run the pre-registered test.

Separated from e3.py so the calibration is visible and can be re-run without
refitting anything. Every threshold below was fixed in E3_DESIGN.md before the
sweep was run.

Order of operations, as pre-specified:
  1. Degeneracy guard, per cell: drop cells with best validation balanced
     accuracy < 0.55, or where any selected model predicts a single class.
  2. Calibrate per (dataset, pool, mechanism): choose the degradation amount
     whose mean VALIDATION accuracy in arm L is closest to arm S's. Validation
     only -- test accuracy is never used to select.
  3. If the best achievable |delta validation accuracy| exceeds 0.02, the
     dataset is reported uncalibratable for that mechanism and excluded from the
     primary test, but listed in full.
  4. Paired Wilcoxon on ambiguity, arm S against arm L at the chosen amount,
     dataset as the unit, top-3 and top-5 separately. Discrepancy as secondary.

Reading, fixed in advance (E3_DESIGN.md section 1):
  S ~ L   -> H0. The effect is accuracy. The paper becomes the measurement result.
  S >  L  -> H1. Sample size acts on multiplicity beyond accuracy.
  S <  L  -> uninterpretable on its own; see the design tension in section 2.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parent.parent
EXCLUDE = {"parkinsons", "sonar"}
TOL = 0.02
MIN_VAL_ACC = 0.55


def guard(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    before = len(df)
    bad_acc = df.best_val < MIN_VAL_ACC
    bad_cls = df.single_class_in_set.astype(bool)
    kept = df[~(bad_acc | bad_cls)]
    return kept, dict(before=before, dropped_low_acc=int(bad_acc.sum()),
                      dropped_single_class=int(bad_cls.sum()), after=len(kept))


def calibrate(df: pd.DataFrame, rule: str, mechanism: str) -> pd.DataFrame:
    """Per dataset: pick the amount whose mean validation accuracy matches arm S."""
    d = df[(df.rule == rule) & (df.mechanism.isin(["none", mechanism]))]
    rows = []
    for ds, g in d.groupby("dataset"):
        s = g[g.arm == "S"]
        l = g[g.arm == "L"]
        if s.empty or l.empty:
            continue
        acc_s = s.best_val.mean()
        prof = l.groupby("amount").best_val.mean()
        gaps = (prof - acc_s).abs()
        amt = float(gaps.idxmin())
        rows.append(dict(dataset=ds, amount=amt, acc_s=acc_s,
                         acc_l=float(prof.loc[amt]), gap=float(gaps.min()),
                         amb_s=s.ambiguity.mean(),
                         amb_l=l[l.amount == amt].ambiguity.mean(),
                         disc_s=s.discrepancy.mean(),
                         disc_l=l[l.amount == amt].discrepancy.mean(),
                         fam_s=s.n_distinct_families.mean(),
                         fam_l=l[l.amount == amt].n_distinct_families.mean()))
    return pd.DataFrame(rows)


def test(cal: pd.DataFrame, col_s: str, col_l: str):
    ok = cal[cal.gap <= TOL]
    if len(ok) < 6:
        return None
    diff = ok[col_s] - ok[col_l]
    if diff.abs().sum() == 0:
        return None
    stat, p = wilcoxon(ok[col_s], ok[col_l])
    return dict(n=len(ok), higher_S=int((diff > 0).sum()), mean=diff.mean(), p=p)


def main() -> None:
    files = {"mixed": ROOT / "results" / "e3_mixed.csv",
             "single": ROOT / "results" / "e3_single.csv"}
    any_found = False
    for pool, path in files.items():
        if not path.exists():
            print(f"[{pool}] not run yet: {path.name}")
            continue
        any_found = True
        df = pd.read_csv(path)
        df = df[~df.dataset.isin(EXCLUDE)]
        df, g = guard(df)

        print()
        print("=" * 96)
        print(f"POOL: {pool}      guard dropped {g['before']-g['after']} of {g['before']} cells "
              f"(low acc {g['dropped_low_acc']}, single-class set {g['dropped_single_class']})")
        print("=" * 96)

        for mech in ["label", "feature"]:
            print(f"\n--- degradation mechanism: {mech} ---")
            print(f"{'rule':<9}{'outcome':<13}{'datasets':>9}{'S higher':>11}"
                  f"{'mean S-L':>11}{'Wilcoxon p':>13}{'uncalib':>9}")
            print("-" * 96)
            for rule in ["top_3", "top_5"]:
                cal = calibrate(df, rule, mech)
                if cal.empty:
                    print(f"{rule:<9}{'no data':<13}")
                    continue
                unc = int((cal.gap > TOL).sum())
                for label, cs, cl in [("ambiguity", "amb_s", "amb_l"),
                                      ("discrepancy", "disc_s", "disc_l")]:
                    r = test(cal, cs, cl)
                    if r is None:
                        print(f"{rule:<9}{label:<13}{'not computable':>9}")
                        continue
                    star = " *" if r["p"] < 0.05 else "  "
                    print(f"{rule:<9}{label:<13}{r['n']:>9}{r['higher_S']:>7}/{r['n']:<3}"
                          f"{r['mean']:>11.4f}{r['p']:>11.3e}{star}{unc:>9}")

            cal = calibrate(df, "top_3", mech)
            if not cal.empty:
                ok = cal[cal.gap <= TOL]
                print(f"\n  calibration quality: median |delta val acc| = {cal.gap.median():.4f}, "
                      f"max among included = {ok.gap.max() if len(ok) else float('nan'):.4f}")
                print(f"  chosen amounts: {sorted(ok.amount.unique().tolist())}")
                if len(ok):
                    print(f"  set composition (distinct families) S {ok.fam_s.mean():.2f} "
                          f"vs L {ok.fam_l.mean():.2f}")
                if len(cal) - len(ok):
                    print(f"  uncalibratable datasets: "
                          f"{sorted(cal[cal.gap > TOL].dataset.tolist())}")

    if not any_found:
        print("No E3 output found. Run: .venv/bin/python src/e3.py [--single-family]")
        sys.exit(1)


if __name__ == "__main__":
    main()
