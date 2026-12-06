"""E3 — interventional separation of sample size from accuracy.

Design: E3_DESIGN.md, written 24 November and approved 5 December with the three
decisions answered as recommended there (two degradation mechanisms; calibrate on
the best model's validation accuracy; match means, not distributions).

Logic. The objection to the headline is that smaller training sets produce less
accurate models, and less accurate models disagree more by construction. E1 and
E2 conditioned on measured accuracy, which cannot work: accuracy at small n is
measured with more noise, so matching on the observed value leaves the small-n
arm with lower true accuracy, a bias pointing toward the conclusion we want.
E3 stops conditioning and starts manipulating. A large training set is degraded
until its achieved accuracy equals that of a small one, and multiplicity is
compared. Because accuracy is set by intervention, that bias cannot arise.

This script only runs the sweep and records everything. Calibration of rho* and
the hypothesis test live in analyse_e3.py, so the calibration choices are visible
and can be re-run without refitting anything.

ADDENDUM TO THE PRE-REGISTRATION, fixed here before the first run:
  * The feature-noise grid was not specified in E3_DESIGN.md. It is fixed now as
    sigma in {0, 0.1, 0.2, 0.3, 0.45, 0.6, 0.8, 1.0, 1.3}, in units of the
    standardised feature's standard deviation: nine values, matching the label
    grid's cardinality, spanning none to heavy.
  * E3 is run on BOTH pools. E3_DESIGN.md held the 12-family pool fixed, but the
    2x2 of 5 December showed roughly 45 per cent of the measured ambiguity in
    that pool is architectural, so a result there alone would inherit that
    limitation. The single-family pool is the stricter test and both are reported.
  * Test labels and test features are never degraded. Only the training split is.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit

from experiment import (EPSILONS, TOP_K, TEST_FRACTION, N_TEST_SPLITS,
                        N_TRAIN_DRAWS, FIXED_VAL_SIZE, balanced_accuracy,
                        candidate_pool, single_family_pool, size_grid, cell_seed,
                        _environment)

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"

# Pre-specified before any E3 result was inspected.
SEED_E3 = 20261124
RHO_GRID = (0.0, 0.02, 0.05, 0.08, 0.12, 0.16, 0.20, 0.25, 0.30)   # label flips
SIGMA_GRID = (0.0, 0.1, 0.2, 0.3, 0.45, 0.6, 0.8, 1.0, 1.3)        # feature noise
CALIBRATION_TOLERANCE = 0.02      # |delta validation accuracy| or uncalibratable
MIN_VAL_ACC = 0.55                # degeneracy guard


def degrade(Xtr, ytr, mechanism: str, amount: float, rng) -> tuple[np.ndarray, np.ndarray]:
    """Lower achievable accuracy on the TRAINING data only.

    label: flip a fraction `amount` of training labels, chosen uniformly.
    feature: add Gaussian noise of sd `amount` to each standardised feature.
             Standardisation uses the training split's own statistics, so the
             noise scale means the same thing on every dataset.
    """
    X, y = Xtr.copy(), ytr.copy()
    if amount <= 0:
        return X, y
    if mechanism == "label":
        k = int(round(amount * len(y)))
        if k > 0:
            idx = rng.choice(len(y), size=k, replace=False)
            y[idx] = 1 - y[idx]
    elif mechanism == "feature":
        sd = X.std(axis=0, ddof=0)
        sd[sd == 0] = 1.0
        X = X + rng.normal(0.0, amount, size=X.shape) * sd
    else:
        raise ValueError(mechanism)
    return X, y


@dataclass
class E3Row:
    dataset: str
    pool: str                 # "mixed" or "single"
    mechanism: str            # "label" or "feature"
    arm: str                  # "S" (small, clean) or "L" (large, degraded)
    amount: float             # rho or sigma; 0.0 for arm S
    n_train: int
    test_split: int
    train_draw: int
    rule: str
    param: float
    rashomon_size: int
    ambiguity: float
    discrepancy: float
    best_val: float           # max over the pool: biased by the winner's curse
    pool_val_mean: float      # mean over the whole pool: unbiased, no selection
    best_test: float
    mean_set_val: float       # reported so a reviewer can see whole-set comparability
    n_distinct_families: int  # E5 diagnostic: composition of the selected set
    single_class_in_set: bool # degeneracy guard
    pool_size: int


def _family(name: str) -> str:
    """Coarse family label, for the set-composition diagnostic."""
    for key in ("logreg", "lda", "gnb", "knn", "svc", "tree", "rf"):
        if name.startswith(key):
            return key
    return "other"


def one_cell(X, y, tr, va, te, seed, single_family: bool,
             mechanism: str, amount: float) -> list[dict]:
    rng = np.random.default_rng(seed ^ 0x5EED)
    Xtr, ytr = degrade(X[tr], y[tr], mechanism, amount, rng)
    Xva, yva, Xte, yte = X[va], y[va], X[te], y[te]

    pool = single_family_pool(seed) if single_family else candidate_pool(seed)
    names, vs, ts, preds = [], [], [], []
    for name, model in pool.items():
        try:
            model.fit(Xtr, ytr)
            pv, pt = model.predict(Xva), model.predict(Xte)
        except Exception:
            continue
        names.append(name)
        vs.append(balanced_accuracy(yva, pv))
        ts.append(balanced_accuracy(yte, pt))
        preds.append(pt)
    if len(names) < 2:
        return []

    vs, ts, preds = np.asarray(vs), np.asarray(ts), np.vstack(preds)
    baseline = int(np.argmax(vs))

    sel = [(f"eps_{e}", e, np.flatnonzero(vs >= vs[baseline] - e)) for e in EPSILONS]
    order = np.argsort(-vs, kind="stable")
    sel += [(f"top_{k}", float(k), order[:k]) for k in TOP_K if k <= len(vs)]

    out = []
    for rule, param, keep in sel:
        if keep.size < 2:
            amb = disc = 0.0
            single_cls = bool(len(np.unique(preds[baseline])) < 2)
            fams, mean_val = 1, float(vs[baseline])
        else:
            sub = preds[keep]
            amb = float(np.mean(sub.min(axis=0) != sub.max(axis=0)))
            disc = float(((sub != preds[baseline]).mean(axis=1)).max())
            single_cls = bool(any(len(np.unique(r)) < 2 for r in sub))
            fams = len({_family(names[i]) for i in keep})
            mean_val = float(vs[keep].mean())
        out.append(dict(rule=rule, param=param,
                        rashomon_size=int(max(keep.size, 1)),
                        ambiguity=amb, discrepancy=disc,
                        best_val=float(vs[baseline]),
                        pool_val_mean=float(vs.mean()),
                        best_test=float(ts.max()),
                        mean_set_val=mean_val, n_distinct_families=fams,
                        single_class_in_set=single_cls, pool_size=int(len(vs))))
    return out


def run(single_family: bool = False, smoke: bool = False,
        n_datasets: int = 3, shard: str | None = None) -> pd.DataFrame:
    """`shard` is "i/n": run only datasets i, i+n, i+2n, ... of the pinned panel.

    Sharding cannot change any recorded value. Every cell's seed is derived by
    hash from the cell's own coordinates (dataset name, split, n_train, draw,
    mechanism, amount) and the outer split uses a fixed random_state, so a cell's
    result does not depend on which datasets ran alongside it or in what order.
    That is exactly the property the 5 December reproducibility fix installed.
    Interleaved rather than contiguous so the expensive datasets spread evenly.
    Verified in SHARD-VERIFICATION.txt.
    """
    from panel import load_pinned
    datasets, _ = load_pinned()
    if smoke:
        datasets = datasets[:n_datasets]
    if shard:
        i, n = (int(x) for x in shard.split("/"))
        datasets = datasets[i::n]
        print(f"shard {i}/{n}: {[d.name for d in datasets]}", flush=True)
    n_splits = 2 if smoke else N_TEST_SPLITS
    n_draws = 3 if smoke else N_TRAIN_DRAWS
    pool_name = "single" if single_family else "mixed"

    rows: list[E3Row] = []
    for ds in datasets:
        outer = StratifiedShuffleSplit(n_splits=n_splits, test_size=TEST_FRACTION,
                                       random_state=SEED_E3)
        for t, (pool_idx, test_idx) in enumerate(outer.split(ds.X, ds.y)):
            y_pool = ds.y[pool_idx]
            # size_grid's largest point is the whole pool, which leaves nothing
            # for validation, so those cells are skipped and never reach the
            # panel. The effective largest size is the largest that still leaves
            # FIXED_VAL_SIZE points over. The main study has the same behaviour
            # implicitly; here it is made explicit so the two arms are the sizes
            # the panel actually contains.
            sizes = [s for s in size_grid(len(pool_idx), ds.minority_frac)
                     if len(pool_idx) - s >= FIXED_VAL_SIZE]
            if len(sizes) < 2:
                continue
            n_min, n_max = sizes[0], sizes[-1]

            # (arm, n_train, mechanism, amount) configurations for this split.
            configs = [("S", n_min, "none", 0.0)]
            for mech, grid in (("label", RHO_GRID), ("feature", SIGMA_GRID)):
                for a in grid:
                    configs.append(("L", n_max, mech, float(a)))

            for arm, n_train, mech, amount in configs:
                for r in range(n_draws):
                    seed = cell_seed(f"{ds.name}|e3|{pool_name}|{mech}|{amount}",
                                     t, n_train, r)
                    inner = StratifiedShuffleSplit(n_splits=1, train_size=n_train,
                                                   random_state=seed)
                    try:
                        sub_tr, sub_rest = next(inner.split(ds.X[pool_idx], y_pool))
                    except ValueError:
                        continue
                    # Validation is held at FIXED_VAL_SIZE for every n. The 2x2
                    # showed the effect survives this, and holding it fixed here
                    # removes one difference between the two arms.
                    n_val = int(min(FIXED_VAL_SIZE, len(sub_rest)))
                    val_pick = np.random.default_rng(seed).choice(
                        sub_rest, size=n_val, replace=False)
                    if len(np.unique(y_pool[val_pick])) < 2:
                        continue
                    for c in one_cell(ds.X, ds.y, pool_idx[sub_tr],
                                      pool_idx[val_pick], test_idx, seed,
                                      single_family, mech, amount):
                        rows.append(E3Row(dataset=ds.name, pool=pool_name,
                                          mechanism=mech, arm=arm, amount=amount,
                                          n_train=n_train, test_split=t,
                                          train_draw=r, **c))
        print(f"  {ds.name}: done", flush=True)

    frame = pd.DataFrame([asdict(r) for r in rows])
    RESULTS.mkdir(parents=True, exist_ok=True)
    if shard:
        i, n = (int(x) for x in shard.split("/"))
        out = RESULTS / "shards"
        out.mkdir(exist_ok=True)
        name = f"shards/e3{'_smoke' if smoke else ''}_{pool_name}_{i}of{n}.csv"
    else:
        name = f"e3{'_smoke' if smoke else ''}_{pool_name}.csv"
    frame.to_csv(RESULTS / name, index=False)
    if shard:
        print(f"wrote {RESULTS / name}  ({len(frame)} rows)")
        return frame
    (RESULTS / f"meta_e3_{pool_name}.json").write_text(json.dumps(dict(
        seed=SEED_E3, rho_grid=list(RHO_GRID), sigma_grid=list(SIGMA_GRID),
        calibration_tolerance=CALIBRATION_TOLERANCE, min_val_acc=MIN_VAL_ACC,
        fixed_val_size=FIXED_VAL_SIZE, pool=pool_name, n_rows=len(frame),
        smoke=smoke, environment=_environment()), indent=2))
    print(f"wrote {RESULTS / name}  ({len(frame)} rows)")
    return frame


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--single-family", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--n-datasets", type=int, default=3)
    ap.add_argument("--shard", type=str, default=None,
                    help='"i/n": run only datasets i, i+n, ... of the panel')
    a = ap.parse_args()
    run(single_family=a.single_family, smoke=a.smoke, n_datasets=a.n_datasets,
        shard=a.shard)
