"""Does predictive multiplicity grow as the training set shrinks?

The question is about what happens to individual predictions in the regime
where aggregate scores stop separating models. At each training size we

  1. fit a pool of candidate classifiers on the same subsample,
  2. keep those within epsilon of the best validation score (the empirical
     Rashomon set, following Marx, Calmon and Ustun, ICML 2020),
  3. measure, on a held-out test set that never changes size, how far the
     surviving models disagree about individual cases.

Ambiguity and discrepancy are theirs; what is new here is reading them as a
function of n. Two quantities are recorded side by side at every size: the
spread of test scores inside the Rashomon set (the aggregate view, which is
what a practitioner sees) and the ambiguity (the individual view, which they
do not). The hypothesis is that these come apart as n falls.

Every model is selected on validation data and measured on test data, so the
selection never sees the numbers it is judged by.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from data import load_all

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"

# Pre-specified before any result was looked at.
EPSILONS = (0.01, 0.05)       # Rashomon tolerance, in balanced accuracy
TOP_K = (3, 5)                # fixed-size near-optimal sets, to control set size
TEST_FRACTION = 0.30
N_TEST_SPLITS = 5             # independent test sets
N_TRAIN_DRAWS = 20            # training subsamples per (test split, size)
SEED = 20261103
FIXED_VAL_SIZE = 20           # V arm: validation size held constant across n


def single_family_pool(seed: int) -> dict[str, Pipeline]:
    """Twelve logistic regressions on a regularisation grid (E4).

    Marx, Calmon and Ustun (2020) define predictive multiplicity over a single
    model class; the heterogeneous pool below does not meet that definition, so
    part of the disagreement it measures is architectural rather than Rashomon
    multiplicity. This pool is the control: one family, one continuous axis,
    twelve members so that set sizes stay comparable with the main pool.

    Pre-specified in PREREG-V-E4.md before any run.
    """
    spec = {f"logreg_C{C:.4g}": LogisticRegression(C=float(C), max_iter=5000,
                                                   random_state=seed)
            for C in np.logspace(-3, 3, 12)}
    return {k: Pipeline([("scale", StandardScaler()), ("clf", v)]) for k, v in spec.items()}


def candidate_pool(seed: int) -> dict[str, Pipeline]:
    """A deliberately heterogeneous pool.

    Multiplicity that only appears between random seeds of one model family is
    a weaker claim than multiplicity across families, so the pool spans linear,
    kernel, instance-based, tree and probabilistic learners, with a few
    hyperparameter settings each.
    """
    spec: dict[str, object] = {
        "logreg_C0.1": LogisticRegression(C=0.1, max_iter=5000, random_state=seed),
        "logreg_C1": LogisticRegression(C=1.0, max_iter=5000, random_state=seed),
        "logreg_C10": LogisticRegression(C=10.0, max_iter=5000, random_state=seed),
        "lda": LinearDiscriminantAnalysis(),
        "gnb": GaussianNB(),
        "knn3": KNeighborsClassifier(n_neighbors=3),
        "knn5": KNeighborsClassifier(n_neighbors=5),
        "svc_rbf_C1": SVC(C=1.0, kernel="rbf", random_state=seed),
        "svc_rbf_C10": SVC(C=10.0, kernel="rbf", random_state=seed),
        "tree_d3": DecisionTreeClassifier(max_depth=3, random_state=seed),
        "tree_d5": DecisionTreeClassifier(max_depth=5, random_state=seed),
        "rf_100": RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=1),
    }
    return {k: Pipeline([("scale", StandardScaler()), ("clf", v)]) for k, v in spec.items()}


def balanced_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    out = []
    for c in (0, 1):
        mask = y_true == c
        if mask.sum() == 0:
            continue
        out.append(float((y_pred[mask] == c).mean()))
    return float(np.mean(out)) if out else float("nan")


def size_grid(pool_n: int, minority_frac: float) -> list[int]:
    """Geometric grid from the smallest viable size up to the pool.

    The floor is four per class: below that a stratified split cannot also
    hold out a validation set with both classes present.
    """
    floor = int(np.ceil(8 / max(minority_frac, 1e-9)))
    floor = max(floor, 20)
    if pool_n <= floor:
        return [pool_n]
    grid = np.geomspace(floor, pool_n, num=7)
    sizes = sorted({int(round(v)) for v in grid})
    return [s for s in sizes if s <= pool_n]


@dataclass
class Row:
    dataset: str
    clinical: bool
    n_train: int
    test_split: int
    train_draw: int
    rule: str
    param: float
    rashomon_size: int
    ambiguity: float
    discrepancy: float
    score_spread: float
    best_test: float
    worst_in_set_test: float
    selection_regret: float
    # Instrumentation added 5 Dec 2026. Every field below is derived from values
    # already computed in one_cell, so no random draw is consumed and the seven
    # columns above are bit-identical to the November panel. Verified by rerunning
    # the smoke configuration and diffing against results/multiplicity_smoke.csv.
    pool_size: int            # models that actually fitted, out of 12
    pool_val_spread: float    # max-min validation score across the WHOLE pool
    pool_test_spread: float   # max-min test score across the WHOLE pool
    pool_val_sd: float        # sd of validation scores across the whole pool
    n_val: int                # validation set size for this cell
    best_val: float           # best validation score


def one_cell(X, y, train_idx, val_idx, test_idx, seed,
             single_family: bool = False) -> list[dict]:
    """Fit the pool once, then read off multiplicity at each epsilon."""
    Xtr, ytr = X[train_idx], y[train_idx]
    Xva, yva = X[val_idx], y[val_idx]
    Xte, yte = X[test_idx], y[test_idx]
    n_val = len(val_idx)

    pool = single_family_pool(seed) if single_family else candidate_pool(seed)
    names, val_scores, test_scores, preds = [], [], [], []
    for name, model in pool.items():
        try:
            model.fit(Xtr, ytr)
            pv = model.predict(Xva)
            pt = model.predict(Xte)
        except Exception:
            continue
        names.append(name)
        val_scores.append(balanced_accuracy(yva, pv))
        test_scores.append(balanced_accuracy(yte, pt))
        preds.append(pt)

    if len(names) < 2:
        return []

    val_scores = np.asarray(val_scores)
    test_scores = np.asarray(test_scores)
    preds = np.vstack(preds)                       # (models, test points)

    # the model a practitioner would deploy: best on validation
    baseline = int(np.argmax(val_scores))
    out = []

    # Two ways of choosing the set of near-optimal models.
    #
    #  - epsilon-ball: the definition in the literature. Its membership count
    #    moves with n, which makes ambiguity incomparable across sizes, so it
    #    cannot answer the sample-size question on its own.
    #  - top-k: a fixed number of models, which holds set size constant and
    #    isolates the effect of n.
    selections: list[tuple[str, float, np.ndarray]] = []
    for eps in EPSILONS:
        selections.append(
            (f"eps_{eps}", eps,
             np.flatnonzero(val_scores >= val_scores[baseline] - eps)))
    order = np.argsort(-val_scores, kind="stable")
    for k in TOP_K:
        if k <= len(val_scores):
            selections.append((f"top_{k}", float(k), order[:k]))

    for rule, param, keep in selections:
        if keep.size < 2:
            # a set of one has no multiplicity by definition; record it as zero
            amb = disc = 0.0
            spread = 0.0
            worst = float(test_scores[baseline])
        else:
            sub = preds[keep]
            # ambiguity: share of test points on which the set disagrees at all
            amb = float(np.mean(sub.min(axis=0) != sub.max(axis=0)))
            # discrepancy: largest share of flips against the deployed model
            flips = (sub != preds[baseline]).mean(axis=1)
            disc = float(flips.max())
            spread = float(test_scores[keep].max() - test_scores[keep].min())
            worst = float(test_scores[keep].min())
        out.append(dict(
            rule=rule,
            param=param,
            rashomon_size=int(max(keep.size, 1)),
            ambiguity=amb,
            discrepancy=disc,
            score_spread=spread,
            best_test=float(test_scores.max()),
            worst_in_set_test=worst,
            selection_regret=float(test_scores.max() - test_scores[baseline]),
            # --- instrumentation, constant within a cell across the four rules ---
            # pool_val_spread is the quantity the Neurocomputing 2026 mechanism
            # concerns: how widely the pool's scores are spread decides how many
            # models an epsilon-ball admits. score_spread above is a different
            # thing -- the spread WITHIN the already-selected set.
            pool_size=int(len(val_scores)),
            pool_val_spread=float(val_scores.max() - val_scores.min()),
            pool_test_spread=float(test_scores.max() - test_scores.min()),
            pool_val_sd=float(val_scores.std(ddof=0)),
            n_val=int(n_val),
            best_val=float(val_scores[baseline]),
        ))
    return out


def _environment() -> dict:
    """The numerical stack, recorded with every run so drift can be attributed."""
    import platform
    import sys
    import sklearn
    import scipy
    env = dict(python=sys.version.split()[0], platform=platform.platform(),
               machine=platform.machine(), numpy=np.__version__,
               scipy=scipy.__version__, sklearn=sklearn.__version__, blas=None)
    try:
        cfg = np.show_config(mode="dicts") or {}
        env["blas"] = cfg.get("Build Dependencies", {}).get("blas", {}).get("name")
    except Exception:
        pass
    return env


def cell_seed(dataset: str, test_split: int, n_train: int, draw: int) -> int:
    """A seed determined by the cell's own coordinates, not by iteration order.

    The November panel drew every seed from one shared stream, so a single
    dataset dropping out shifted every later draw and changed 43,680 of 74,384
    matched cells. Deriving the seed from (dataset, split, size, draw) makes a
    cell's randomness depend only on its own identity, so adding, removing or
    reordering datasets leaves every other cell untouched.
    """
    key = f"{SEED}|{dataset}|{test_split}|{n_train}|{draw}".encode()
    return int.from_bytes(hashlib.blake2b(key, digest_size=4).digest(), "big")


def run(smoke: bool = False, panel: bool = False,
        fixed_val: bool = False, single_family: bool = False) -> pd.DataFrame:
    if panel:
        from panel import load_pinned
        datasets, _log = load_pinned()
    else:
        datasets = load_all()
    n_splits = 2 if smoke else N_TEST_SPLITS
    n_draws = 3 if smoke else N_TRAIN_DRAWS

    rows: list[Row] = []
    for ds in datasets:
        outer = StratifiedShuffleSplit(n_splits=n_splits, test_size=TEST_FRACTION,
                                       random_state=SEED)
        for t, (pool_idx, test_idx) in enumerate(outer.split(ds.X, ds.y)):
            y_pool = ds.y[pool_idx]
            sizes = size_grid(len(pool_idx), ds.minority_frac)
            if smoke:
                sizes = sizes[:3]
            for n_train in sizes:
                for r in range(n_draws):
                    seed = cell_seed(ds.name, t, n_train, r)
                    # carve train+validation out of the pool, stratified
                    inner = StratifiedShuffleSplit(
                        n_splits=1, train_size=n_train, random_state=seed)
                    try:
                        sub_tr, sub_rest = next(inner.split(ds.X[pool_idx], y_pool))
                    except ValueError:
                        continue
                    # validation: a fixed slice of what is left, capped so it
                    # does not grow without bound on the larger pools
                    # V: with fixed_val the validation set is held at 20 for every
                    # n, so that selection noise no longer varies with n. 20 is
                    # the value the original rule already uses at the smallest
                    # sizes, so this removes a varying quantity rather than
                    # introducing a new one. Pre-specified in PREREG-V-E4.md.
                    if fixed_val:
                        n_val = int(min(FIXED_VAL_SIZE, len(sub_rest)))
                    else:
                        n_val = int(min(max(20, 0.5 * n_train), len(sub_rest)))
                    val_pick = np.random.default_rng(seed).choice(
                        sub_rest, size=n_val, replace=False)
                    if len(np.unique(y_pool[val_pick])) < 2:
                        continue
                    cells = one_cell(ds.X, ds.y, pool_idx[sub_tr], pool_idx[val_pick],
                                     test_idx, seed, single_family=single_family)
                    for c in cells:
                        rows.append(Row(dataset=ds.name, clinical=ds.clinical,
                                        n_train=n_train, test_split=t, train_draw=r,
                                        **c))
        print(f"  {ds.name}: done", flush=True)

    frame = pd.DataFrame([asdict(r) for r in rows])
    RESULTS.mkdir(parents=True, exist_ok=True)
    # Cell naming for the 2x2 in PREREG-V-E4.md. Cell A keeps the original file
    # name so it overwrites and must reproduce the November panel; the other
    # three cells write to their own files and touch nothing.
    suffix = ("_fixedval" if fixed_val else "") + ("_singlefam" if single_family else "")
    base = ("multiplicity_smoke" if smoke else
            "multiplicity_panel" if panel else "multiplicity_v2")
    name = f"{base}{suffix}.csv"
    frame.to_csv(RESULTS / name, index=False)
    meta = dict(seed=SEED, epsilons=list(EPSILONS), top_k=list(TOP_K), test_fraction=TEST_FRACTION,
                n_test_splits=n_splits, n_train_draws=n_draws,
                n_rows=len(frame), smoke=smoke,
                fixed_val=fixed_val, fixed_val_size=FIXED_VAL_SIZE if fixed_val else None,
                single_family=single_family,
                # Recorded so a difference on another machine can be attributed.
                # Results are byte-identical on one machine; across machines a
                # different BLAS sums floating point in a different order, which
                # can flip a near-tie for the last place in a top-k set. The
                # conclusions are stable across realisations (see
                # REPRODUCIBILITY-DEFECT.md section 4); individual cells are not
                # guaranteed to be.
                environment=_environment())
    meta_base = ("meta_smoke" if smoke else "meta_panel" if panel else "meta")
    (RESULTS / f"{meta_base}{suffix}.json").write_text(json.dumps(meta, indent=2))
    print(f"wrote {RESULTS / name}  ({len(frame)} rows)")
    return frame


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--panel", action="store_true")
    ap.add_argument("--fixed-val", action="store_true",
                    help="V arm: hold the validation set at FIXED_VAL_SIZE for every n")
    ap.add_argument("--single-family", action="store_true",
                    help="E4 arm: replace the pool with 12 logistic regressions")
    args = ap.parse_args()
    run(smoke=args.smoke, panel=args.panel,
        fixed_val=args.fixed_val, single_family=args.single_family)
