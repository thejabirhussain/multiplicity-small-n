"""Full-resolution selection-rule comparison for the revision.

Re-runs the paper's cell-B design (validation fixed at 20, twelve-family pool)
with the paper's own code, seeds and pinned panel, and evaluates EIGHT selection
rules on each set of fits instead of four:

  eps_ba_{0.01,0.05}   the paper's rule, on validation balanced accuracy
  eps_auc_{0.01,0.05}  the same tolerance on validation AUC (continuous score)
  eps_se               tolerance = 1 bootstrap SE of the best model's score
  eps_ci               tolerance = 1.96 bootstrap SE  (Hsu & Calmon's O(1/sqrt(n)) slack)
  floor3               eps=0.01, but fall back to top-3 when fewer than 3 survive
  confset              keep models not significantly worse than the best
                       (paired bootstrap over validation points, 95%)
  top_{3,5}            fixed-size controls

Also records the granularity of the validation metric per cell.
Read-only with respect to the paper repository: writes only to this directory.
"""
import sys, os, time
import numpy as np, pandas as pd
REPO = "/Users/shaikmohammedjabirhussain/Documents/JABIR_EDUCATION/papers/multiplicity-small-n"
sys.path.insert(0, os.path.join(REPO, "src"))
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.metrics import roc_auc_score
import experiment as E
from panel import load_pinned

N_SPLITS = int(os.environ.get("NSPLITS", E.N_TEST_SPLITS))
N_DRAWS  = int(os.environ.get("NDRAWS", E.N_TRAIN_DRAWS))
N_BOOT   = 200
SHARD = int(os.environ.get("SHARD", 0))
NSHARD = int(os.environ.get("NSHARD", 1))
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   f"rules_cellB{SHARD if NSHARD > 1 else ''}.csv")


def scores_of(model, X):
    if hasattr(model, "predict_proba"):
        try: return model.predict_proba(X)[:, 1]
        except Exception: pass
    return model.decision_function(X)


def measures(preds, keep, baseline):
    """Ambiguity and discrepancy over the selected set, as the paper defines them."""
    if keep.size < 2:
        return 0.0, 0.0
    sub = preds[keep]
    amb = float(np.mean(sub.min(axis=0) != sub.max(axis=0)))
    disc = float(((sub != preds[baseline]).mean(axis=1)).max())
    return amb, disc


def boot_ba(yva, pv_matrix, rng, n_boot=N_BOOT):
    """Bootstrap balanced accuracy over validation POINTS, shared across models.

    Resampling with replacement is equivalent to drawing multinomial counts over
    the original points, so the whole bootstrap is two matrix products per class
    rather than a Python loop. Returns (n_boot, n_models). The same resample is
    used for every model, which keeps the comparison paired.
    """
    n = len(yva)
    counts = rng.multinomial(n, np.full(n, 1.0 / n), size=n_boot).astype(float)
    correct = (pv_matrix == yva[None, :]).astype(float)       # (models, n)
    total = np.zeros((n_boot, pv_matrix.shape[0]))
    used = 0
    for c in (0, 1):
        mask = (yva == c).astype(float)
        den = counts @ mask                                   # (n_boot,)
        if not mask.any():
            continue
        num = counts @ (correct * mask[None, :]).T            # (n_boot, models)
        with np.errstate(invalid="ignore", divide="ignore"):
            total += np.where(den[:, None] > 0, num / np.maximum(den, 1)[:, None], 0.0)
        used += 1
    return total / max(used, 1)


rows = []
datasets, _ = load_pinned()
t0 = time.time()
for di, ds in enumerate(datasets):
    if di % NSHARD != SHARD:            # content-addressed seeds make sharding safe
        continue
    outer = StratifiedShuffleSplit(n_splits=N_SPLITS, test_size=E.TEST_FRACTION,
                                   random_state=E.SEED)
    for t, (pool_idx, test_idx) in enumerate(outer.split(ds.X, ds.y)):
        y_pool = ds.y[pool_idx]
        for n_train in E.size_grid(len(pool_idx), ds.minority_frac):
            for r in range(N_DRAWS):
                seed = E.cell_seed(ds.name, t, n_train, r)
                inner = StratifiedShuffleSplit(n_splits=1, train_size=n_train,
                                               random_state=seed)
                try: sub_tr, sub_rest = next(inner.split(ds.X[pool_idx], y_pool))
                except ValueError: continue
                n_val = int(min(E.FIXED_VAL_SIZE, len(sub_rest)))
                val_pick = np.random.default_rng(seed).choice(sub_rest, size=n_val,
                                                              replace=False)
                if len(np.unique(y_pool[val_pick])) < 2: continue
                tr, va = pool_idx[sub_tr], pool_idx[val_pick]
                Xtr, ytr = ds.X[tr], ds.y[tr]
                Xva, yva = ds.X[va], ds.y[va]
                Xte, yte = ds.X[test_idx], ds.y[test_idx]

                vb, vauc, preds, vpred = [], [], [], []
                for name, m in E.candidate_pool(seed).items():
                    try:
                        m.fit(Xtr, ytr)
                        pv, pt = m.predict(Xva), m.predict(Xte)
                        sv = scores_of(m, Xva)
                    except Exception:
                        continue
                    vb.append(E.balanced_accuracy(yva, pv))
                    try: vauc.append(float(roc_auc_score(yva, sv)))
                    except Exception: vauc.append(np.nan)
                    preds.append(pt); vpred.append(pv)
                if len(vb) < 2: continue
                vb = np.asarray(vb); vauc = np.asarray(vauc)
                preds = np.vstack(preds); vpred = np.vstack(vpred)
                if np.isnan(vauc).any(): continue

                base = int(np.argmax(vb))
                srt = np.sort(vb)[::-1]
                rec = dict(dataset=ds.name, n_train=n_train, test_split=t, draw=r,
                           n_val=n_val, n_models=len(vb),
                           nuniq_ba=int(len(np.unique(vb))),
                           nuniq_auc=int(len(np.unique(vauc))),
                           ntied_best_ba=int((vb == vb.max()).sum()),
                           gap2_ba=float(srt[0] - srt[1]),
                           pool_val_spread=float(vb.max() - vb.min()))

                # bootstrap once per cell, reused by eps_se, eps_ci and confset
                rng = np.random.default_rng(seed ^ 0x5EED)
                bs = boot_ba(yva, vpred, rng)
                se_best = float(np.nanstd(bs[:, base], ddof=1))
                rec["se_best"] = se_best
                diff = bs[:, base][:, None] - bs          # best minus each model
                lo = np.nanpercentile(diff, 2.5, axis=0)  # CI for the gap to the best

                sels = {
                    "eps_ba_0.01":  np.flatnonzero(vb >= vb[base] - 0.01),
                    "eps_ba_0.05":  np.flatnonzero(vb >= vb[base] - 0.05),
                    "eps_auc_0.01": np.flatnonzero(vauc >= vauc.max() - 0.01),
                    "eps_auc_0.05": np.flatnonzero(vauc >= vauc.max() - 0.05),
                    "eps_se":       np.flatnonzero(vb >= vb[base] - se_best),
                    "eps_ci":       np.flatnonzero(vb >= vb[base] - 1.96 * se_best),
                    "confset":      np.flatnonzero(lo <= 0),
                }
                order = np.argsort(-vb, kind="stable")
                sels["top_3"] = order[:3]
                sels["top_5"] = order[:5]
                k3 = sels["eps_ba_0.01"]
                sels["floor3"] = k3 if k3.size >= 3 else order[:3]

                for rule, keep in sels.items():
                    amb, disc = measures(preds, keep, base)
                    rec[f"size__{rule}"] = int(max(keep.size, 1))
                    rec[f"amb__{rule}"] = amb
                    rec[f"disc__{rule}"] = disc
                rows.append(rec)
    print(f"{ds.name}: {len(rows)} cells, {time.time()-t0:.0f}s", flush=True)

pd.DataFrame(rows).to_csv(OUT, index=False)
print("wrote", OUT, len(rows), "cells", round(time.time()-t0, 1), "s")
