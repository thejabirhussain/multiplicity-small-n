# Reproducibility defect — found 5 December 2026

**The November panel does not reproduce from the repository.** Rerunning
`src/experiment.py --panel` with `SEED = 20261103` unchanged produced a different panel.
This must be fixed before submission, and it must be disclosed in the paper.

---

## 1. What was observed

A SHA-256 backup of `results/multiplicity_panel.csv` was taken before the rerun. Comparing:

| | November | Rerun |
|---|---|---|
| rows | 76,792 | 76,788 |
| datasets | 32 | 32 |

Matching cells on `(dataset, n_train, test_split, train_draw, rule)` gives 74,384 common
cells. Of those:

| Column | Rows differing | Max absolute difference |
|---|---|---|
| ambiguity | **43,680** | 0.831 |
| discrepancy | 42,969 | 0.661 |
| rashomon_size | 19,124 | 11 |
| best_test | 43,148 | 0.322 |
| selection_regret | 46,424 | 0.409 |

**More than half the cells changed.** This is not drift at the last decimal place; individual
cells differ by up to 0.83 in ambiguity.

---

## 2. Two independent causes

### 2.1 Dataset membership is not pinned

`src/panel.py` walks `results/candidate_datasets.csv` and keeps the **first 32 that fetch and
pass the post-clean checks**. A dataset that fails to download is silently replaced by the next
candidate.

That happened. The run log shows OpenML cache invalidation and re-download for several
datasets, and the outcome was:

- **`divorce_prediction` dropped out** (present in November, absent from the rerun)
- **`fri_c1_250_5` took its place** (absent in November, present in the rerun)

`divorce_prediction` was one of the two reported counter-examples — near-separable, with
ambiguity 0.003–0.030. Losing it changes the panel composition.

**A panel defined by "whichever 32 downloaded successfully today" is not a fixed sample.**

### 2.2 Seeds come from one shared sequential stream

`src/experiment.py` line 201 creates a single `rng_master`, and every cell draws its seed from
it in iteration order:

```python
rng_master = np.random.default_rng(SEED)
...
seed = int(rng_master.integers(0, 2**31 - 1))
```

Any change upstream — one dataset swapped, one different size grid, one skipped cell — shifts
every subsequent draw. A single substitution early in the list therefore re-randomises the
whole remainder of the panel. This explains why 43,680 cells changed when only one dataset did.

---

## 3. The fix, for approval before implementing

1. **Pin the panel.** Record the 32 `data_id` values and each dataset's row count and checksum
   in a committed manifest. `load_panel` loads exactly those and **fails loudly** if any is
   missing, rather than substituting. A substitution must be a visible error, not a silent one.
2. **Derive each seed from its own coordinates**, not from a shared stream:
   ```python
   seed = int(hashlib.blake2b(f"{SEED}|{ds.name}|{t}|{n_train}|{r}".encode(),
                              digest_size=4).hexdigest(), 16)
   ```
   Then a cell's seed depends only on its own identity. Adding, removing or reordering
   datasets leaves every other cell untouched.
3. **Re-run once more after the fix** and confirm two consecutive runs are byte-identical.

---

## 4. Does this invalidate the results?

**No, and there is direct evidence for that.**

The rerun is an independent random realisation on a nearly identical panel. If the findings
were artefacts of one lucky draw, they would move. They did not:

| Primary outcome (top-3 ambiguity) | November | Rerun |
|---|---|---|
| higher at small *n* | 28/30 | **29/30** |
| mean difference | 0.0373 | **0.0427** |
| Wilcoxon p | 4.71e-07 | **6.15e-08** |
| median ρ vs *n* | −0.935 | **−0.943** |

**The result is stable across realisations.** That is a robustness check the study did not
previously have, obtained by accident.

**But the specific numbers in the manuscript must be regenerated** from a pinned, reproducible
panel, and every figure quoted must come from that run. The November numbers cannot be cited
once we know they are not reproducible from the repository.

---

## 5. What the paper must say

A sentence of the following kind belongs in the methods, not in a footnote:

> The panel is defined by a pinned manifest of 32 OpenML identifiers with recorded row counts
> and checksums; per-cell seeds are derived from the cell's own coordinates so that the panel
> is invariant to dataset ordering. An earlier version of the pipeline selected datasets by
> successful download and drew seeds from a shared stream, which made the panel sensitive to
> transient fetch failures; results were materially unchanged across realisations.

Volunteering this is better than having it found. It also demonstrates the exact discipline
the paper argues the field is missing.

---

## 6. Verified fixed — 6 December 2026

After the pinned manifest and per-cell seeding (commit `bd99d12`), cell A was run twice,
independently, on this machine:

```
rows 76,784 vs 76,784
TWO INDEPENDENT RUNS BYTE-IDENTICAL: True
```

All 32 datasets loaded from the manifest with **zero checksum mismatches** across all four
2×2 runs. The panel is now reproducible from the repository.

**The remaining limit, stated honestly:** this is same-machine determinism. On a different
machine a different BLAS sums floating point in a different order, which can flip a near-tie
for the last place in a top-*k* set. The environment is recorded with every run
(`meta_panel*.json`). The claim the paper can make is that **the conclusions are stable across
realisations** — demonstrated twice, across a 43,680-cell perturbation and across a pinned
re-run — not that every cell is bit-identical everywhere.
