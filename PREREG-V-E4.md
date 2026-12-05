# Pre-registration — V and E4, run as a 2×2

**Written 5 December 2026, before any of these runs completed. Nothing here is a result.**
Committed before launch so the analysis plan cannot be adjusted after seeing outcomes.

---

## 1. The two threats being tested

### V — the validation set grows with *n*

`src/experiment.py` line 232 sets `n_val = min(max(20, 0.5 * n_train), len(rest))`. Across the
size grid this runs from 20 to 65, a 3.25× change.

| n_train | 20 | 40 | 80 | 131 |
|---|---|---|---|---|
| n_val | 20 | 20 | 40 | 65 |

**The threat.** Models are selected on validation score. A 20-point validation set measures
balanced accuracy with large error, so at small *n* the top-*k* set is closer to an arbitrary
draw from the pool than to the genuinely best *k* models. An arbitrary set of models is more
heterogeneous, and heterogeneous models disagree more.

The observed effect could therefore be *selection noise from a small validation set*, not
multiplicity driven by training size. **The current design cannot separate these.** This was
not identified in `RESEARCH_PLAN.md`, `E3_DESIGN.md` or `SECOND_PAPER_CONTEXT.md`.

### E4 — the pool is not a single hypothesis class

The 12-model pool spans linear, kernel, instance-based, tree and probabilistic learners.
Marx, Calmon & Ustun (2020) define predictive multiplicity over a **single** model class. Part
of the disagreement measured here is therefore architectural rather than Rashomon multiplicity.

This was already flagged as E4 in `SECOND_PAPER_CONTEXT.md` §3.5 and must be answered
regardless of outcome.

---

## 2. Design — 2×2 factorial

| | 12-family pool | single family |
|---|---|---|
| **validation grows with *n*** | **A** — baseline (the November design) | **C** — E4 |
| **validation fixed at 20** | **B** — V | **D** — V × E4 |

Cell A reproduces the existing panel and serves as the reproducibility check.
All four cells share `SEED = 20261103`, the same datasets, the same size grid, the same test
splits, the same number of draws, and the same four selection rules. **Only the two factors
change.**

**Why factorial rather than sequential:** the factors may interact. Single-family models score
closer together, so validation noise should bite harder in cell C than in cell A. Running V
alone would not reveal that.

### 2.1 The V manipulation

`n_val = 20` for every *n*, chosen because 20 is the value the current design already uses at
the smallest sizes. This **removes** the varying quantity rather than introducing a new one.

Pre-specified: 20, not a proportion, not tuned.

### 2.2 The E4 manipulation

Pool replaced by **12 logistic regressions**, `C = numpy.logspace(-3, 3, 12)`, each in the same
`StandardScaler` pipeline.

- **Why logistic regression:** Marx et al. (2020) develop multiplicity for linear classifiers.
  This is the closest available match to the canonical setting.
- **Why twelve:** matches the current pool size exactly, so Rashomon set sizes and the top-*k*
  rules remain comparable between cells.
- **Why a C grid:** regularisation strength is the natural continuous axis within the class,
  and it is the grid named in `SECOND_PAPER_CONTEXT.md` §3.5.

---

## 3. Primary analysis — fixed in advance

**Primary outcome:** ambiguity under **top-3**.
**Unit of analysis:** the dataset (30, after excluding `parkinsons` and `sonar`).
**Test:** Wilcoxon signed-rank, ambiguity at smallest *n* against ambiguity at largest *n*.
**Reported for each cell:** direction count out of 30, mean difference, W, p, median ρ vs *n*.

**Secondary, in this order:** discrepancy under top-3; both measures under top-5; both under
each ε rule; the degeneracy rate and the stratified test from `FINDINGS-2026-12-05.md` §3.

**Significance threshold: p < 0.05.** No adjustment for the four cells, because the cells are
not competing hypotheses — each answers a different question — and the comparison of interest
is the pattern across them. This choice is recorded now rather than argued later.

---

## 4. What each outcome means — agreed before seeing any of it

### V (cell B against cell A)

| Outcome | Reading |
|---|---|
| Effect holds, p < 0.05, same direction | Selection noise is not the explanation. The objection is answered and the paper is stronger for it. |
| Effect gone, p > 0.05 | **The effect is substantially validation-set noise.** The headline claim must be withdrawn or restated as being about selection under small validation sets. Report in full. |
| Effect reverses | Uninterpretable. Investigate; do not report as support either way. |

### E4 (cell C against cell A)

| Outcome | Reading |
|---|---|
| Effect holds | The result is not architectural. The strongest version of the paper. |
| Effect gone | The measured disagreement was largely **between model families**, not within a Rashomon set. The claim narrows to heterogeneous pools and must say so plainly. |
| Effect weaker but present | Report both magnitudes. State that part is architectural and quantify the part that is not. |

### The interaction (cell D)

If B holds but D does not, the effect depends on pool heterogeneity once selection noise is
removed. That is a finding about what multiplicity measures, and is reported as such.

---

## 5. Guards

- `SEED = 20261103` unchanged in every cell.
- The size grid, test fraction, number of splits and draws are unchanged.
- Each cell writes to its own file. **`results/multiplicity_panel.csv` is the November panel
  and cell A must reproduce it.** A SHA-256 backup is held; if cell A does not reproduce the
  original seven columns exactly, that is itself a finding and is reported before anything else.
- No change to the pool, the grid, or this analysis plan after any result is inspected. If the
  design proves inadequate, that is a limitation, not a retrospective fix.
- Excluded datasets remain `parkinsons` and `sonar`, for the pre-existing pilot-overlap reason.

---

## 6. What this cannot settle

- **Accuracy.** Accuracy rises with *n* (27/30, ρ = +0.943) and neither V nor E4 touches that.
  **E3 remains necessary** for any causal claim.
- **Set composition.** Which model families survive into the top *k* may change with *n*.
  That is E5 and remains unrun. The Neurocomputing 2026 result makes it more important, since
  composition drives ambiguity independently of set size.
- **Generalisation beyond tabular benchmarks.** The panel is public tabular data, not patient
  cohorts. No claim about demographic disparity follows from it.
