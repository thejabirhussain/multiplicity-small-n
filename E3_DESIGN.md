# E3 — interventional separation of sample size from accuracy

**Status: DESIGN ONLY. Not pre-registered, not run.** Nothing here is a result.
Written 24 November 2026 for approval before any code is written.

---

## 1. What E3 is for

**The claim under test:** ambiguity rises as the training set shrinks (28/30 datasets,
p = 4.7 × 10⁻⁷ under top-3).

**The objection that must be answered:** smaller training sets produce less accurate models,
and less accurate models disagree more by construction. The effect may be entirely an
accuracy artefact.

**Why the existing evidence is not enough.** E1 (partial correlation) and E2
(accuracy-matched pairs) both *condition on* measured accuracy. Accuracy at small *n* is
measured with more noise, so matching on the observed value leaves the small-*n* arm with
lower true accuracy — a bias that pushes toward the conclusion we want. E2's 25/27 result
is therefore not usable as evidence.

**E3's logic:** stop conditioning, start manipulating. Take a large training set, *degrade*
it until its achieved accuracy equals that of a small training set, and compare multiplicity.
Because accuracy is set by intervention rather than observed, regression-to-the-mean in the
matching variable cannot arise.

| Outcome | Interpretation |
|---|---|
| ambiguity(small *n*) ≈ ambiguity(degraded large *n*) | **H₀.** The effect is accuracy. The paper becomes the ε-ball methodological note. |
| ambiguity(small *n*) > ambiguity(degraded large *n*) | **H₁.** Sample size acts on multiplicity beyond accuracy. |
| ambiguity(small *n*) < ambiguity(degraded large *n*) | Degradation overshot, or the noise mechanism has its own channel. See §4. |

---

## 2. The design tension I want to flag before you approve anything

The natural way to degrade accuracy is **label noise**: flip a fraction ρ of training labels.
It is standard, well understood, and easy to calibrate.

**But Semenova, Rudin and Parr (FAccT 2022) argue that noisier data produces *larger*
Rashomon sets.** If that is right, label noise does not only lower accuracy — it may
independently increase multiplicity through a second channel. That would confound E3 in the
same way the ε-ball confounded the original design.

Two things mitigate it, and one does not:

- **Mitigated:** their mechanism runs through Rashomon *set size*. Our top-*k* rule fixes set
  size at exactly *k*, which blocks that channel by construction. This is the same card that
  rescued the main result.
- **Mitigated:** the bias runs *against* H₁. If label noise independently inflates
  multiplicity, then the degraded-large-*n* arm is handicapped in our favour — so finding
  **small *n* still higher** is conservative and strong. Finding the reverse is ambiguous.
- **Not mitigated:** noise may change which *kinds* of model survive into the top *k*,
  altering set composition even with size fixed. We do not control that.

**Consequence for honest reporting:** E3 can cleanly support H₁ or cleanly support H₀, but a
reversal (degraded large *n* > small *n*) will be uninterpretable on its own. That must be
stated in advance, not discovered afterwards.

---

## 3. Proposed protocol

### 3.1 Held fixed from the main study

Unchanged, so results are comparable: the 12-classifier pool; top-3 and top-5 selection;
test fraction 0.30; 5 independent test splits; 20 training draws per cell; dataset as the
unit of analysis; selection on validation, measurement on test.

**The test set is never degraded.** Only training labels are corrupted. Ground truth stays
clean or the comparison is meaningless.

### 3.2 The two arms, per dataset

- **Arm S (small):** train at *n*ₘᵢₙ, no degradation. This is already computed — it is the
  smallest point of the existing size grid.
- **Arm L (large, degraded):** train at *n*ₘₐₓ with degradation parameter ρ*, chosen so that
  achieved accuracy matches Arm S.

### 3.3 Calibration of ρ*

1. At *n*ₘₐₓ, sweep ρ over a pre-specified grid: **ρ ∈ {0, 0.02, 0.05, 0.08, 0.12, 0.16, 0.20, 0.25, 0.30}**.
2. At each ρ, record mean **validation** balanced accuracy of the best model, over all draws.
3. Choose ρ* minimising |acc_L(ρ) − acc_S| where acc_S is Arm S's mean validation accuracy.
4. **Calibrate on validation, never on test.** Test accuracy is then reported as a check,
   not used for selection — the same discipline as the main study.
5. **Report the realised gap.** If the best achievable |Δaccuracy| exceeds **0.02** for a
   dataset, that dataset is reported as *uncalibratable* and excluded from the primary test
   but listed in full.

### 3.4 Degeneracy guard — pre-specified

Heavy label noise can collapse the pool: every model predicts the majority class, ambiguity
falls to zero trivially, and the comparison becomes meaningless in a way that *favours* H₁.

**Exclude any (dataset, ρ) cell where either holds:**
- the best validation balanced accuracy < 0.55, or
- any selected model predicts a single class on the entire test set.

Excluded cells are reported with counts and reasons.

### 3.5 Primary analysis

Paired Wilcoxon signed-rank on ambiguity, Arm S against Arm L, dataset as the unit, for
top-3 and top-5 separately. Report: direction count, mean difference, W, p, and realised
accuracy gaps per dataset.

Discrepancy is analysed identically as a secondary outcome.

### 3.6 Pre-specification

Before any outcome is inspected: fix `SEED = 20261124`, the ρ grid, the 0.02 calibration
tolerance, the degeneracy thresholds, and this analysis plan. Commit the file. Then run.
No grid changes after seeing results — if the grid proves too coarse, that is reported as a
limitation, not fixed retrospectively.

### 3.7 Cost

Nine ρ values × 5 splits × 20 draws × 12 classifiers × 30 datasets, at *n*ₘₐₓ only.
Roughly nine times one size-point of the existing panel. The original 76,792-row panel ran
on a laptop, so this is hours, not days.

---

## 4. The robustness question I want your decision on

A single degradation mechanism leaves the result hostage to that mechanism. I would rather
run **two**, independently:

- **(a) Label noise** — flip a fraction of training labels. Standard, directly attacks the
  label–feature relationship.
- **(b) Feature noise** — additive Gaussian noise on standardised features, scaled by σ.
  Degrades accuracy without touching labels, so it does not engage the Semenova noise
  argument in the same way.

If both mechanisms agree, the conclusion is robust to how accuracy was lowered. If they
disagree, that is itself a finding worth reporting, and it tells us the effect is
mechanism-dependent rather than about sample size as such.

**Cost of adding (b): roughly double.** Still hours.

---

## 5. Decisions I need from you

**Q1. One mechanism or two?**
*My recommendation: two.* The whole credibility of this paper rests on having already caught
one confound. Running a single degradation mechanism and declaring the confound handled would
repeat the original mistake at a higher level. The cost is a few more hours of compute.

**Q2. Calibrate accuracy on the best model, or on the mean of the selected top-*k* set?**
*My recommendation: the best model's validation accuracy*, because that is what the selection
rule and the Rashomon definition are anchored to, and it is what `best_test` already records
in the panel. I would additionally **report** mean set accuracy in both arms so a reviewer
can see whether the sets as wholes are comparable, not just their leaders.

**Q3. Matching means versus matching distributions.**
Small-*n* accuracy varies far more across draws than large-*n* accuracy does. Matching the
*means* leaves the *spreads* unmatched, and a sceptic could argue the variance itself drives
disagreement.
*My recommendation: match means for the primary test, report both distributions, and treat
distributional matching as a stated limitation.* Quantile-matching is possible but adds
machinery and a second set of arbitrary choices, which is exactly the kind of thing that got
us into trouble with ε.

---

## 6. What I am NOT proposing

- No new datasets. Same 30, same selection rules, same pool.
- No change to the main analysis.
- No manuscript text. The paper is not touched until E3 has an answer.
- No peeking: the ρ grid and thresholds are fixed before the first run.

---

## 7. Honest statement of what E3 cannot settle

- It does not establish *why* sample size would act on multiplicity independently of
  accuracy. It establishes *that* it does, or does not.
- It inherits the pool limitation: 12 heterogeneous classifiers are not a Marx-style
  single-hypothesis-class Rashomon set. That is **E4**, separate.
- It cannot rule out that degradation changes top-*k* set *composition* even with size fixed.
  Measuring family composition of the selected set in both arms would be a cheap diagnostic
  and I would add it as a secondary record.
