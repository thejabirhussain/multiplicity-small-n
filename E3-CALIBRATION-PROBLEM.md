# E3 cannot be run as designed — the calibration target is biased

**Found 5 December 2026 during the smoke test, before the full run. Decision needed.**

---

## 1. The manipulation itself works

Degradation lowers true accuracy cleanly and monotonically. Mean over the 3 smoke datasets,
top-3, arm L at *n*max:

| Label noise ρ | best **test** acc | Feature noise σ | best **test** acc |
|---|---|---|---|
| 0.00 | 0.880 | 0.00 | 0.884 |
| 0.08 | 0.875 | 0.30 | 0.870 |
| 0.16 | 0.864 | 0.60 | 0.848 |
| 0.25 | 0.843 | 1.00 | 0.852 |
| 0.30 | **0.821** | 1.30 | **0.843** |

Both mechanisms work. That part of the design is sound.

## 2. But the calibration target does not behave

E3_DESIGN.md §5 Q2 fixed the calibration target as **the best model's validation accuracy**,
and that answer was approved on 5 December. The smoke test shows it is the wrong statistic.

| Label noise ρ | best **val** acc | best **test** acc |
|---|---|---|
| 0.00 | 0.897 | 0.880 |
| 0.08 | 0.890 | 0.875 |
| 0.12 | 0.910 | 0.871 |
| **0.16** | **0.925** | 0.864 |
| 0.25 | 0.867 | 0.843 |
| 0.30 | 0.873 | 0.821 |

**Validation accuracy rises at ρ = 0.16 while test accuracy falls.** It is not monotone in
the degradation it is supposed to measure.

### Why

`best_val` is the **maximum of twelve** noisy estimates on a **20-point** validation set.
Balanced accuracy on 20 points has a standard error of roughly 0.11 per model. The maximum of
twelve such estimates is **upward biased**, and *the bias grows as the models become more
scattered* — which is precisely what degradation does.

So degradation has two opposing effects on `best_val`: it lowers true accuracy, and it
inflates the winner's-curse bias. The two partly cancel, non-monotonically.

### Why this is fatal rather than merely inconvenient

The bias is **larger in the small-*n* arm**, because models are more scattered there. In the
smoke data:

| | best_val | best_test | inflation |
|---|---|---|---|
| Arm S (small *n*) | **0.926** | 0.884 | **+0.042** |
| Arm L (large *n*, ρ=0) | 0.897 | 0.880 | +0.017 |

Arm S appears to have *higher* validation accuracy than arm L despite having less data.

**Matching on `best_val` would therefore systematically under-degrade arm L**, leaving it with
higher true accuracy than arm S, which biases the comparison **toward H₁ — the conclusion we
want.** That is the same class of error as E2, which was rejected for exactly this reason
(E3_DESIGN.md §1). Running E3 this way would reproduce the flaw E3 was built to remove.

---

## 3. Options

### Option A — calibrate on the pool's **mean** validation accuracy
Average over all twelve models instead of taking the maximum. No winner's curse, because no
selection is involved.
*Cost:* one extra recorded column and a re-run. *Weakness:* still measured on 20 points, so
noisy, though averaging twelve models and 100 draws makes the mean precise enough for a
0.02 tolerance. *Departure:* it is not what the selection rule anchors to.

### Option B — calibrate on a **separate, larger calibration split**
Reserve, say, 60 points used **only** to choose ρ*, never to select models. Model selection
still uses the 20-point validation exactly as in the main study.
*Cost:* a design change and a re-run; needs enough pool left over, which shrinks the usable
size range. *Strength:* calibration is a design step, not part of the measured quantity, so
using different data for it is legitimate and easy to defend.

### Option C — **A and B together** ← my recommendation
Mean pool accuracy, measured on a reserved 60-point calibration split. Removes the bias and
most of the noise. Then **report the realised gap in test accuracy as a manipulation check** —
not used to choose ρ*, only to show afterwards how well the arms actually matched.

### Option D — abandon accuracy matching; report the dose-response curve instead
Do not match at all. Report ambiguity against *achieved test accuracy* across the whole
degradation grid, and ask whether arm S sits above the arm L curve at equal accuracy.
*Strength:* no calibration target, so no calibration bias, and it uses every cell rather than
one matched point. *Weakness:* a different estimand from the pre-registered one, and it reads
accuracy off test data, so it must be framed as descriptive rather than as a test.

---

## 4. Recommendation

**Option C**, with Option D reported alongside as a secondary, descriptive view.

C keeps the pre-registered logic — match accuracy by intervention, then compare multiplicity —
while fixing the statistic that made it unsound. D costs nothing extra once the sweep has run,
and a dose-response curve is more informative than a single matched point.

**This changes a pre-registered decision, so it needs your approval and it must be recorded as
an amendment with its reason, not as a silent edit.** The amendment is written before any E3
outcome has been inspected: the only E3 numbers looked at so far are the accuracy profiles
above, which concern whether the manipulation works, not whether ambiguity differs.

---

## 5. What has NOT been looked at

No ambiguity or discrepancy comparison between arms has been computed, on smoke data or
otherwise. The decision above can still be made blind to the outcome.

---

## 6. AMENDMENT, 6 December 2026 — the target is `mean_set_val`, and neither of us proposed it

Section 4 recommended Option C. That recommendation is **withdrawn**, and so is the earlier
Option A recommendation. Both were replaced after measurement rather than argument.

### 6.1 What was measured

Three candidate validation statistics, all already recorded per cell by `src/e3.py`:

| statistic | what it is |
|---|---|
| `best_val` | max validation accuracy over the pool — the original pre-registered target |
| `mean_set_val` | mean validation accuracy over the **selected** top-*k* set |
| `pool_val_mean` | mean validation accuracy over the **whole** pool — "Option A" |

Each was judged on the only thing a calibration target has to do: **stand in for true accuracy
well enough that matching on it matches true accuracy.** Measured on a 12-dataset run of the
pinned panel (`results/e3_smoke_mixed.csv`, 5,472 rows, 2 splits x 3 draws, both mechanisms):

| statistic | Spearman vs `best_test` | monotone in dose | mean bias vs test | gets the S-vs-L direction right | median error in the gap |
|---|---|---|---|---|---|
| `best_val` | 0.522 | −0.542 | **+0.0306** | 9/12 | 0.0202 |
| **`mean_set_val`** | 0.601 | −0.700 | **+0.0089** | **10/12** | **0.0123** |
| `pool_val_mean` | **0.685** | **−0.817** | **−0.0666** | 10/12 | 0.0412 |

### 6.2 Why `mean_set_val` wins

`pool_val_mean` tracks the *shape* of the accuracy curve best — highest rank correlation,
cleanest monotone response to dose. That is why it looked right. But it is measuring a
different quantity from the one the experiment compares: it averages twelve models including
the ones the Rashomon rule throws away, so it sits **0.067 below** true accuracy and its error
in the arm-to-arm gap is **3.3x** `mean_set_val`'s. Matching on a statistic whose error in the
gap is 0.041 while the tolerance is 0.020 does not match the arms.

`best_val` fails for the reason already documented in section 2: it is the maximum of twelve
noisy estimates, so it is inflated by the winner's curse, and the inflation is **0.035 larger
in the small-*n* arm** (0.1396 vs 0.1044, falling with *n* in 28/30 datasets, p=5.1e-06).
That is nearly twice the 0.02 tolerance, and it points **toward** the conclusion we want —
exactly the defect that disqualified E1 and E2.

`mean_set_val` is the only one that is both nearly unbiased against test accuracy (+0.0089)
and the most accurate about the arm-to-arm gap (median error 0.0123, inside tolerance). It is
also the statistic that describes the object actually being compared: the selected set.

### 6.3 The amended decision

1. **Primary calibration target: `mean_set_val`**, mean validation accuracy over the selected
   top-*k* set. Tolerance unchanged at 0.02. `src/analyse_e3.py` holds this in
   `CALIB_PRIMARY`; it is fixed in code, not chosen per result.
2. **Sensitivity analyses:** the identical test recalibrated on `best_val` and
   `pool_val_mean`, printed every run, reported in the paper whatever they show.
3. **Manipulation check:** the realised mean *test*-accuracy gap between the matched arms is
   printed and reported. Test accuracy is never used to choose the amount. A positive gap
   means arm S ended up more accurate, which biases **against** H1.
4. **Option B (shrink the size range to cut the bias) is rejected on measurement:** it costs
   35% of the *n* range (mean n_max 101.9 -> 65.1; size range 4.09x -> 2.64x; 23/30 datasets
   lose more than a quarter of their range) while leaving 58% of the bias in place (0.140 ->
   0.081). The *n* range is the paper's independent variable; paying for it is backwards.
5. **Option D is kept as a secondary, descriptive view:** ambiguity against achieved test
   accuracy across the whole dose grid. It costs nothing once the sweep has run, and it is
   framed as descriptive, not as a test.

### 6.4 Disclosure — what has now been seen

The choice above was made on the three tracking criteria in 6.1 and on nothing else. However,
while smoke-testing the amended `analyse_e3.py` **after** fixing the target, an arm-to-arm
ambiguity comparison on this 12-dataset smoke run was printed, so it can no longer be claimed
that the decision is blind. It is recorded here rather than left out:

```
top_3 ambiguity, label mechanism, 12 datasets, smoke resolution
mean_set_val    n=12  S higher 5/12  mean -0.0131  p=0.413   <- primary
best_val        n=11  S higher 5/11  mean -0.0273  p=0.320
pool_val_mean   n=12  S higher 5/12  mean -0.0089  p=0.700
```

Two things follow, and both must be said plainly. First, the ordering of the amendment is
intact: the target was chosen before this was computed, and the comparison did not change it —
had it been used to choose, `pool_val_mean` with the smallest negative mean would have been the
self-serving pick, and it was rejected. Second, **at smoke resolution E3 shows no effect, and
the point estimate leans the wrong way for H1.** This is 12 of 30 datasets at 2 splits x 3
draws against the main study's 10 x 20, so it is badly underpowered and should not be read as a
result. But it is a real signal that **E3 may return H0**, and the paper must be planned so
that H0 is a publishable outcome rather than a failure — which is what the pre-registered
reading in `E3_DESIGN.md` section 1 already commits to.
