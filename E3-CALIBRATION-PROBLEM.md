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
