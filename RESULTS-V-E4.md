# Results — V and E4, the pre-registered 2×2

> ⚠️ **Sections 1–3 report the first run, on the unpinned panel.**
> **Section 7 reports the same analysis re-run on the pinned, reproducible panel and
> supersedes them.** Every conclusion is unchanged and several are stronger. The two sets of
> numbers are kept side by side deliberately: they are two independent realisations, and their
> agreement is evidence the findings are not an artefact of one draw.

Run 5 December 2026. Analysis exactly as fixed in `PREREG-V-E4.md`, which was committed
(`a46ef82`) before any run completed. Four panels, 32 datasets each, ~76,800 rows each,
26 minutes wall clock on 10 cores. Reproduced with `src/analyse_2x2.py`.

**Read `REPRODUCIBILITY-DEFECT.md` first.** The November panel does not reproduce from the
repository. Cell A is a fresh realisation, not a replica, and the November column below is
included as a robustness comparison rather than a baseline.

---

## 1. Headline: the effect survives both controls

**Primary outcome, fixed in advance: ambiguity under top-3, dataset as the unit, Wilcoxon.**

| Cell | Pool | Validation | Higher at small *n* | Mean diff | Wilcoxon p | median ρ |
|---|---|---|---|---|---|---|
| Nov (orig) | 12 families | grows | 28/30 | 0.0373 | 4.71e-07 | −0.935 |
| **A** base | 12 families | grows | **29/30** | **0.0427** | **6.15e-08** | −0.943 |
| **B** V | 12 families | **fixed at 20** | **28/30** | **0.0400** | **2.05e-07** | −0.886 |
| **C** E4 | **logreg only** | grows | **28/30** | **0.0233** | **3.54e-08** | −0.857 |
| **D** both | **logreg only** | **fixed at 20** | **25/30** | **0.0173** | **2.35e-06** | −0.571 |

**Every cell is significant.** Against the pre-registered readings:

### V — answered, objection dead

Holding the validation set at 20 for every *n* changed the effect from 0.0427 to **0.0400**, a
6% attenuation, with p going from 6.1e-08 to 2.1e-07 and the direction count from 29/30 to
28/30.

> **The effect is not an artefact of noisier model selection at small *n*.** The objection
> raised on 5 December is answered and can be stated and dismissed in the paper with evidence.

### E4 — answered, but the claim must be qualified honestly

Within a single model class — twelve logistic regressions on `C = logspace(-3, 3, 12)` — the
effect holds at 28/30 and p = 3.5e-08. **It is not an artefact of mixing algorithm families.**

**But the magnitude roughly halves**, 0.0427 → 0.0233. And absolute ambiguity is far lower
throughout: mean 0.076 against 0.192. **About 45% of the measured ambiguity in the
heterogeneous pool is architectural**, and the paper must say so rather than let a reader
assume otherwise.

**The proportional picture is the other way round, and this matters:**

| Cell | Mean amb at *n*min | at *n*max | Relative decline |
|---|---|---|---|
| A base | 0.1920 | 0.1493 | 22.2% |
| B V | 0.1905 | 0.1505 | 21.0% |
| **C E4** | 0.0764 | 0.0531 | **30.5%** |
| D both | 0.0763 | 0.0589 | 22.7% |

**In relative terms the effect is strongest inside a single model class, not weakest.**
Heterogeneous pools carry a large constant floor of architectural disagreement that dilutes
the proportional effect. The honest statement is: *the absolute magnitude is inflated by
pool heterogeneity; the proportional effect is not, and is if anything understated by it.*

### The interaction — the one number that weakened

Cell D is the most conservative condition and the only one where the correlation drops
materially: median ρ = **−0.571**, direction 25/30, mean difference 0.0173. Still p = 2.3e-06.

**Report D as the lower bound.** A claim of "roughly 0.017 of ambiguity, about 23% in relative
terms, under the strictest controls" is defensible. The 0.043 from cell A is not the number to
lead with.

---

## 2. The ε rules — the degeneracy account is confirmed and sharpened

Ambiguity under ε = 0.05:

| Cell | Higher at small *n* | Wilcoxon p | Singleton rate |
|---|---|---|---|
| Nov | 18/30 | 0.152 (n.s.) | 16.5% |
| A | 24/30 | 0.038 | 17.2% |
| B | 24/30 | 0.0030 | 18.9% |
| C | 25/30 | 9.98e-07 | **6.0%** |
| D | **28/30** | **1.30e-07** | **7.1%** |

**The significance of the ε = 0.05 test tracks the degeneracy rate, not the strength of the
underlying effect.** Where the rule produces singleton sets 17–19% of the time it reports
p = 0.15 to 0.003; where it produces them 6–7% of the time it reports p ≈ 1e-07 — on data
where the top-3 effect is *smaller*, not larger.

Under ε = 0.01, with singleton rates of 26–51%, the test is non-significant in cells B
(p = 0.49) and D (p = 0.45) **even though top-3 on the identical fits gives p = 2.0e-07 and
2.3e-06.** The rule is not measuring a weaker effect. It is frequently not measuring at all.

**This is now demonstrated across four independent panels and both pool types.**

---

## 3. The mechanism, measured directly for the first time

The instrumentation added on 5 December records the whole pool's validation-score spread, not
just the spread within the selected set.

### 3.1 Wider pool spread ⟹ smaller Rashomon set — replicated in all four cells

ρ(`pool_val_spread`, `rashomon_size`) at ε = 0.05, dataset as the unit:

| Cell | median ρ | Negative | p |
|---|---|---|---|
| A | −0.476 | **30/30** | 1.86e-09 |
| B | −0.444 | **30/30** | 1.86e-09 |
| C | −0.248 | **30/30** | 1.86e-09 |
| D | −0.222 | 28/30 | 3.54e-08 |

This is the mechanism asserted by *The Impact of Stochasticity on the Rashomon Effect*
(Neurocomputing 2026, doi:10.1016/j.neucom.2026.135822) — that pool score spread governs how
many models an ε-ball admits. **We replicate it independently**, on tabular benchmarks, with a
different pool and a different lever. Negative in 30/30 datasets in three of four cells.

### 3.2 And a dissociation that strengthens the main claim

ρ(*n*, `pool_val_spread`):

| Cell | median ρ | Negative | p |
|---|---|---|---|
| A | −0.943 | 29/30 | 1.58e-06 |
| B | −0.743 | 25/30 | 1.17e-04 |
| **C** | **+0.171** | 11/30 | 0.262 (n.s.) |
| **D** | **+0.600** | 7/30 | 0.0025 (*positive*) |

In the heterogeneous pool, score spread narrows as *n* grows. **In the single-family pool it
does not — in cell D it widens.**

**Yet ambiguity still falls with *n* in cells C and D** (28/30 and 25/30, p = 3.5e-08 and
2.3e-06).

> So in C and D the sample-size effect **cannot be running through pool spread**, because pool
> spread does not move with *n* there, and in D it moves the wrong way. The effect and the
> spread channel are dissociated.

That is the cleanest piece of evidence in the study that the effect is not a by-product of
models becoming more similar as data grows.

---

## 4. What is now settled, and what is not

**Settled, on four independent panels:**
- Not an artefact of validation-set noise (V)
- Not an artefact of mixing model families (E4), though ~45% of the *absolute* magnitude is
- Not mediated by pool score spread (the C/D dissociation)
- The ε rule's failures track its degeneracy rate, not the effect size
- The ε-rule mechanism from Neurocomputing 2026 replicates here, 30/30

**Not settled:**
- **Accuracy.** Still rises with *n*. **E3 remains the one outstanding threat to the causal
  claim** and nothing above touches it.
- **Set composition (E5).** Which models survive into the top *k* may shift with *n*. Not run.
- **Generalisation.** Public tabular benchmarks, not patient cohorts. No demographic claim
  follows.
- **Reproducibility.** Must be fixed before the numbers here go into a manuscript.

---

## 5. What the paper should now claim

A statement bounded exactly by the evidence:

> Predictive multiplicity rises as the training set shrinks. The effect holds within a single
> model class (28/30 datasets, p = 3.5e-08) and under a validation set held constant across
> sample sizes (28/30, p = 2.1e-07), and under both controls together it remains present
> (25/30, p = 2.3e-06) at roughly 0.017 of ambiguity, a 23% relative decline across the size
> range. Roughly 45% of the magnitude measured with a heterogeneous pool is attributable to
> architectural disagreement rather than to multiplicity within a model class.
>
> Whether the effect is visible at all depends on how the near-optimal set is defined. The
> ε-ball rule standard in the literature returns a single-model set in 6–51% of cells
> depending on tolerance and pool, and ambiguity is identically zero in every such cell. The
> rate at which this occurs varies with sample size, which at ε = 0.05 in the original panel
> suppressed the effect to p = 0.152 on fits where a fixed-size rule gave p = 4.7e-07.
> Reported ambiguity is therefore not comparable across studies unless Rashomon set size and
> the degenerate-set rate are reported alongside it.

**Still contingent on E3.** Nothing above establishes that sample size acts *beyond accuracy*.

---

# 7. The same analysis on the pinned panel — these are the numbers of record

Re-run after the reproducibility fix (commit `bd99d12`): 32 datasets pinned by manifest and
checksum, per-cell seeds, zero checksum mismatches across all four runs. This is an
independent realisation of the same design, not a replica of section 1.

## 7.1 Primary outcome — ambiguity under top-3

| Cell | Pool | Validation | Higher at small *n* | Mean diff | Wilcoxon p | median ρ |
|---|---|---|---|---|---|---|
| **A** base | 12 families | grows | **30/30** | 0.0455 | **1.86e-09** | −0.914 |
| **B** V | 12 families | fixed at 20 | **29/30** | 0.0440 | 2.13e-06 | −0.943 |
| **C** E4 | logreg only | grows | **27/30** | 0.0256 | 4.66e-08 | −0.829 |
| **D** both | logreg only | fixed at 20 | **27/30** | 0.0184 | 8.01e-08 | −0.714 |

**Every cell significant, and the pattern is cleaner than on the unpinned panel.** Cell A is
now unanimous at 30/30. The strictest cell, D, improved from 25/30 (p = 2.35e-06) to 27/30
(p = 8.01e-08).

**Comparison across the two realisations**, as a robustness check:

| | Unpinned | Pinned |
|---|---|---|
| A | 29/30, p = 6.15e-08 | 30/30, p = 1.86e-09 |
| B (V) | 28/30, p = 2.05e-07 | 29/30, p = 2.13e-06 |
| C (E4) | 28/30, p = 3.54e-08 | 27/30, p = 4.66e-08 |
| D (both) | 25/30, p = 2.35e-06 | 27/30, p = 8.01e-08 |

**Conclusions identical. V and E4 are both answered.**

## 7.2 Effect size — the number to lead with

| Cell | amb at *n*min | at *n*max | Relative decline |
|---|---|---|---|
| A base | 0.1923 | 0.1467 | 23.7% |
| B V | 0.1927 | 0.1487 | 22.8% |
| **C E4** | 0.0773 | 0.0517 | **33.1%** |
| D both | 0.0770 | 0.0586 | 23.9% |

Unchanged from section 1: the absolute magnitude roughly halves inside a single model class,
while the **proportional** decline is largest there (33.1%). Lead with **0.018 absolute, about
24% relative, from cell D** — the strictest condition — not with cell A's 0.046.

## 7.3 The ε rules, and a reversal worth building the paper around

Ambiguity, by rule and cell, on identical fits:

| Cell | top-3 | ε = 0.05 | ε = 0.01 | ε=0.01 singleton rate |
|---|---|---|---|---|
| A | 30/30, p=1.9e-09 | 20/30, **p = 0.070 (n.s.)** | 19/30, p = 0.015 | 51.3% |
| **B** | **29/30, p=2.1e-06** | 18/30, **p = 0.055 (n.s.)** | **8/30, p = 0.0081 — REVERSED** | 46.6% |
| C | 27/30, p=4.7e-08 | 27/30, p = 3.5e-05 | 26/30, p = 3.9e-07 | 30.1% |
| D | 27/30, p=8.0e-08 | 26/30, p = 1.1e-05 | 19/30, p = 0.039 | 26.2% |

**Cell B, ε = 0.01, is the sharpest result in the study.** On the same fits where top-3 finds
the effect in 29 of 30 datasets at p = 2.1e-06, the ε = 0.01 rule reports a **statistically
significant effect in the opposite direction** — 8/30, mean −0.0067, p = 0.0081 — with a
singleton set in 46.6% of its cells.

> The ε-ball rule does not merely lose power. On this data it can report a significant result
> **pointing the wrong way**, on the same model fits, because ambiguity is forced to zero
> wherever the set collapses to one model and the rate of that collapse moves with *n*.

Note also the ordering across cells: ε = 0.05 is **non-significant** in A and B, where its
singleton rate is 17–19%, and highly significant in C and D, where it is 6–7% — on data where
the top-3 effect is *smaller*. **Significance tracks the degeneracy rate, not the effect.**

## 7.4 Status

- **V: answered.** Not selection noise.
- **E4: answered.** Not architectural, though ~45% of the absolute magnitude is.
- **Reproducibility: fixed.** Pinned manifest, per-cell seeds, environment recorded.
- **E3: halted.** The calibration target is biased toward the hypothesis. See
  `E3-CALIBRATION-PROBLEM.md`. Decision pending; nothing about the E3 outcome inspected.
