# E3 results — 6 December 2026

Run sharded across 8 cores, 18:06–18:36. Both pools, 32 pinned datasets, full
resolution (5 test splits x 20 draws x 19 configurations x 4 rules per dataset).

| file | rows | sha256 |
|---|---|---|
| `results/e3_mixed.csv` | 243,140 | `05ffbdfd0357fafb…` |
| `results/e3_single.csv` | 243,164 | `a07f3a75d14869a3…` |

Calibration target `mean_set_val`, fixed in code before the run
(`E3-CALIBRATION-PROBLEM.md` §6). Full output: `logs/E3-RESULT.txt`.

---

## 1. The headline: E3 did not land in any pre-registered drawer

`ABSTRACTS-BY-OUTCOME.md` prepared three readings — S ≈ L, S > L, S < L. The
result is a fourth, which the pre-registration did not anticipate and which must
be reported as such rather than forced into one of the three.

**Both degradation mechanisms calibrated successfully, and they give significant
results in opposite directions.**

Ambiguity, top-3, arm S minus arm L, dataset as the unit:

| pool | mechanism | S higher | mean S−L | Wilcoxon p | realised test-acc gap |
|---|---|---|---|---|---|
| mixed | label flips | 10/30 | **−0.0181** | 0.022 * | +0.0014 |
| mixed | feature noise | 25/29 | **+0.0382** | 6.5e-06 * | −0.0003 |
| single | label flips | 11/29 | −0.0130 | 0.062 (n.s.) | −0.0024 |
| single | feature noise | 22/27 | **+0.0136** | 1.8e-04 * | −0.0073 |

Calibration worked: median |Δ validation accuracy| 0.0018–0.0042, and the
manipulation check puts the realised **test**-accuracy gap between arms at
−0.0073 to +0.0014. The arms are matched. The disagreement is not a calibration
failure.

---

## 2. The clean comparison, which does not involve arm S at all

Both arm-L conditions sit at the **same dataset, the same n_train, and the same
accuracy**. So they can be compared directly, and that comparison is the
sharpest number in E3:

| pool | rule | label-arm higher | mean difference | Wilcoxon p | their accuracy difference |
|---|---|---|---|---|---|
| mixed | top-3 | **28/29** | **+0.0547** | **1.1e-08** | +0.0024 |
| mixed | top-5 | 27/28 | +0.0946 | 3.7e-08 | −0.0021 |
| single | top-3 | 22/27 | +0.0238 | 2.6e-05 | +0.0041 |
| single | top-5 | 23/27 | +0.0361 | 3.8e-06 | −0.0010 |

> **At identical sample size and matched accuracy, ambiguity differs by 0.055
> depending only on what caused the inaccuracy** — label noise or feature noise.
> 28 of 29 datasets, p = 1.1e-08, and it replicates inside a single model class.

---

## 3. What this licenses, and what it does not

### 3.1 It refutes the confounding objection

The objection to the headline was: small *n* produces less accurate models, less
accurate models disagree more, so the *n*-effect is just accuracy. That objection
assumes **multiplicity is a function of accuracy.** E3 shows it is not. Three
conditions matched on accuracy — arm S, arm L degraded by labels, arm L degraded
by features — have significantly different ambiguity. If accuracy determined
multiplicity, they would not.

This is a logical refutation of the simple confound, and it does not depend on
which direction the *n*-effect goes.

### 3.2 It does **not** sign the *n*-effect

Arm S sits **between** the two arm-L conditions:

```
L(feature noise)  <  S (small, clean)  <  L(label flips)
     S − L = +0.038              S − L = −0.018
```

Arm S differs from each arm L in **two** ways at once: sample size and the
presence of a degradation. The experiment cannot separate them. So E3 cannot say
whether sample size has a direct effect beyond accuracy, in either direction.

**H1 is not supported. H0 is not supported. Neither is available from this
design.** Claiming H1 from the feature-noise arm alone would mean choosing the
mechanism that gives the wanted answer, which is the behaviour this paper
criticises.

### 3.3 This is the design tension in `E3_DESIGN.md` §2, realised

That section warned that degrading a training set changes more than its
achievable accuracy. It does, it changes multiplicity in a mechanism-specific
direction, and the effect is larger than the *n*-effect we set out to test
(0.055 against 0.018). The warning was correct and should be quoted in the paper
as having been written in advance.

---

## 4. What is unaffected

Nothing in the observational study depends on E3:

1. Ambiguity under top-3 declines with *n*: **30/30, p = 1.9e-09**; strictest
   cell 27/30, p = 8.0e-08, 0.018 absolute, ~24% relative.
2. Not selection noise (V), not architectural (E4).
3. **The ε-ball rule reports a significant effect in the wrong direction** on
   identical fits, driven by singleton near-optimal sets in 46.6% of cells;
   significance tracks the degeneracy rate rather than the effect.
4. Reproducibility defect found in our own pipeline, fixed, disclosed, with
   evidence that conclusions were unchanged across a 43,680-cell perturbation.

---

## 5. Open question for the next step, not yet decided

The mechanism-dependence result in §2 is stronger than anything E3 was built to
find (p = 1.1e-08 against the *n*-effect's 8.0e-08, and a larger effect). Whether
it belongs in this paper as a second result, or is a third paper, is a decision
to take deliberately rather than by drift. **Not decided here.**

No further experiment has been run or designed in response to this outcome. The
temptation after an unanticipated result is to run a fourth experiment until the
number is friendly; that is the behaviour the paper argues against, and declining
it is recorded here on purpose.
