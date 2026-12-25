# Three abstracts, written before E3 ran — 6 December 2026

Written while the E3 sweep was still computing, with no E3 full-resolution number inspected.
The point is to fix what the paper claims under each outcome **now**, so the result selects a
drawer instead of us building one around it. Each entry also states what that version of the
paper **may not** claim.

The measurement result (§7.3 of `RESULTS-V-E4.md`) is the backbone in all three. It does not
depend on E3 at all. E3 decides only what we are allowed to call the *n*-effect.

---

## Drawer 1 — E3 returns H0: arm S ≈ arm L

> Selection among near-optimal models is unstable at small sample sizes, but the instability
> and how it is measured are easy to confuse. Across 30 tabular datasets we track predictive
> multiplicity as training-set size varies, and find ambiguity declining with *n* in 30 of 30
> datasets under a fixed-size selection rule (24% relative, p = 1.9e-09), surviving a fixed
> validation split and a single model class (27/30, p = 8.0e-08). An interventional experiment
> that equalises accuracy by degrading the larger training set finds no residual effect of
> size, locating the mechanism in accuracy itself. The *measurement* rule, however, is not
> neutral: an ε-ball rule on identical fits reports a significant effect in the **opposite**
> direction, because the near-optimal set collapses to a single model in 47% of its cells and
> the collapse rate moves with *n*.

**Claim:** the small-*n* multiplicity effect is real, is accounted for by accuracy, and is
reported backwards by the most widely used selection rule.
**May not claim:** that sample size acts on multiplicity beyond accuracy. The headline becomes
the measurement artefact, not the *n*-effect.
**Honest framing:** this is the version with the cleanest logic. A pre-registered
interventional test that returns null, reported as null, is worth more than a borderline
positive — and the ε-rule reversal is strong enough to carry a paper on its own.

---

## Drawer 2 — E3 returns H1: arm S > arm L

> Predictive multiplicity is higher at small sample sizes, and not only because small samples
> produce worse models. Across 30 tabular datasets, ambiguity under a fixed-size selection rule
> declines with *n* in 30 of 30 datasets (24% relative, p = 1.9e-09) and survives a fixed
> validation split and restriction to a single model class (27/30, p = 8.0e-08). Conditioning
> on observed accuracy cannot settle the question, because accuracy at small *n* is measured
> with more noise; we therefore equalise accuracy by **intervention**, degrading the larger
> training set until the two arms match on held-out accuracy, and the gap in multiplicity
> persists. Measurement is a separate hazard: an ε-ball rule on identical fits reports a
> significant effect in the opposite direction, its near-optimal set collapsing to one model in
> 46.6% of cells at a rate that itself depends on *n*.

**Claim:** sample size acts on multiplicity over and above accuracy, established by
intervention rather than by conditioning.
**May not claim:** anything about *why* — the mechanism beyond accuracy is not identified here.
Do not reach for an explanation the experiment cannot support.
**Required alongside:** the manipulation check (realised test-accuracy gap between arms) and
both sensitivity calibrations, printed whatever they show. If arm S came out *more* accurate,
say so — it biases against this conclusion and strengthens it.

---

## Drawer 3 — E3 returns S < L

> [Lead with the measurement result, exactly as Drawer 1. Then:] A pre-registered
> interventional test, equalising accuracy between a small clean training set and a large
> degraded one, found multiplicity **lower** in the small-sample arm. We report this as
> uninterpretable rather than as evidence against the effect: degrading a training set changes
> more than its achievable accuracy, and the design cannot separate a genuine reversal from an
> artefact of the degradation mechanism itself.

**Claim:** nothing about the *n*-effect from E3. The observational result (30/30, surviving
both controls) stands; E3 is reported as inconclusive with its reason.
**May not claim:** that the effect is disproved, or that it is confirmed. Both readings are
unavailable here.
**What to do:** report it, state the design tension (`E3_DESIGN.md` §2), and let the
dose–response view (Option D) carry the descriptive story. Do not run a fourth experiment
hunting for a friendlier number — that is the behaviour the paper criticises.

---

## The invariant across all three

Whatever E3 returns, these are established and are reported identically:

1. Ambiguity under top-3 declines with *n*: **30/30, p = 1.9e-09**; strictest cell **27/30,
   p = 8.0e-08**, 0.018 absolute and ~24% relative. Lead with the strict cell, not the base.
2. The effect is **not** selection noise (V) and **not** architectural (E4), though ~45% of the
   absolute magnitude in the 12-family pool is.
3. **The ε-ball rule can report a significant effect in the wrong direction** on the same fits,
   driven by singleton near-optimal sets. Significance tracks the degeneracy rate, not the
   effect.
4. A reproducibility defect was found in our own pipeline, fixed, and is disclosed in the
   methods — along with the evidence that conclusions were unchanged across a 43,680-cell
   perturbation.
5. The calibration target was amended on measurement, before the outcome was seen, and the
   amendment is logged with its reason.

Points 3 and 4 are what makes this a paper rather than a result. Neither needs E3.
