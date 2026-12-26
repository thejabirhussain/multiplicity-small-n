# Degenerate Rashomon sets can reverse a predictive multiplicity result

**Mohammed Jabir Hussain Shaik** · School of Electronics, Electrical Engineering and Computer Science, Queen's University Belfast

**Preprint:** [10.5281/zenodo.25402700](https://doi.org/10.5281/zenodo.25402700) · Zenodo, CC BY 4.0. This DOI always resolves to the newest version; v2 (26 December 2026) is current, v1 (19 December 2026) is at 10.5281/zenodo.25402701

---

Two models that score the same can still disagree about which individuals they flag. That
disagreement is **predictive multiplicity**, and it is measured by picking a set of
near-optimal models and counting how often they conflict.

This paper shows that **two choices made outside the data change what that measurement
reports** — by enough to flip the answer.

## Finding 1 — the selection rule can invert the result

On identical model fits, across 30 public tabular datasets:

| Selection rule | Direction | Result |
|---|---|---|
| **top-3** (fixed size) | ambiguity higher at the **smallest** training size | 29 of 30, **p = 2.1×10⁻⁶** |
| **ε-ball, ε = 0.01** (the field standard) | ambiguity higher at the **largest** — the opposite | 22 of 30, **p = 0.0081** |

Same data. Same fits. Two defensible rules. Opposite published answers.

**The cause is degeneracy.** The ε-set collapses to a *single model* in **46.6% of cells**, where
ambiguity is zero by arithmetic rather than by agreement. Three lines of evidence:

- Excluding degenerate cells **removes the reversal**: p = 0.0081 → **p = 0.935**
- The same exclusion turns two non-significant results into **p < 10⁻⁴**
- Across conditions, **significance tracks the collapse rate, not the size of the effect**

That the tolerance matters is well known, and is not claimed here as a finding. The narrower
claim is that the set can collapse to *one* model, sending ambiguity to exactly zero.

## Finding 2 — multiplicity is not a function of accuracy

The standard objection to any small-sample multiplicity result is that it is "just" low accuracy.
This was tested by intervention rather than argued.

Large training sets were degraded until their accuracy matched small ones, by **flipping labels**
or by **adding feature noise**. Degradation touches the training split only; test labels and
features are never altered.

> At the same sample size and the same accuracy, ambiguity differs by **0.055** according only
> to which degradation mechanism was used — **28 of 29 datasets, p = 1.1×10⁻⁸**, replicating
> inside a single model class.

That gap is larger than the sample-size effect the study set out to measure. The common
objection does not hold.

## What is deliberately not claimed

The motivating observation — that ambiguity declines as training sets grow — holds in **all 30
datasets** under top-3 (p = 1.9×10⁻⁹) and survives both a fixed validation split and restriction
to a single model family (27 of 30, p = 8.0×10⁻⁸).

**It is not claimed causally.** The interventional design cannot separate sample size from the
degradation used to match accuracy. Reporting it as established would have been easy and would
not have been right.

## What the paper asks of practice

> Report the size of the near-optimal set, and how often it held exactly one model, alongside
> any multiplicity figure.

Neither costs anything to compute. Without them a reader cannot distinguish disagreement from
the absence of anything to disagree with, and figures from different studies are not comparable.

## Method

- **30 datasets** from OpenML, selected by numeric rules fixed before any model was fitted
  (binary target, 150–1200 rows, 4–80 features, minority class ≥ 15%). Nine datasets used in
  taught coursework were excluded by name. Two are held out of all tests because they appeared
  in an earlier pilot.
- Every dataset pinned in a committed manifest with OpenML `data_id`, row and feature counts,
  minority count, and a **SHA-256 checksum** over the cleaned design matrix and labels. A failed
  fetch raises an error; the loader never silently substitutes.
- **Two model pools**, each result reported for both: twelve classifiers across linear, kernel,
  instance-based, tree and probabilistic families; and twelve ℓ2-regularised logistic regressions
  on a log-spaced C grid, as the stricter single-family test.
- **Two selection rules run side by side on identical fits**: ε-ball (ε ∈ {0.01, 0.05}) and
  top-k (k ∈ {3, 5}).
- **Degeneracy rate** recorded as a first-class measure: the share of cells where the selected
  set contains exactly one model.
- Degradation sweep: two mechanisms × nine levels × 19 configurations × five test splits ×
  twenty draws — **243,140 rows** on the twelve-family pool, 243,164 on the single-family pool.
- Pre-registration with logged amendments; manipulation checks; sensitivity analyses; a 2×2
  control design for two identified confounds; per-cell seeding via BLAKE2b; Wilcoxon
  signed-rank on paired per-dataset means; Spearman ρ for within-dataset trend.

## Reproducibility defect, reported

An earlier version of this pipeline did not reproduce from its own repository. The numbers, both
causes and the fix are given in the paper. One cause was a loader that silently substituted the
next candidate dataset when a fetch failed — which is why it now raises instead. One dataset
(`divorce_prediction`) has since been withdrawn from OpenML and returns 404; it was in the
earlier run and was one of two near-separable counter-examples that run reported, so the panel's
composition changed. This is stated in the paper.

## Repository

```
main.tex, main.pdf     manuscript (TMLR format)
src/                   experiment, panel, analysis, dataset selection
results/               raw result data, including the degradation sweep
figures/, tables/      generated artefacts
PREREG-V-E4.md         pre-registration with logged amendments
REPRODUCIBILITY-DEFECT.md
requirements.txt
```

## Status

Preprint published with a permanent DOI. Submitted to **Transactions on Machine Learning
Research** (ISSN 2835-8856) when it reopens to new submissions on 4 January 2027.

## Related work by the same author

**Character accuracy conceals numerical error: silent value corruption in a clinical document
pipeline, and what actually prevents it.** Research Square,
[10.21203/rs.3.rs-11720966/v1](https://doi.org/10.21203/rs.3.rs-11720966/v1). Presented at the
2026 Bennett Oxford Symposium on Open Code in Science.

Both papers share one theme: **a standard metric can be satisfied while the thing it stands for
fails.** Character accuracy stays high while the numbers inside a clinical document go silently
wrong. Ambiguity reads zero while nothing has actually been measured. Each ends with a cheap
diagnostic that would have caught it.
