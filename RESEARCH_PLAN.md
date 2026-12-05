# Phase 1 — critical literature review, the gap, and a research design

Compiled 19 November 2026. Every paper below was checked against its primary source
(arXiv abstract page, publisher record or full PDF), not from memory. Page numbers and
venues verified. Nothing in this document is a finding yet; Section 6 reports a
*preliminary* test on existing data and states plainly what it cannot establish.

---

## 1. What the literature has actually established

### 1.1 The definitional layer

**Marx, Calmon and Ustun (ICML 2020), arXiv:1909.06677.** Defines the empirical Rashomon
set and two measures over it: **ambiguity** (proportion of individuals on whom near-optimal
models disagree) and **discrepancy** (largest proportion of predictions that flip if the
deployed model is swapped). The Rashomon set is an ε-ball: every model within ε of the best
empirical risk. *Assumption that matters to us:* the set is defined over a **single
hypothesis class**, and its membership is determined by the data, so its cardinality is not
controlled. Experiments are at one sample size per dataset.

**Watson-Daniels, Parkes and Ustun (AAAI 2023), 37(9):10306–10314,
doi:10.1609/aaai.v37i9.26227.** Extends multiplicity from thresholded labels to
**probabilistic** classification, with optimisation-based methods for convex ERM. Critically
for us, the abstract states they *"provide insight into how predictive multiplicity arises
by analyzing the relationship between predictive multiplicity and data set characteristics
(outliers, separability, and majority-minority structure)."*

> **This is the paper that most threatens our novelty.** Separability is an accuracy-like
> property: less separable data admits lower achievable accuracy *and* shows more
> multiplicity. Any reviewer who knows this paper will immediately ask whether "small *n*
> causes multiplicity" is just "small *n* makes the problem effectively less separable".
> It is not enough for us to show multiplicity rises as *n* falls. We must show it rises
> **beyond** what the accompanying accuracy decline predicts.

**Hsu and Calmon (NeurIPS 2022), arXiv:2206.01295.** Introduces **Rashomon Capacity**, an
information-theoretic metric for multiplicity in probabilistic classifiers, and shows the
capacity of a sample is captured by at most *c* models for *c* classes. This is a
**measurement contribution**, not a study of what *determines* multiplicity. It does not
bear on sample size. It matters to us only as evidence that the field's effort has gone into
*metrics*, not into *determinants*.

### 1.2 The structural layer

**Semenova, Rudin and Parr (FAccT 2022), pp. 1827–1858, doi:10.1145/3531146.3533232.**
Introduces the **Rashomon ratio**: the volume of the set of accurate models over the volume
of the hypothesis space. The argument is about the *existence of simpler models*, not about
multiplicity of predictions. The follow-up line links **larger Rashomon ratios to noisier
data**. Note the direction carefully: noise → larger Rashomon set. Combined with our own
finding that ambiguity tracks set size at median ρ ≈ +0.8 to +0.9 in 30/30 datasets, this
gives a *competing mechanistic story* for our result that we must rule out: small *n* behaves
like high noise, high noise inflates the Rashomon set, and a bigger set disagrees more.
**Our top-*k* design already blocks this channel** by fixing set size — which is the single
strongest methodological card we hold.

**Breiman (2001), *Statistical Science* 16(3):199–231.** The origin of the Rashomon framing.
Context, not evidence.

**D'Amour et al. (JMLR 2022), 23(226):1–61.** Underspecification: pipelines admit many
predictors that are equivalent on the i.i.d. test set but behave differently under shift.
Adjacent, and about *why* multiplicity exists, but it studies shift, not sample size.

**Black, Raghavan and Barocas (FAccT 2022), pp. 850–863, doi:10.1145/3531146.3533149.**
Positions multiplicity as an opportunity and a governance problem. Conceptual.

### 1.3 The variance layer — the literature we were missing

This is the body of work that our draft does not cite and should.

**Chen, Johansson and Sontag (NeurIPS 2018), arXiv:1805.12002.** Decomposes cost-based
discrimination into **bias, variance and noise**, and argues that unfairness *"induced by
inadequate sample sizes or unmeasured predictive variables should be addressed through data
collection, rather than by constraining the model."* They vary training set size explicitly
as a probe for variance-induced error.

> **Implication for us:** that variance falls with *n* is textbook, and its consequences for
> a downstream social quantity were worked out eight years ago. We cannot present
> "disagreement falls as data accumulates" as a discovery. It is expected.

**Cooper et al. (AAAI 2024), arXiv:2301.11562,** *Arbitrariness and Social Prediction: The
Confounding Role of Variance in Fair Classification.* Defines **self-consistency** as a
variance-derived measure of disagreement between predictions from models trained on
**different training sets**, builds an abstaining ensemble, and runs the largest empirical
study of variance in fair binary classification. Two things matter enormously here:

1. They explicitly use the Domingos (2000) bias–variance decomposition framing, which is the
   machinery we would need.
2. In their extended results they write: *"Particularly in smaller datasets, the learning
   process produces models with a large degree of variance."*

> **Implication for us:** the qualitative claim "small data → more arbitrariness" is already
> **stated in print**. It is an observation in an appendix, not a controlled result, and it
> is about bootstrap variance within one model class rather than multiplicity over a
> near-optimal set — but we must cite it and position against it, not around it.

### 1.4 What is genuinely absent

A systematic search (arXiv, Google Scholar, publisher records) returned **no study that
measures predictive multiplicity as a controlled function of training-set size**. The
closest items are: a 2026 EU AI Act paper concerned with how many models are needed to
estimate ambiguity stably; a ranking-multiplicity paper where set size varies with utility
dispersion, not *n*; and a cell-fate paper warning that small model ensembles give unstable
multiplicity estimates. None of these varies *n*.

---

## 2. The precise gap

Three statements, in increasing order of what remains open:

| Statement | Status |
|---|---|
| Multiplicity is higher when a problem is harder (less separable, noisier) | **Established** — Watson-Daniels et al.; Semenova et al. |
| Prediction variance falls as *n* grows, with social consequences | **Established** — Chen et al.; classical theory |
| Smaller datasets produce more arbitrary predictions | **Stated qualitatively** — Cooper et al., appendix observation |
| Multiplicity measured as a controlled function of *n*, with Rashomon set size held fixed | **Not done** |
| **Multiplicity rises at small *n* beyond what the accompanying accuracy decline explains** | **Open. This is our question.** |

The gap is narrower than the current draft assumes. The draft's headline — 28/30 datasets,
p = 4.7 × 10⁻⁷ — demonstrates the fourth row. On its own it is vulnerable to the obvious
objection, and the obvious objection is correct in principle: at small *n* the models are
worse, and worse models disagree more by construction.

---

## 3. Research question and hypotheses

**RQ.** Does predictive multiplicity increase as the training set shrinks, *over and above*
the increase attributable to the accompanying decline in predictive accuracy?

- **H₀ (the deflationary account).** Multiplicity is a function of achieved accuracy. Any
  apparent effect of *n* disappears once accuracy is held constant. Small *n* matters only
  because it lowers accuracy.
- **H₁ (the claim worth making).** Sample size has an effect on multiplicity that survives
  conditioning on accuracy: at equal accuracy, models trained on less data disagree more.

H₁ is the interesting hypothesis because it implies something a practitioner cannot read off
a validation curve. If two pipelines report the same accuracy, the one built on less data is
the more arbitrary, and nothing in the standard report shows it.

**What would falsify H₁:** an accuracy-matched comparison in which ambiguity does not differ
by *n*, or an interventional experiment in which degrading a large-*n* model to small-*n*
accuracy reproduces small-*n* multiplicity in full.

---

## 4. Why the existing design does not settle it

1. **Accuracy is not controlled anywhere in the current paper.** It is not measured against,
   reported, or adjusted for.
2. **The pool is twelve heterogeneous classifiers, not a single hypothesis class.** Marx et
   al.'s Rashomon set is within-class. Ours is across-family, so part of the disagreement we
   measure is *architectural*, not epistemic. This must be stated, and ideally a within-class
   replication run.
3. **top-*k* fixes cardinality but not composition.** At small *n* the top 3 may be three
   genuinely different families; at large *n*, three variants of one. Set size is controlled;
   set *diversity* is not. This is a live alternative explanation we have not addressed.

---

## 5. Proposed design

Three experiments, in increasing strength of inference.

**E1 — Observational adjustment (cheap, weak).** Partial correlation of ambiguity with *n*
controlling for achieved accuracy, per dataset, aggregated with the dataset as the unit.
Report alongside the unadjusted figure. *Weakness:* adjusts for measured accuracy, which at
small *n* is itself noisy.

**E2 — Accuracy-matched pairs (moderate).** Within each dataset, pair a small-*n* cell with a
large-*n* cell of statistically indistinguishable accuracy; compare ambiguity.
*Weakness, and it is a serious one:* matching on a **noisily measured** covariate does not
match the underlying quantity. Accuracy estimates at small *n* have higher variance, so a
small-*n* cell matched on observed accuracy will tend to have lower *true* accuracy —
biasing the comparison **toward** H₁. This must be acknowledged, and it is why E3 exists.

**E3 — Interventional accuracy degradation (the decisive one).** Take a large-*n* training
set. Inject label noise at a rate calibrated so that achieved validation accuracy matches
that of a small-*n* cell on the same dataset. Measure multiplicity under the same top-*k*
rule. Because accuracy is **manipulated rather than conditioned on**, the
regression-to-the-mean problem in E2 does not arise.

- If degraded-large-*n* multiplicity ≈ small-*n* multiplicity → H₀. The effect is accuracy.
- If small-*n* multiplicity remains higher → H₁, with an interventional warrant.

**E4 — Within-class replication (robustness).** Repeat the headline analysis with a single
hypothesis class (regularised logistic regression over a grid), making the set a genuine
Marx-style Rashomon set. Confirms the effect is not an artefact of pooling model families.

**E5 — Set-composition control.** Record family diversity of the selected top-*k* set at each
*n* and test whether it mediates the effect.

Pre-specify every constant before inspecting results, as in the existing study. Report E1–E3
whatever they show.

---

## 6. Preliminary evidence from the data we already have

Run 19 Nov 2026 on `results/multiplicity_panel.csv`, top-*k* rules, 30 datasets,
`best_test` as the accuracy proxy. **These are E1 and E2 only. E3 has not been run.**

**The confound is real.** Accuracy does rise with *n*: median Spearman ρ = **+0.943**,
positive in **27/30** datasets. So the objection was not hypothetical.

**E1 — partial correlation, controlling for accuracy:**

| Rule | Unadjusted median ρ | Partial median ρ | Negative in | Wilcoxon |
|---|---|---|---|---|
| top-3 | −0.943 | **−0.623** | 23/29 | p = 3.4 × 10⁻⁴ |
| top-5 | −0.943 | **−0.557** | 24/29 | p = 1.0 × 10⁻³ |

**E2 — accuracy-matched pairs** (|Δ accuracy| < 0.02, *n* ratio ≥ 1.5):

| Rule | Higher at smaller *n* | Mean difference | Wilcoxon |
|---|---|---|---|
| top-3 | **25/27** | +0.0265 | p = 9.5 × 10⁻⁶ |
| top-5 | **25/27** | +0.0442 | p = 8.0 × 10⁻⁶ |

**Reading this honestly.** The effect is substantially **attenuated** by controlling for
accuracy — ρ moves from −0.94 to −0.62 — which means a large part of the raw result *is*
the accuracy confound, exactly as suspected. But it does not vanish, and at matched accuracy
the smaller training set still shows more disagreement in 25 of 27 datasets.

**What this does not establish.** E2 inherits the matching-on-noisy-covariate bias described
above, which pushes in the direction of the result we got. E1's control is a linear fit on
ranks, which is crude. Neither is interventional. **We cannot claim H₁ on this evidence.**
What we can say is that the deflationary account H₀ is unlikely to be the whole story, and
that E3 is worth running.

---

## 7. Assessment of novelty

**Honest position: the contribution is real but narrower than the current draft implies.**

Not novel: that multiplicity exists; that it is higher on harder problems; that variance
falls with *n*; that small datasets give arbitrary predictions, as a qualitative remark.

Novel, if E3 supports it:
1. The first controlled measurement of multiplicity as a function of *n* with Rashomon set
   size held fixed.
2. An interventional separation of multiplicity due to sample size from multiplicity due to
   accuracy — which, to the extent the search reached, nobody has attempted.
3. The methodological finding already in hand: ε-ball set size varies with *n*, in a
   direction that depends on the tolerance, so published ambiguity figures are not comparable
   across studies unless set size is reported.

Point 3 may be the most durable contribution, because it affects how everyone else's numbers
should be read. It is also the one that is fully established by data we already have.

**Recommendation.** Run E3 and E4 before writing anything. If E3 collapses the effect, the
paper becomes a methodological note built on point 3, which is still worth publishing and
still honest. That outcome should be planned for, not feared.

---

## 8. References verified

1. Breiman, L. (2001). *Statistical Science* 16(3):199–231.
2. Chen, I., Johansson, F. D., Sontag, D. (2018). NeurIPS. arXiv:1805.12002.
3. Cooper, A. F. et al. (2024). AAAI. arXiv:2301.11562 (v8, 6 Mar 2024).
4. D'Amour, A. et al. (2022). *JMLR* 23(226):1–61.
5. Black, E., Raghavan, M., Barocas, S. (2022). FAccT, 850–863. doi:10.1145/3531146.3533149.
6. Hsu, H., Calmon, F. P. (2022). NeurIPS. arXiv:2206.01295.
7. Marx, C., Calmon, F., Ustun, B. (2020). ICML. arXiv:1909.06677.
8. Semenova, L., Rudin, C., Parr, R. (2022). FAccT, 1827–1858. doi:10.1145/3531146.3533232.
9. Watson-Daniels, J., Parkes, D. C., Ustun, B. (2023). AAAI 37(9):10306–10314.
   doi:10.1609/aaai.v37i9.26227.
