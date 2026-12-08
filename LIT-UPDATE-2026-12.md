# Literature update — 5 December 2026

All four papers downloaded as PDFs and read from source text. Every quote below is verbatim
from the paper, with a line reference into the extracted text. Nothing here is from a summary.

---

## 1. The gap is still open

No paper measures predictive multiplicity as a function of training-set size.

| Paper | Varies *n*? | What it does |
|---|---|---|
| Frohnapfel et al., **FAccT 2026** (arXiv:2602.11944) | No | Fixed sizes. Compares Rashomon-set approximation methods. |
| **Neurocomputing 2026** (arXiv:2609.32934) | No | Varies weight init, batch order, dropout at fixed ε. Pools of 100 models, 5 benchmarks. |
| *Data as a Lever* (arXiv:2510.21303, preprint) | Partly | *n* ∈ {500, 1000, 2000}, but only as a moderator of a dataset-**overlap** effect. |
| *Be Intentional About Fairness* (arXiv:2501.15634) | No | *N* = number of data records; the Rashomon set is over **flip vectors**, not trained models. |

**None of the four uses a top-*k* selection rule.** All four use an ε-ball. Top-*k* remains ours.

**Closest prior work is now `Data as a Lever`.** Its theoretical claim is that neighbouring
datasets with *greater inter-class distribution overlap* exhibit *lower* multiplicity. It must
be cited and distinguished: it studies overlap at *n* ≥ 500; we study size at *n* = 20–131.

---

## 2. Monotonicity — confirmed, but NARROWER than first reported

⚠️ **Correction to the 5 Dec first draft of this file.** I previously wrote that monotonicity
makes our ρ = +0.910 result "definitional" and not a discovery. **That was too strong.**
Reading the source shows why.

**Verbatim (2602.11944, line 635):**
> "This is as expected, since standard ambiguity is monotone: If new models are added to the
> Rashomon set, its value can only increase."

**Verbatim (line 461):** "Setting 𝛿 = 0 in the above definition recovers standard ambiguity."
So their *standard ambiguity* is exactly Marx et al.'s ambiguity — the quantity we measure.

**The crucial distinction:** this is monotonicity **under set inclusion**, not under
cardinality. R ⊆ R′ ⟹ A(R) ≤ A(R′). It says nothing about two sets of *different composition*
and similar size.

**Why that matters for us.** Our Rashomon sets at different *n* are **not nested** — the
models are refitted on different data. So monotonicity does **not** make our result trivial.
What it does is supply a *mechanism* that makes the coupling expected rather than mysterious.

**Correct statement for the paper:**
> Ambiguity is monotone under set inclusion (Frohnapfel et al., FAccT 2026). Our ε-rule
> admits a number of models that varies systematically with *n*. The measured coupling
> (median ρ = +0.910, positive in 30/30) is therefore an expected consequence of the rule,
> and its magnitude is what we quantify.

**Must NOT be claimed:** that we discovered the coupling.
**Can be claimed:** its magnitude, its direction reversal across ε, and its consequence.

**Bonus finding, useful to us (line 1276, §4.5):** "standard and 𝛿-ambiguities converge very
early in terms of the Rashomon set size, suggesting that a small Rashomon set suffices to be
representative." On COMPAS, |R| = 500 gives A ≈ 0.4799 against TreeFarms' 2 million models at
A ≈ 0.5204. This is a *partial* defence of small-*k* top-*k*, but their 500 is far above our
*k* = 3 or 5. **Cite as supportive context, not as validation of k=3.**

**Authors verified:** K. Frohnapfel, M. Seyfert, S. Bordt, U. von Luxburg, K. Meding.
FAccT '26, Montreal, 25–28 June 2026. doi:10.1145/3805689.3812252.

---

## 3. The "contradiction" dissolves — and hands us our mechanism

arXiv:2609.32934 (**Neurocomputing 2026**, doi:10.1016/j.neucom.2026.135822) says, verbatim
(line 127): *"Predictive multiplicity … is not directly related to Rashomon set size."*

**Their stated mechanism (lines 1107–1112), verbatim:**
> "The empirical size of the Rashomon set is primarily determined by the spread of the
> accuracy distribution within each pool, which in turn depends on the source of stochasticity
> being varied. Weight initialisation produces in several cases the widest accuracy
> distributions, resulting in **smaller Rashomon sets at fixed ϵ**: because individual models
> differ more substantially in their convergence quality, only a limited fraction falls within
> a given tolerance of the best model."

**So they hold ε fixed and vary the pool's accuracy spread.** Wider spread ⟹ fewer models
inside ε ⟹ smaller set — but the surviving models are genuinely more different, so ambiguity
is *higher*. Hence their inverse relation.

| | Lever | Why set size moves | Result |
|---|---|---|---|
| **Them** | stochasticity source, ε fixed | accuracy spread changes | size ↑, ambiguity ↓ (dissociation) |
| **Us** | *n* and ε | accuracy spread changes **with n** | size ↑, ambiguity ↑ |

**No contradiction.** Ambiguity depends on set size *and* set composition. They isolate
composition; we move size. Both are true.

### 3.1 ⚠️ CORRECTION — their driver is NOT our `score_spread`

An earlier draft of this file claimed their mechanism (accuracy spread) was already measured
in our panel as `score_spread`, closing the causal chain. **That was wrong.** Checked against
`src/experiment.py` line 183:

```python
spread = float(test_scores[keep].max() - test_scores[keep].min())
```

`score_spread` is the spread **within the already-selected set**, not the spread of the full
12-model pool. The Neurocomputing driver is the pool's accuracy distribution, which determines
*how many* models fall inside ε. These are different quantities, and for top-*k* the within-set
spread is mechanically constrained by *k*.

**To test their mechanism we would need to record the full-pool accuracy spread**, which the
panel does not contain. That is a cheap addition to `experiment.py` (one line, one re-run) and
is now a candidate experiment — see FINDINGS-2026-12-05.md §5.

**What actually closes the chain is different and stronger — see FINDINGS-2026-12-05.md.**

---

## 4. The exponential-growth theorem — do NOT cite as support

**Verbatim (2501.15634, lines 720–723):**
> "the size of the Rashomon set grows exponentially in 𝑁, the number of elements in the
> dataset, but the base of the exponential function 𝐵 is an increasing function of 𝜖. …
> For sufficiently large 𝜖, all 2^𝑁 flip vectors are in the Rashomon set, so 𝐵 = 2."

⚠️ **Their Rashomon set is a set of flip vectors over data records, with 2^N members —
not a set of trained models.** It is a different mathematical object from ours. Citing it as
support for "set size depends on sample size" in our setting would be an overclaim.

**Use:** cite as related theory, state the difference in the same sentence, or omit.
**Venue status unresolved:** arXiv v1 says "Submitted for publication" with a placeholder
DOI, but a separate ACM DL record (10.1145/3757887.3763011) appeared in search. **Resolve
before citing.**

---

## 5. Revised novelty position

Replaces §5 of SECOND_PAPER_CONTEXT.md.

**Not novel**
- multiplicity exists; it is higher on harder problems; variance falls with *n*
- small datasets give arbitrary predictions (qualitative, Cooper et al. 2024)
- that ambiguity rises as models are added to the set — **monotone by definition** (Frohnapfel et al. 2026)
- that Rashomon set size tracks accuracy spread — **stated in Neurocomputing 2026**

**Novel, on the evidence already in hand**
- that the **ε-ball and top-*k* rules disagree about whether the effect exists** on identical
  fits (ε=0.05: ambiguity p = 0.152 vs discrepancy p = 0.007; top-3: p = 4.7e-07)
- that ε-ball set size moves with *n* in **opposite directions** at ε=0.01 and ε=0.05
- the **complete measured mechanism** in §3.1, linking *n* → spread → set size → ambiguity
- the consequent **comparability failure** for published ambiguity figures
- the first measurement of multiplicity vs *n* at *n* = 20–131 **with set size held fixed**

**Novel only if E3 supports it**
- an interventional separation of sample-size effects from accuracy effects

---

## 6. Open items

1. Resolve the venue of arXiv:2501.15634 before citing.
2. Read `Data as a Lever` §5 in full; it is the paper to distinguish ourselves from.
3. Check 2602.11944 Appendix D.2 ("Determining the subset size…") — the one place a
   sample-size analysis could hide. **Not yet read.**
4. Verify the author list of arXiv:2609.32934 from the PDF front matter. **Not yet read.**
5. E4 (within-class replication) and E5 (set composition) are now **more** important, because
   Neurocomputing 2026 shows composition drives ambiguity independently of size.

---

# Novelty check for the measurement framing — 8 December 2026

Run after E3 returned, to decide the paper's framing on evidence rather than
preference. Two targeted searches plus a verbatim read of one primary source.

## N.1 The decisive find: the pathology is already being patched, unnamed

**Ganesh, Hsu & Farnadi, "Data as a Lever: A Neighbouring Datasets Perspective on
Predictive Multiplicity", arXiv:2510.21303v2.** Read verbatim from the PDF,
Appendix C.1, page 15, paragraph "Choosing Rashomon parameter ε".

They set ε to the smallest value giving **at least 50 models** in the Rashomon
set, and choose it **separately for each random seed, initial dataset size, and
number of steps**, shared across algorithms within a setting.

Three things follow, and all three support the measurement framing:

1. **Set collapse is a real operational problem.** A floor of 50 models is a
   guard against it. Nobody writes that guard unless small sets bite.
2. **It is framed as bookkeeping, not as a threat to validity.** The paragraph
   presents it as making sure there are "enough models", with no statement that
   a small or singleton set distorts the metric. The pathology is handled and
   not named.
3. **Their fix makes ε a function of dataset size.** ε is chosen per initial
   dataset size. So their multiplicity values at different *n* are not measured
   at a common tolerance. That is precisely the confound this paper identifies:
   **when the selection rule is retuned per condition, measured multiplicity is
   no longer comparable across conditions.** They avoided degeneracy by
   introducing a size-dependent ε. We avoid it by using top-*k*.

This is primary-source evidence that the problem is live in current work. It is
a related-work citation, not a scoop: they are not claiming to study it.

## N.2 What the ε-sensitivity literature already establishes

Searched and found; these must be cited and distinguished, not ignored:

- **Fairness, Size, and Multiplicity in the Rashomon Set** (arXiv:2501.15634):
  set size grows with ε and with dataset size. Overlaps our *n*-direction.
- **The Impact of Stochasticity on the Rashomon Effect** (arXiv:2609.32934): on
  easy datasets the set fills the whole pool even at small ε; on hard ones it
  grows gradually. So ε-sensitivity is known to be dataset-dependent, and it
  reports downstream conclusions that were robust to ε.
- **Consensus on Feature Attributions in the Rashomon Set** (JMLR 24): argues
  any experimental choice, ε included, needs a sensitivity analysis.
- **Unique Rashomon Sets for Robust Active Learning** (arXiv:2503.06770): tunes
  ε on test accuracy and concedes that as a limitation.

**Conclusion: "ε matters" is known and is NOT our contribution.** Claiming it
would be the kind of overstatement this project refuses.

## N.3 What is left, stated narrowly enough to defend

No source found documents any of the following:

1. That the ε-set can collapse to a **single model**, forcing ambiguity to
   **exactly zero** rather than to a small number, so the metric stops measuring
   disagreement and starts measuring set occupancy.
2. That the **degeneracy rate is itself correlated with the variable under
   study**, so the bias is not noise but a systematic, direction-carrying one.
3. That this can make a hypothesis test **significant in the reversed
   direction** on identical model fits — our cell B, ε=0.01: 8/30, p=0.0081,
   against top-3's 29/30, p=2.1e-06, with a singleton set in 46.6% of cells.
4. That **significance tracks the degeneracy rate rather than the effect size**
   across conditions (ε=0.05 non-significant where singletons are 17–19%,
   highly significant where they are 6–7%, on data where the effect is smaller).
5. That **stratifying on set size recovers** the effect (p=7.23e-05 against
   p=0.152 unadjusted), which separates "hidden" from "absent".

**Search limits, stated plainly.** Two searches on 8 December plus the four
papers reviewed in December, one primary source read verbatim. This is not an
exhaustive review, and the ε-sensitivity cluster above shows the neighbourhood
is active. Before submission this needs a systematic search, and claim 1 in
particular should be checked against the Rashomon-capacity literature, where a
degenerate set has an obvious capacity analogue.

## N.4 Effect on the framing decision

The headline cannot be "ε choice matters" (known, N.2). It can be: **measured
multiplicity is contaminated by the selection rule and by the cause of
inaccuracy, with a worked case where the contamination reverses a significant
result.** N.1 shows the first contamination is being silently patched in current
work; E3 establishes the second. Both are identified. The *n*-effect stays as
the motivating observation with its causal status open.
