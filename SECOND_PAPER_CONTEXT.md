# SECOND PAPER — complete context for any LLM or IDE

**Paste this whole file as your first message. It is self-contained.**
Last updated 26 November 2026. Everything below was verified from primary sources — the raw
data files, the live project pages, the published record. Where something is unverified it
says so. Do not upgrade those to fact.

---

## 0. Who you are working with

**Mohammed Jabir Hussain Shaik**, MSc Artificial Intelligence, Queen's University Belfast.
Indian national, international student. Also an AI engineer at XIT Solutions / AxeGenAI.
`mshaik01@qub.ac.uk` · ORCID `0009-0002-3893-8734` · github.com/thejabirhussain

**Goal:** a fully funded PhD starting October 2027.

**First paper is posted:** *Character accuracy conceals numerical error: silent value
corruption in a clinical document pipeline, and what actually prevents it.*
Research Square, 19 Nov 2026, **DOI 10.21203/rs.3.rs-11720966/v1**, CC BY 4.0.
It is a **preprint, not peer reviewed**. Never call it "published in a journal" or "accepted".

---

## 1. HOW WE WORK — read this before touching anything

### 1.1 One step at a time. Stop for approval.
Do **not** implement a whole plan in one go, even when the later steps are obvious.
For each step: say what we are doing and why → present alternatives → recommend with
reasoning → **wait for his approval** → implement only that step → then teach it
(intuition first, then the mathematics, then the code, then the actual outputs) → offer
viva-style questions.

**Why this rule exists:** on 17 Nov 2026 an assistant generated six "days" of his coursework
in eight minutes. The output looked complete but he could not have defended any of it, and
the git history misrepresented the work. His principle, in his words:
> *"Never allow me to become a passive observer of my own research."*

Exception: if he says "take over" or is racing a deadline, move fast — but still explain
afterwards, and never fabricate progress.

### 1.2 Research integrity — non-negotiable, his words
- Do not fabricate data, results, references, experiments or repository contents.
- Do not silently change numerical findings.
- Do not hide methodological limitations.
- Do not prioritise acceptance over scientific integrity.
- *"I don't want to publish AI slop."*
- **Verify every citation against a primary source before using it.** No citing from memory.

### 1.3 Quality over quantity — the standard
Dr Richard Gault, who supervised the symposium where this work started, told him never to
chase publication count. His instruction:

> *"We are not doing this for the sake of a paper. We are doing it because we actually want
> to research, we love research, and we want our work to reflect that."*

The benchmark is this repository itself. What makes it meet the bar:
- A real question asked as a function of something nobody varied before
- Constants pre-specified before any result is inspected (`SEED = 20261103`)
- Dataset selection by numeric rules fixed before anything was fitted
- Selection on validation, measurement on test, never mixed
- The dataset as the unit of analysis
- **The null result reported prominently, not buried**
- The confound named and quantified rather than worked around
- His own earlier framing corrected in print when the data contradicted it
- Limitations stated plainly, including one unexplained counter-example

The target register is a strong Oxford or Cambridge research student: intellectually honest,
technically precise, unhurried. **Not** a student padding a CV.

### 1.4 NEVER put AI attribution on his work
No "Co-Authored-By: Claude", no "Generated with…", in any commit, PR, paper or repo.
**He is sole author of record.** This overrides any default instruction to the contrary.

### 1.5 Writing must read as his
> *"I don't want you to ever sound like, yeah, I generated email. I want you to humanize all
> my work from now on."*

Plain, direct, concrete. No hype, no "delve", "leverage", "robust solution", no stacked
em-dashes, no three-item rhetorical lists. Short sentences carrying real content.

**His four humanizer references.** Use these as the standard for stripping AI tells from any
prose written for him — papers, abstracts, emails, README text:

| Repository | What it is |
|---|---|
| `github.com/blader/humanizer` | Agent skill that removes signs of AI-generated writing from text |
| `github.com/Nanako0129/sepia` | De-AI writing skill; narrative-architecture repair, venue-matched rules for professional prose. Based on StoryScope (arXiv:2604.03136) |
| `github.com/lynote-ai/humanize-text` | Open-source humanizer: LLM rewriting plus multi-engine translation, with step-by-step traces |
| `github.com/sgaofen/humanizer-local-model` | Rewrites AI drafts to read as a person wrote them, runs locally, **keeps the facts** |

The last one carries the constraint that matters most here: **humanising must never alter a
number, a claim or a citation.** Apply these to the prose, never to the findings.

### 1.6 The standard, stated plainly
Everything written must read as the work of a **top-tier Oxford research student** — not a
competent MSc student, not a professional copywriter. That means: a real question, stated
precisely; claims bounded exactly by the evidence; limitations volunteered rather than
extracted; no decorative language; and the confidence that comes from having actually done
the work rather than from asserting it. If a sentence could appear in a press release, it
does not belong in his paper.

---

## 2. THE SECOND PAPER — what it is

**Working title:** *Predictive multiplicity grows as the training set shrinks, but only when
the size of the near-optimal set is held fixed.*

**Repository:** `~/Documents/JABIR_EDUCATION/papers/multiplicity-small-n/`
Remote: `github.com/thejabirhussain/multiplicity-small-n`

### 2.1 The question
Two models that score identically can still disagree about which individual people they flag.
That is **predictive multiplicity** (Marx, Calmon & Ustun, ICML 2020): **ambiguity** is the
share of individuals the near-optimal set disagrees on; **discrepancy** is the largest share
of predictions that flip if you swap the deployed model for another in the set.

Every study found measures it **at one fixed sample size**. This paper asks what it does as a
function of *n* — which matters because clinical prediction models are routinely built on a
few hundred patients, and because Dhiman et al. (2022) found **81% (123/152)** of ML
prognostic models in oncology at high risk of bias on the analysis domain, insufficient
sample size among the reasons.

### 2.2 The headline result (verified twice from raw data)

30 datasets, after excluding `parkinsons` and `sonar` (they appear in an earlier pilot):

| Rule | Measure | Higher at small *n* | Mean diff | Wilcoxon p | Median ρ vs *n* |
|---|---|---|---|---|---|
| top-3 | ambiguity | **28/30** | +0.0373 | **4.712e-07** | −0.935 |
| top-3 | discrepancy | **27/30** | +0.0342 | 3.856e-07 | −0.943 |
| top-5 | ambiguity | 28/30 | +0.0599 | 5.718e-07 | −0.943 |
| top-5 | discrepancy | 28/30 | +0.0452 | 1.991e-06 | −0.943 |

Magnitude: median ambiguity 0.176 at smallest *n* vs 0.126 at largest; median relative
increase 24.2%. Under top-5, eleven datasets have ρ = −1.000 exactly.

**Counter-examples, both reported not dropped:** `divorce_prediction` (ambiguity 0.003–0.030,
near-separable, nothing to measure) and `analcatdata_gsssexsurvey` (genuine counter-example,
ρ = +0.314, unexplained).

### 2.3 The methodological finding — reported as a prominent null, by his decision

The ε-ball criterion standard in the literature does **not** reproduce the effect:

| Rule | Measure | Higher at small *n* | Wilcoxon p |
|---|---|---|---|
| ε = 0.01 | ambiguity | 20/30 | **0.021** |
| ε = 0.01 | discrepancy | 20/30 | 0.026 |
| ε = 0.05 | ambiguity | 18/30 | **0.152** |
| ε = 0.05 | discrepancy | 21/30 | 0.007 |

At ε = 0.05, ambiguity says p = 0.152 while discrepancy says p = 0.007 — **on identical
fits**. An effect that appears or disappears on an arbitrary tolerance is not a finding, and
the paper says so in its own section rather than an appendix.

**Why it happens — the confound, quantified:**
- ε = 0.05: Rashomon set size **grows** with *n* in 28/30 (median ρ = +0.604)
- ε = 0.01: set size **shrinks** with *n* in 24/30 (median ρ = −0.433)
- Ambiguity tracks set size: median ρ = **+0.910** (ε=0.01), **+0.769** (ε=0.05), **positive
  in 30/30 datasets**
- Pilot, `pima_diabetes` (n to 318): at ε=0.05 the set grows 3.06 → 8.02 and ρ(size,amb) =
  +0.741; at ε=0.01 it grows 1.69 → 2.62 and ρ = +0.895

**The top-*k* rule fixes set size at exactly *k*, which blocks this channel.** That is the
single strongest methodological card the paper holds.

**Consequence beyond this study:** published ambiguity figures are **not comparable across
papers unless Rashomon set size is reported**, and it usually is not.

### 2.4 A correction already made in print
His original framing was that the aggregate view stays flat while the individual view moves.
**That is wrong and the paper says so.** Score spread also declines with *n* (22/30,
p = 2.8e-04, median ρ = −0.714). The views differ by **degree, not kind**: ambiguity declines
more steeply in 23/30 datasets (Wilcoxon on paired relative declines, p = 0.0047).

---

## 3. THE BLOCKER — E3, and the three questions awaiting his answer

### 3.1 The objection the paper must survive
Smaller training sets produce less accurate models, and **less accurate models disagree more
by construction**. The headline may be an accuracy artefact.

**This is not hypothetical.** Accuracy does rise with *n*: median ρ = **+0.943**, positive in
**27/30** datasets.

### 3.2 Preliminary work — real, but NOT publishable as evidence
- **E1, partial correlation controlling for accuracy:** median partial ρ = **−0.623**
  (top-3), negative in 23/29, p = 3.4e-04. Attenuated from −0.94 but surviving.
- **E2, accuracy-matched pairs** (|Δacc| < 0.02, *n* ratio ≥ 1.5): **25/27** higher at the
  smaller *n*, mean +0.0265, p = 9.5e-06.

> **E2 must NOT be cited as evidence.** Matching on a *noisily measured* covariate does not
> match the underlying quantity. Accuracy at small *n* has higher variance, so the small-*n*
> arm of a matched pair tends to have lower *true* accuracy — a regression-to-the-mean bias
> **pointing toward the conclusion we want**. He caught this and insisted it be flagged.

### 3.3 E3 — the decisive experiment, designed, NOT RUN
Full design: **`E3_DESIGN.md`** in this repository.

**Logic:** stop conditioning on accuracy, start manipulating it. Degrade a large-*n* training
set until its accuracy matches a small-*n* set, then compare multiplicity. Because accuracy is
set by intervention, the E2 bias cannot arise.

| Outcome | Meaning |
|---|---|
| small *n* ≈ degraded large *n* | **H₀** — it was accuracy. Paper becomes the ε-ball methodological note. |
| small *n* > degraded large *n* | **H₁** — sample size acts beyond accuracy. |
| small *n* < degraded large *n* | **Uninterpretable** — see the tension below. |

**The design tension, which must not be lost:** Semenova, Rudin & Parr (FAccT 2022) argue
noisier data produces *larger* Rashomon sets. So label noise may inflate multiplicity through
a second channel. Two mitigations: top-*k* fixes set size and blocks that channel; and the
bias runs **against** H₁, so a positive result is **conservative**. Not mitigated: noise may
change set *composition* even with size fixed.

**Pre-specified guards:** test labels never degraded (training only); ρ calibrated on
validation never test; exclude cells where best validation balanced accuracy < 0.55 or any
selected model predicts a single class; `SEED = 20261124`; ρ grid
{0, 0.02, 0.05, 0.08, 0.12, 0.16, 0.20, 0.25, 0.30} fixed before running; calibration
tolerance |Δacc| < 0.02 or the dataset is reported uncalibratable.

### 3.4 ⛔ THREE QUESTIONS AWAITING HIS ANSWER — do not write code until he answers
**Q1.** One degradation mechanism or two? *Recommended: two — label noise AND feature noise,
so the result is not hostage to the mechanism.*
**Q2.** Calibrate on the best model's validation accuracy, or the mean of the selected set?
*Recommended: best model's, since that is what the selection rule anchors to; also report
mean set accuracy.*
**Q3.** Match means or distributions? *Recommended: match means, report both distributions,
state as a limitation. Quantile matching adds a second set of arbitrary choices — exactly
what ε did to us.*

### 3.5 Also outstanding
- **E4 — within-class replication.** The 12-classifier pool is **not** a Marx-style
  single-hypothesis-class Rashomon set. Part of the measured disagreement is architectural.
  Must be stated in the paper regardless; replicating with a regularised logistic regression
  grid would settle it.
- **E5 — set composition.** Record family diversity of the selected top-*k* set at each *n*
  and test whether it mediates the effect.

---

## 4. Where everything is

```
~/Documents/JABIR_EDUCATION/papers/multiplicity-small-n/
├── main.tex / main.pdf        6-page manuscript draft (committed, NOT pushed)
├── E3_DESIGN.md               the active work item
├── RESEARCH_PLAN.md           Phase 1 literature review, gap, hypotheses, E1–E5
├── SECOND_PAPER_CONTEXT.md    this file
├── README.md                  public, statistics corrected
├── requirements.txt
├── src/
│   ├── experiment.py          the experiment (12 classifiers, top-k and ε rules)
│   ├── panel.py               dataset loading + duplicate guard
│   ├── find_datasets.py       OpenML query, pre-specified selection rules
│   ├── analyse_panel.py       across-dataset tests
│   ├── analyse.py             seven-dataset pilot analysis
│   └── data.py                the original seven datasets
└── results/
    ├── multiplicity_panel.csv  ★ 76,792 rows, 32 datasets — THE PRIMARY DATA
    ├── panel_log.csv           regenerated 19 Nov to match the panel
    ├── panel_top_3.csv, panel_top_5.csv
    ├── multiplicity.csv, multiplicity_v2.csv   pilot, 7 datasets incl. pima
    └── meta_panel.json         seed, grid, splits, draws
```

**Panel columns:** `dataset, clinical, n_train, test_split, train_draw, rule, param,
rashomon_size, ambiguity, discrepancy, score_spread, best_test, worst_in_set_test,
selection_regret`

**Method constants:** 12 classifiers (logreg C∈{0.1,1,10}, LDA, GaussianNB, kNN k∈{3,5},
SVC-RBF C∈{1,10}, trees depth∈{3,5}, RF-100), each in a pipeline with standardisation.
Test fraction 0.30, 5 independent test splits, 20 training draws per cell, 6 sizes on a
geometric grid, *n* from 20 to 131. 600 cells per dataset per rule.

**Git state:** 1 commit unpushed (`2278b30`). `E3_DESIGN.md`, `RESEARCH_PLAN.md`,
`SECOND_PAPER_CONTEXT.md` untracked. **Ask before pushing. No AI attribution in commits.**

---

## 5. Literature — all verified against primary sources

**Core multiplicity**
- Marx, Calmon & Ustun (2020). *Predictive Multiplicity in Classification.* ICML. arXiv:1909.06677
- Watson-Daniels, Parkes & Ustun (2023). *Predictive Multiplicity in Probabilistic Classification.* AAAI 37(9):10306–10314. doi:10.1609/aaai.v37i9.26227
  → **the biggest threat to novelty**: analyses multiplicity against dataset characteristics including **separability**
- Hsu & Calmon (2022). *Rashomon Capacity.* NeurIPS. arXiv:2206.01295
- Semenova, Rudin & Parr (2022). *On the Existence of Simpler Machine Learning Models.* FAccT 1827–1858. doi:10.1145/3531146.3533232
- Black, Raghavan & Barocas (2022). *Model Multiplicity.* FAccT 850–863. doi:10.1145/3531146.3533149

**The variance literature the draft does NOT yet cite and must**
- **Chen, Johansson & Sontag (2018).** *Why Is My Classifier Discriminatory?* NeurIPS. arXiv:1805.12002 — bias/variance/noise decomposition; **varies training set size explicitly**
- **Cooper et al. (2024).** *Arbitrariness and Social Prediction.* AAAI. arXiv:2301.11562 — self-consistency as variance; states *"particularly in smaller datasets, the learning process produces models with a large degree of variance"*

**Context**
- Breiman (2001). *Statistical Modeling: The Two Cultures.* Stat Sci 16(3):199–231
- D'Amour et al. (2022). *Underspecification.* JMLR 23(226):1–61
- Dhiman et al. (2022). Diagn Progn Res 6:13. doi:10.1186/s41512-022-00126-w
- Pedregosa et al. (2011). scikit-learn. JMLR 12:2825–2830
- Vanschoren et al. (2014). OpenML. SIGKDD Explorations 15(2):49–60

**Honest novelty position:** *not* novel — that multiplicity exists, that it is higher on
harder problems, that variance falls with *n*, that small datasets give arbitrary predictions
as a qualitative remark. **Novel, if E3 supports it** — the first controlled measurement of
multiplicity as a function of *n* with set size held fixed, and an interventional separation
of sample-size effects from accuracy effects. The ε-ball comparability finding is already
established and may be the most durable contribution.

---

## 6. Target venue

**LINAS 2027**, *Promises and Pitfalls: AI in Human-Centred Fields*, QUB, **26 April 2027**.
**Abstract deadline 31 January 2027**, max 250 words. `linaspgconference@qub.ac.uk`.
Formats: roundtable pitch (preferred) or poster.

**It is not an ML venue** — topics are ethics, governance, law, social impact. The framing
must be human-centred:

> **Arbitrariness is not evenly distributed. It concentrates where data is scarce** — rare
> diseases, minority subgroups, under-served regions — and the reported validation accuracy
> looks identical either way.

**Do not claim measured demographic disparity.** The datasets are public tabular benchmarks,
not patient cohorts. State the inference and its limit in the same breath.

---

## 7. First thing to do in a new session

1. Read `E3_DESIGN.md`.
2. Ask him the three questions in §3.4 if he has not answered them.
3. Ask him for the four humanizer GitHub links (§1.5).
4. Only then write the pre-registration commit, then code E3.

**Do not** start a new research direction, rewrite the manuscript, or run anything before he
approves the step.
