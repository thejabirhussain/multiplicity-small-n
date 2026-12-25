# Search protocol

Written before the searches were run, and not amended afterwards. The searches
themselves are in `src/lit_search.py`; the raw hits are in `lit/hits.csv`, the
screening decisions in `lit/screened.csv`.

## Question

Does any prior work do one of the following?

- **D1 — measure degeneracy.** Report how often an empirical Rashomon set, as
  that work constructs it, contains one model or none.
- **D2 — treat it as a threat to validity.** Describe a degenerate set as a
  source of bias in a multiplicity measurement, rather than as bookkeeping to be
  handled and moved past.
- **D3 — vary training-set size.** Measure predictive multiplicity as a function
  of the number of training examples, at any scale.
- **D4 — compare selection rules.** Compare a tolerance-based rule against a
  fixed-size rule on identical model fits.

A paper meeting any of D1–D4 bears on our claims. A paper meeting D2 or D4 would
substantially reduce the novelty of Section 6; one meeting D1 or D3 would require
us to position against it.

## Sources

| Id | Source | What it covers | Why |
|---|---|---|---|
| S1 | arXiv API, `export.arxiv.org/api/query` | title, abstract, comments | Scriptable and dated, so the query is reproducible by anyone |
| S2 | Semantic Scholar Graph API, forward citations | every indexed paper citing an anchor | Catches work that does not use our search terms |
| S3 | OpenReview API | ICLR, NeurIPS and TMLR submissions | Venue of record for this literature, including rejected work |

Anchors for S2, chosen as the three papers that define the measures we use:
Marx, Calmon and Ustun 2020 (predictive multiplicity; ambiguity and
discrepancy); Hsu and Calmon 2022 (Rashomon capacity); Watson-Daniels, Calmon,
D'Amour, Long, Parkes and Ustun (predictive churn with the set of good models).

**Not searched, and why.** Google Scholar has no API that permits reproducible
automated querying, so a count from it could not be repeated by a reader; it
indexes full text, which arXiv's API does not, and that is a real gap recorded
in the limitations. We searched no subscription databases. The search is
therefore of the open machine-learning literature, which is where this
literature lives, and not of medicine or statistics journals that do not deposit
preprints.

## Queries

Recorded verbatim in `src/lit_search.py`. Phrase queries are quoted so that
`"Rashomon set"` does not match `Rashomon` and `set` separately.

## Screening

- **Stage 0 — deduplicate** by arXiv id, then by normalised title.
- **Stage 1 — title and abstract.** Include if the work constructs a set of
  near-optimal or equally-performing models and reports any measure over that
  set. Exclude theory with no empirical set, work outside machine learning, and
  work using "Rashomon" only as a metaphor for disagreement among people.
- **Stage 2 — full text** of everything surviving stage 1, searched for the
  strings that would indicate D1–D4: `singleton`, `empty set`, `at least two`,
  `at least one`, `minimum size`, `fewer than`, `|R| > 1`, `training set size`,
  `sample size`, `number of samples`, `top-k`, `top k`. A hit is then read in
  context by a human, because every one of these strings has innocent uses.
- **Stage 3 — code the outcome** D1–D4 for each paper that reaches it, with the
  quotation that decided the coding.

## What would change our conclusions

If any paper codes D2 or D4, Section 6's contribution is no longer novel and the
paper must be repositioned as a replication or an extension. If any codes D1, the
sentence "none reports how often the requirement binds" must be withdrawn. If any
codes D3 below n = 500, the gap claimed in Section 2 must be narrowed.

We commit to reporting this outcome whichever way it falls.
