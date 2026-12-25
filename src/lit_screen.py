"""Stage 1 and stage 2 of the screening described in lit/PROTOCOL.md.

Stage 1 is a judgement call and is not automated. What this script does is
narrow the field for a human: it flags, from title and abstract alone, the hits
that could bear on D1-D4, and it prints the signal strings in context so that
each can be read rather than counted. The decisions themselves are recorded by
hand in lit/screened.csv, with the quotation that settled each one.

    python src/lit_screen.py
"""
from __future__ import annotations

import csv
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LIT = ROOT / "lit"

# Stage 1: does the abstract suggest an empirical set of near-optimal models?
CONSTRUCTS_A_SET = [
    r"rashomon", r"predictive multiplicity", r"model multiplicity",
    r"set of good models", r"equally[- ]good", r"equally well[- ]performing",
    r"near[- ]optimal models", r"competing models", r"underspecification",
]

# Stage 2 signals, one per decision the protocol asks about.
SIGNALS = {
    "D1 degeneracy": [r"singleton", r"\bempty set\b", r"at least two",
                      r"fewer than two", r"only one model", r"exactly one model",
                      r"\|R_?\\?epsilon\|\s*>\s*1", r"minimum (set )?size",
                      r"at least \d+ models"],
    "D3 sample size": [r"training[- ]set size", r"training set size",
                       r"sample size", r"number of (training )?samples",
                       r"dataset size", r"data size", r"as a function of n\b"],
    "D4 rule comparison": [r"top[- ]?k", r"fixed[- ]size", r"selection rule",
                           r"choice of \\?epsilon", r"tolerance"],
}

# Terms that mark a false positive for "Rashomon" used outside our sense.
METAPHOR = [r"rashomon effect.{0,40}(testimony|witness|film|narrative|perspectives of people)"]


def hits() -> list[dict]:
    with open(LIT / "hits.csv", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def any_match(patterns: list[str], text: str) -> list[str]:
    out = []
    for p in patterns:
        m = re.search(p, text, flags=re.I)
        if m:
            out.append(m.group(0))
    return out


def main() -> None:
    rows = hits()
    print(f"{len(rows)} unique hits from lit/hits.csv\n")

    stage1, excluded_metaphor = [], 0
    for r in rows:
        blob = f"{r['title']} {r['abstract']}"
        if any_match(METAPHOR, blob):
            excluded_metaphor += 1
            continue
        if any_match(CONSTRUCTS_A_SET, blob):
            stage1.append(r)

    print(f"stage 1: {len(stage1)} pass, {len(rows) - len(stage1)} excluded "
          f"({excluded_metaphor} as metaphorical use)\n")

    flagged = []
    for r in stage1:
        blob = f"{r['title']} {r['abstract']}"
        marks = {k: any_match(v, blob) for k, v in SIGNALS.items()}
        if any(marks.values()):
            flagged.append((r, marks))

    print(f"stage 2: {len(flagged)} of {len(stage1)} carry at least one signal "
          f"in title or abstract\n")
    print("These need the full text read. Signals are strings, not findings:")
    print("=" * 92)
    for r, marks in sorted(flagged, key=lambda x: -int(x[0]["year"] or 0)):
        tags = ", ".join(f"{k} [{'; '.join(v)}]" for k, v in marks.items() if v)
        print(f"\n{r['year']}  {r['title'][:84]}")
        print(f"       {r['url']}")
        print(f"       {tags}")

    with open(LIT / "stage1.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["source", "id", "title", "year",
                                           "url", "abstract"])
        w.writeheader()
        w.writerows(stage1)
    print(f"\n\nwrote {LIT / 'stage1.csv'} ({len(stage1)} rows) for full-text screening")


if __name__ == "__main__":
    main()
