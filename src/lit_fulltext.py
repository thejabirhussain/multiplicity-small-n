"""Stage 2: fetch the full text of every stage-1 paper and search it for D1-D4.

Abstracts do not mention how a Rashomon set was guarded against collapsing;
that belongs in a methods section or an appendix, which is precisely where our
question lives. This script therefore fetches the full text from arXiv's HTML
rendering and records every match with 220 characters of surrounding context, so
that a human reads the sentence rather than trusting the regex.

Papers with no HTML rendering (anything before roughly 2023, and some later
submissions) are recorded as not fetched rather than as having no match. That
distinction is the whole point: a silent failure here would manufacture the null
result we are trying to test.

    python src/lit_fulltext.py
"""
from __future__ import annotations

import csv
import re
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LIT = ROOT / "lit"
UA = {"User-Agent": "literature-search-script/1.0"}

PATTERNS = {
    "D1": [r"singleton", r"empty (Rashomon )?set", r"at least two models?",
           r"fewer than two", r"(only|exactly) one model (in|remains|is)",
           r"contains? (only )?a single model", r"minimum (set )?size",
           r"at least \d+ models", r"\|\s*R[^|]{0,12}\|\s*[>=]+\s*1",
           r"degenerate (Rashomon )?set"],
    "D3": [r"training[- ]set size", r"size of the training set",
           r"as a function of (the )?(training )?sample size",
           r"number of training (samples|examples|points)",
           r"vary(ing)? the (dataset|training) size"],
    "D4": [r"top[- ]?k (rule|selection)", r"fixed[- ]size (rule|set)",
           r"selection rule"],
}
CONTEXT = 110


def strip_html(raw: bytes) -> str:
    t = raw.decode("utf-8", "ignore")
    t = re.sub(r"(?is)<(script|style|math).*?</\1>", " ", t)
    t = re.sub(r"(?s)<[^>]+>", " ", t)
    t = re.sub(r"&[a-z]+;|&#\d+;", " ", t)
    return re.sub(r"\s+", " ", t)


def fetch_text(aid: str) -> str | None:
    for url in (f"https://arxiv.org/html/{aid}v1", f"https://arxiv.org/html/{aid}"):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=40) as r:
                if r.status != 200:
                    continue
                body = r.read()
            text = strip_html(body)
            # arXiv serves a short placeholder when no HTML rendering exists.
            if len(text) > 6000:
                return text
        except Exception:                                  # noqa: BLE001
            continue
    return None


def main() -> None:
    rows = list(csv.DictReader(open(LIT / "stage1.csv", encoding="utf-8")))
    rows = [r for r in rows if r["id"] and r["id"][0].isdigit() and "." in r["id"]]
    print(f"{len(rows)} stage-1 papers with an arXiv id\n")

    out, fetched, failed = [], 0, 0
    for i, r in enumerate(rows, 1):
        text = fetch_text(r["id"])
        if text is None:
            failed += 1
            out.append({**{k: r[k] for k in ("id", "title", "year", "url")},
                        "status": "no full text", "code": "", "match": "",
                        "context": ""})
            print(f"  [{i:3d}/{len(rows)}] {r['id']:12s} no HTML rendering")
            time.sleep(1)
            continue
        fetched += 1
        found = False
        for code, pats in PATTERNS.items():
            for p in pats:
                for m in re.finditer(p, text, flags=re.I):
                    a = max(0, m.start() - CONTEXT)
                    out.append({**{k: r[k] for k in ("id", "title", "year", "url")},
                                "status": "fetched", "code": code,
                                "match": m.group(0),
                                "context": text[a:m.end() + CONTEXT]})
                    found = True
                    break          # one example per pattern is enough to read
        if not found:
            out.append({**{k: r[k] for k in ("id", "title", "year", "url")},
                        "status": "fetched", "code": "none", "match": "",
                        "context": ""})
        hits = sorted({o["code"] for o in out if o["id"] == r["id"]} - {"none"})
        print(f"  [{i:3d}/{len(rows)}] {r['id']:12s} {'+'.join(hits) or '-'}")
        time.sleep(1)

    with open(LIT / "fulltext.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["id", "title", "year", "url",
                                           "status", "code", "match", "context"])
        w.writeheader()
        w.writerows(out)
    print(f"\nfull text retrieved for {fetched} of {len(rows)}; "
          f"{failed} had no HTML rendering")
    print(f"wrote {LIT / 'fulltext.csv'}")


if __name__ == "__main__":
    main()
