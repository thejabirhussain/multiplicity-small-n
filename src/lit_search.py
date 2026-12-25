"""Run the literature search described in lit/PROTOCOL.md and record every hit.

Everything here is deterministic given the APIs' contents on the run date, so a
reader can repeat it and compare counts. Nothing is screened here: this script
only collects, and writes lit/hits.csv. Screening happens in lit/screened.csv,
by hand, with the quotation that decided each call.

    python src/lit_search.py            # full run, writes lit/hits.csv
    python src/lit_search.py --counts   # query counts only, no file written
"""
from __future__ import annotations

import csv
import re
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LIT = ROOT / "lit"
UA = {"User-Agent": "literature-search-script/1.0"}

# --- S1 -----------------------------------------------------------------------
# arXiv's `all:` field covers title, abstract and comments, not full text.
ARXIV_QUERIES = {
    "Q1":  'all:"Rashomon set"',
    "Q2":  'all:"predictive multiplicity"',
    "Q3":  'all:"model multiplicity"',
    "Q4":  'all:"set of good models"',
    "Q5":  'all:"Rashomon effect" AND all:"multiplicity"',
    "Q6":  'all:"Rashomon" AND all:"ambiguity"',
    "Q7":  'all:"Rashomon" AND all:"sample size"',
    "Q8":  'all:"multiplicity" AND all:"training set size"',
    "Q9":  'all:"Rashomon capacity"',
    "Q10": 'all:"epsilon-Rashomon"',
    "Q11": 'all:"near-optimal models" AND all:"disagreement"',
    "Q12": 'all:"underspecification" AND all:"multiplicity"',
    "Q13": 'all:"equally good models"',
    "Q14": 'all:"Rashomon" AND all:"model selection"',
}

# --- S2 -----------------------------------------------------------------------
ANCHORS = {
    "marx2020":            "arXiv:1909.06677",
    "hsu2022":             "arXiv:2206.01295",
    "watsondaniels2025":   "arXiv:2402.07745",
}

# --- S3 -----------------------------------------------------------------------
OPENREVIEW_TERMS = ["predictive multiplicity", "Rashomon set"]


def fetch(url: str, tries: int = 4, pause: float = 4.0) -> bytes | None:
    """GET with linear backoff. Returns None rather than raising, so one dead
    endpoint cannot lose the hits already collected from the others."""
    for attempt in range(tries):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=40) as r:
                return r.read()
        except Exception as exc:                       # noqa: BLE001
            print(f"    retry {attempt + 1}/{tries}: {exc}", file=sys.stderr)
            time.sleep(pause * (attempt + 1))
    return None


def arxiv(query: str, cap: int = 400) -> list[dict]:
    """Page through one arXiv query. arXiv asks for 3 s between calls."""
    ns = {"a": "http://www.w3.org/2005/Atom",
          "o": "http://a9.com/-/spec/opensearch/1.1/"}
    out, start, total = [], 0, None
    while start < cap:
        url = ("https://export.arxiv.org/api/query?"
               + urllib.parse.urlencode({"search_query": query, "start": start,
                                         "max_results": 100,
                                         "sortBy": "submittedDate",
                                         "sortOrder": "descending"}))
        raw = fetch(url)
        if raw is None:
            break
        root = ET.fromstring(raw)
        if total is None:
            total = int(root.findtext("o:totalResults", default="0", namespaces=ns))
        entries = root.findall("a:entry", ns)
        if not entries:
            break
        for e in entries:
            aid = (e.findtext("a:id", default="", namespaces=ns)
                   .rsplit("/", 1)[-1].split("v")[0])
            out.append({
                "source": "arXiv",
                "id": aid,
                "title": " ".join(e.findtext("a:title", default="", namespaces=ns).split()),
                "year": e.findtext("a:published", default="", namespaces=ns)[:4],
                "abstract": " ".join(e.findtext("a:summary", default="", namespaces=ns).split()),
                "url": f"https://arxiv.org/abs/{aid}",
            })
        start += len(entries)
        if total is not None and start >= total:
            break
        time.sleep(3)
    return out, (total if total is not None else len(out))


def citations(anchor_id: str, cap: int = 600) -> list[dict]:
    """Every paper Semantic Scholar records as citing the anchor."""
    out, offset = [], 0
    while offset < cap:
        url = (f"https://api.semanticscholar.org/graph/v1/paper/{anchor_id}/citations"
               f"?fields=title,year,abstract,externalIds&limit=100&offset={offset}")
        raw = fetch(url, tries=6, pause=8.0)
        if raw is None:
            break
        import json
        payload = json.loads(raw)
        data = payload.get("data", [])
        if not data:
            break
        for item in data:
            p = item.get("citingPaper") or {}
            ext = p.get("externalIds") or {}
            aid = ext.get("ArXiv", "")
            out.append({
                "source": f"cites:{anchor_id}",
                "id": aid or (ext.get("DOI") or p.get("paperId", "")),
                "title": " ".join((p.get("title") or "").split()),
                "year": str(p.get("year") or ""),
                "abstract": " ".join((p.get("abstract") or "").split()),
                "url": f"https://arxiv.org/abs/{aid}" if aid else "",
            })
        offset += len(data)
        if "next" not in payload:
            break
        time.sleep(3)
    return out


def openreview(term: str) -> list[dict]:
    url = ("https://api2.openreview.net/notes/search?"
           + urllib.parse.urlencode({"term": term, "limit": 200,
                                     "content": "all", "source": "forum"}))
    raw = fetch(url, tries=3)
    if raw is None:
        return []
    import json
    out = []
    for n in json.loads(raw).get("notes", []):
        c = n.get("content", {})
        def val(k):
            v = c.get(k)
            return (v or {}).get("value", "") if isinstance(v, dict) else (v or "")
        out.append({
            "source": "openreview",
            "id": n.get("id", ""),
            "title": " ".join(str(val("title")).split()),
            "year": str(n.get("cdate", ""))[:4],
            "abstract": " ".join(str(val("abstract")).split()),
            "url": f"https://openreview.net/forum?id={n.get('forum', '')}",
        })
    return out


def norm(title: str) -> str:
    return re.sub(r"[^a-z0-9]", "", title.lower())


def main() -> None:
    counts_only = "--counts" in sys.argv
    rows, counts = [], {}

    print("S1  arXiv")
    for qid, q in ARXIV_QUERIES.items():
        got, total = arxiv(q)
        counts[qid] = total
        print(f"  {qid:4s} {total:5d} hits   {q}")
        rows.extend(got)
        time.sleep(3)

    print("S2  forward citations")
    for name, aid in ANCHORS.items():
        got = citations(aid)
        counts[f"cites:{name}"] = len(got)
        print(f"  {name:20s} {len(got):5d} citing papers")
        rows.extend(got)
        time.sleep(3)

    print("S3  OpenReview")
    for term in OPENREVIEW_TERMS:
        got = openreview(term)
        counts[f"openreview:{term}"] = len(got)
        print(f"  {term:28s} {len(got):5d} notes")
        rows.extend(got)
        time.sleep(2)

    # Stage 0: deduplicate by id, then by normalised title.
    seen_id, seen_title, unique = set(), set(), []
    for r in rows:
        key = r["id"] or norm(r["title"])
        if not r["title"] or key in seen_id or norm(r["title"]) in seen_title:
            continue
        seen_id.add(key)
        seen_title.add(norm(r["title"]))
        unique.append(r)

    print(f"\n{len(rows)} hits, {len(unique)} unique after deduplication")
    if counts_only:
        return

    LIT.mkdir(exist_ok=True)
    with open(LIT / "hits.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["source", "id", "title", "year",
                                           "url", "abstract"])
        w.writeheader()
        w.writerows(unique)
    with open(LIT / "counts.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["run_date", date.today().isoformat()])
        w.writerow(["query", "hits"])
        for k, v in counts.items():
            w.writerow([k, v])
    print(f"wrote {LIT / 'hits.csv'} and {LIT / 'counts.csv'}")


if __name__ == "__main__":
    main()
