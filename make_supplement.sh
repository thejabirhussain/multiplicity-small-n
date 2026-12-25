#!/bin/bash
# Build the anonymised supplementary archive for a double-blind submission.
#
# TMLR allows up to 100 MB of supplementary material and requires it to be
# anonymised as strictly as the PDF. This script therefore does three things the
# repository itself must not do: it leaves out the git history, which carries the
# author's name and address in every commit; it replaces README.md with a version
# that has no author block; and it refuses to produce an archive at all if any
# identifying string survives the copy.
#
#   ./make_supplement.sh        writes build/supplementary.zip
set -euo pipefail
cd "$(dirname "$0")"

OUT="build/supplementary.zip"

# Stage outside the repository. This directory lives in iCloud Drive, and
# copying 150 MB of results into it makes the sync daemon upload every byte of
# a temporary file we are about to delete, which stalls reads in this folder for
# the better part of an hour. TMPDIR is not synced.
WORK="$(mktemp -d "${TMPDIR:-/tmp}/supp.XXXXXX")"
trap 'rm -rf "$WORK"' EXIT
rm -f "$OUT"

# Code, pre-registration, manifests, results and the literature search.
# Not .git (author identity), not data/ (re-fetched from OpenML by the manifest),
# not .venv, not build/.
cp -R src lit results "$WORK"/
cp PREREG*.md "$WORK"/ 2>/dev/null || true
cp build.sh requirements.txt "$WORK"/ 2>/dev/null || true
find "$WORK" -name '__pycache__' -prune -exec rm -rf {} + 2>/dev/null || true
find "$WORK" -name '.DS_Store' -delete 2>/dev/null || true

# An anonymous README in place of the real one.
cat > "$WORK/README.md" <<'EOF'
# Supplementary material

Anonymised for double-blind review. The author block, the repository URL and the
git history are removed; everything needed to reproduce the paper is here.

    python -m venv .venv && .venv/bin/pip install -r requirements.txt
    PYTHONPATH=src .venv/bin/python src/verify_core.py     # 146 checks against the tables
    PYTHONPATH=src .venv/bin/python src/analyse_decomposition.py
    PYTHONPATH=src .venv/bin/python src/analyse_rules.py
    PYTHONPATH=src .venv/bin/python src/analyse_intervals.py

`results/` holds the panel, the interventional sweep and the selection-rule
comparison as CSV. The 32 datasets are not included; `results/panel_manifest.csv`
pins each one by OpenML data_id with a SHA-256 checksum over the cleaned design
matrix, and `src/panel.py` fetches exactly those.

`lit/` holds the literature search: the protocol fixed before the searches ran,
the raw hits, the screening decisions, and the quotation that settled each one.
`src/lit_search.py` repeats the search.
EOF

# Refuse to ship if anything identifying survived. The pattern names only this
# author's own identifiers: lit/hits.csv quotes other people's abstracts, which
# contain their repository URLs, and those are not a leak.
PATTERN='jabir|hussain|shaik|qub\.ac\.uk|queen.s university|belfast|thejabirhussain'
if grep -rniE "$PATTERN" "$WORK" >/dev/null 2>&1; then
  echo "REFUSING TO BUILD: identifying strings found in the archive:" >&2
  grep -rniE "$PATTERN" "$WORK" | head -20 >&2
  exit 1
fi

ABS_OUT="$(pwd)/$OUT"
mkdir -p "$(dirname "$ABS_OUT")"
( cd "$WORK" && zip -qr "$ABS_OUT" . )
SIZE=$(du -m "$OUT" | cut -f1)
echo "wrote $OUT (${SIZE} MB)"
[ "$SIZE" -le 100 ] || { echo "OVER the 100 MB limit" >&2; exit 1; }
echo "anonymity check passed; no identifying string in the archive"
