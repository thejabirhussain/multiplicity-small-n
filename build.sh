#!/bin/bash
# Build both PDFs from the single main.tex source.
#
#   build/tmlr-submission.pdf   anonymised, TMLR LaTeX style, no repository
#                               URL and no author-identifying declarations.
#                               This is the file uploaded to OpenReview.
#
#   build/preprint.pdf          same paper with the author block, the
#                               repository URL and the declarations.
#                               This is the file deposited on Zenodo.
#
# The only difference between them is the tmlr package option, which the
# script rewrites in a temporary copy; main.tex itself is never modified.
set -euo pipefail
cd "$(dirname "$0")"

mkdir -p build
rm -rf build/.work && mkdir -p build/.work

# Regenerate the figures and the appendix tables from the raw results, so the
# PDFs can never drift from the data they report.
if [ -d .venv ]; then
  source .venv/bin/activate
  PYTHONPATH=src python src/figures.py
  PYTHONPATH=src python src/make_appendix.py
  # Refuse to build a PDF whose tables disagree with the result files.
  PYTHONPATH=src python src/verify_core.py
fi

build () {
  local option="$1" out="$2"
  sed "s|^\\\\usepackage{tmlr}$|\\\\usepackage${option}{tmlr}|" main.tex \
      > build/.work/main.tex
  cp -R tmlr.sty fancyhdr.sty figures tables build/.work/
  tectonic -X compile build/.work/main.tex --outdir build/.work >/dev/null 2>&1
  cp build/.work/main.pdf "build/${out}"
  echo "wrote build/${out}"
}

build ""            tmlr-submission.pdf
build "[preprint]"  preprint.pdf

# build/ is gitignored, so keep a tracked copy of the named version at the
# repository root for anyone browsing the repo.
cp build/preprint.pdf main.pdf

rm -rf build/.work
