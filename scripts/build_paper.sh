#!/usr/bin/env bash
# Build paper/latex/main.tex, paper/build-artifacts/whitepaper.pdf and whitepaper.docx
# from the single source paper/whitepaper.md. Requires pandoc >= 3.1 and pdflatex + bibtex.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT/paper"
mkdir -p build-artifacts

# 1) Markdown -> LaTeX source (natbib citations, figures resolved from paper/latex/)
pandoc whitepaper.md --from markdown --to latex --natbib --standalone \
  --template latex/template.tex -o latex/main.tex
sed -i 's#{\.\./figures/#{../../figures/#g' latex/main.tex

# 2) LaTeX -> PDF (pdflatex, bibtex, pdflatex x2), auxiliary files kept out of the repo
TMP="$(mktemp -d)"
cp latex/main.tex latex/refs.bib "$TMP/"
mkdir -p "$TMP/../../figures" 2>/dev/null || true
( cd "$TMP" && ln -sfn "$ROOT/figures" "$TMP/figs" && sed -i 's#{\.\./\.\./figures/#{figs/#g' main.tex \
  && pdflatex -interaction=nonstopmode -halt-on-error main.tex >/dev/null \
  && bibtex main >/dev/null \
  && pdflatex -interaction=nonstopmode -halt-on-error main.tex >/dev/null \
  && pdflatex -interaction=nonstopmode -halt-on-error main.tex > pdflatex.log )
cp "$TMP/main.pdf" build-artifacts/whitepaper.pdf
grep -E "Warning.*(undefined|Citation)" "$TMP/pdflatex.log" || true
rm -rf "$TMP"

# 3) Markdown -> Word (citeproc renders the same refs.bib; figures embedded)
pandoc whitepaper.md --from markdown --to docx --citeproc --resource-path=. \
  -o build-artifacts/whitepaper.docx

echo "built: paper/latex/main.tex paper/build-artifacts/whitepaper.pdf paper/build-artifacts/whitepaper.docx"
