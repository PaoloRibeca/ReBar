#!/bin/bash
# arxiv.sh -- assemble the arXiv submission package of the paper and build it the way arXiv does.
#
#   bash arxiv.sh          writes arxiv/ReBar-paper.tar.gz (and arxiv/abstract.txt for the submission form)
#   ARXIV_PDFLATEX=/path/to/pdflatex bash arxiv.sh
#                          builds the package with that pdflatex too (a TeX as recent as arXiv's)
#
# arXiv compiles the sources itself with pdflatex, without bibtex and without our TEXINPUTS, so the package holds
# main.tex with sections/ and generated/, the bibliography as main.bbl (references.bib too, for readers), and the
# bundled REVTeX 4.2 files at its top level, and in anc/ the tables of the models with two couplings.  The package
# is built in a scratch directory with plain pdflatex, three passes, and must give the same text and the same number
# of pages as make's main.pdf; the abstract has every generated macro replaced by its value.  Needs bash, gawk,
# pdflatex, pdftotext, pdfinfo and an up-to-date main.pdf (make).  The output directory arxiv/ is ignored by git.
# arXiv's own TeX is newer than most installations, and a package that builds here can fail there (the longtable
# of TeX Live 2025 does not work with REVTeX 4.2, which is why ../tex/ holds an older longtable.sty): with
# ARXIV_PDFLATEX set, the package must also build with that pdflatex and give the same number of pages.  The form
# of arXiv takes an abstract of at most 1920 characters: a longer arxiv/abstract.txt is reported.
# The date of the paper is written out in the package (ARXIV_DATE, default today), where main.tex has \today.
set -eu
cd "$(dirname "$0")"
[ -f main.bbl ] && [ -f main.pdf ] || { echo "arxiv.sh: build the paper first (make)" >&2; exit 1; }
[ main.pdf -nt main.tex ] && [ main.pdf -nt references.bib ] || { echo "arxiv.sh: main.pdf is older than the sources: make first" >&2; exit 1; }
for f in sections/*.tex generated/*.tex; do [ main.pdf -nt "$f" ] || { echo "arxiv.sh: main.pdf is older than $f: make first" >&2; exit 1; }; done
out=arxiv; pkg=$out/ReBar-paper
rm -rf "$pkg" "$pkg.tar.gz"; mkdir -p "$pkg/sections" "$pkg/generated"
cp main.tex main.bbl references.bib "$pkg/"
# arXiv compiles the sources again whenever it processes the submission, so \today would print the date of that:
# the package carries the date written out, today's or the one given in ARXIV_DATE (as \today prints it)
grep -q '^\\date{\\today}$' "$pkg/main.tex" || { echo "arxiv.sh: no \\date{\\today} in main.tex" >&2; exit 1; }
gawk -v d="${ARXIV_DATE:-$(LC_ALL=C date '+%B %-d, %Y')}" '$0 == "\\date{\\today}" { print "\\date{" d "}"; next } { print }' \
  main.tex > "$pkg/main.tex"
cp sections/*.tex "$pkg/sections/"; cp generated/*.tex "$pkg/generated/"
cp ../tex/*.cls ../tex/*.rtx ../tex/*.sty ../tex/*.bst "$pkg/"
# Ancillary files (arXiv's anc/): the coefficients of the models with two couplings (cubic; O(n) x O(2), O(n) x O(3);
# U(n) x U(m) at m = 2, 3, 4, 6) with their errors, at fixed N and as polynomials in N, the per-order sums with their
# covariances, the pseudo-epsilon series of U(n) x U(m), and the resummed fixed points of the cubic model and of the
# other models (../../groups/generated, make -C ../../groups).
mkdir -p "$pkg/anc"
for g in cubic onm onm3 unum2 unum3 unum4 unum6; do
  for f in coefficients.json coefficients.txt sums.json; do cp "../../groups/generated/$g-$f" "$pkg/anc/"; done
done
cp ../../groups/generated/unum-pseudoeps.json ../../groups/generated/unum-pseudoeps.txt "$pkg/anc/"
for f in fixedpoints.json fixedpoints.txt cubic-resummation.json cubic-resummation.txt; do cp "../../groups/generated/$f" "$pkg/anc/"; done
# The abstract for the submission form: the text between \begin{abstract} and \end{abstract}, with the generated
# macros (\newcommand{\name}{value}, with or without *) replaced by their values, joined into one paragraph.
gawk '
  FNR == 1 && FILENAME ~ /generated\// { ingen = 1 } FNR == 1 && FILENAME !~ /generated\// { ingen = 0 }
  ingen {   # every \newcommand{\name}{value} (or \newcommand*) of the line, braces balanced
    line = $0
    while (match(line, /\\newcommand\*?\{\\([A-Za-z]+)\}\{/, m)) {
      rest = substr(line, RSTART + RLENGTH); depth = 1; val = ""
      for (i = 1; i <= length(rest) && depth > 0; i++) { c = substr(rest, i, 1); if (c == "{") depth++; else if (c == "}") depth--; if (depth > 0) val = val c }
      macro[m[1]] = val; line = substr(rest, i) }
    next }
  !ingen && /\\begin\{abstract\}/ { inab = 1; next }
  !ingen && /\\end\{abstract\}/ { inab = 0 }
  !ingen && inab {
    line = $0; sub(/[ \t]*%.*$/, "", line)
    macro["Rbar"] = "\\bar R"; macro["ubar"] = "\\bar u"
    out = ""
    while (match(line, /\\([A-Za-z]+)(\\ |\{\})?/, m)) {
      pre = substr(line, 1, RSTART - 1); hit = substr(line, RSTART, RLENGTH); line = substr(line, RSTART + RLENGTH)
      if (m[1] in macro) out = out pre macro[m[1]] ((m[2] == "\\ ") ? " " : ""); else out = out pre hit }
    line = out line
    text = text (text == "" ? "" : " ") line }
  END {
    gsub(/\\,/, ",", text)          # thin spaces of numbers -> thousands separators
    gsub(/---/, " -- ", text); text = gensub(/([0-9])--([0-9])/, "\\1-\\2", "g", text)
    gsub(/  +/, " ", text); print text }
' generated/*.tex sections/abstract.tex > "$out/abstract.txt"
# Build as arXiv does: plain pdflatex, three passes, no bibtex, no TEXINPUTS.
tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
cp -r "$pkg" "$tmp/build"
( cd "$tmp/build" && for i in 1 2 3; do pdflatex -interaction=batchmode main.tex > /dev/null 2>&1 || true; done )
[ -f "$tmp/build/main.pdf" ] || { echo "arxiv.sh: the package does not build; see $tmp/build/main.log" >&2; trap - EXIT; exit 1; }
if grep -q "undefined\|LaTeX Error\|Emergency stop" "$tmp/build/main.log"; then
  echo "arxiv.sh: the package builds with errors or undefined references:" >&2
  grep -n "undefined\|LaTeX Error\|Emergency stop" "$tmp/build/main.log" | head -5 >&2; trap - EXIT; exit 1
fi
pages=$(pdfinfo "$tmp/build/main.pdf" | gawk '/^Pages:/ { print $2 }')
ours=$(pdfinfo main.pdf | gawk '/^Pages:/ { print $2 }')
[ "$pages" = "$ours" ] || { echo "arxiv.sh: the package gives $pages pages, make's main.pdf $ours" >&2; exit 1; }
if ! cmp -s <(pdftotext "$tmp/build/main.pdf" - | grep -v "Dated:") <(pdftotext main.pdf - | grep -v "Dated:"); then
  echo "arxiv.sh: the text of the package's PDF differs from make's main.pdf:" >&2
  diff <(pdftotext "$tmp/build/main.pdf" -) <(pdftotext main.pdf -) | head -10 >&2; exit 1
fi
also=""
if [ -n "${ARXIV_PDFLATEX:-}" ]; then
  cp -r "$pkg" "$tmp/build2"
  ( cd "$tmp/build2" && for i in 1 2 3; do "$ARXIV_PDFLATEX" -interaction=batchmode main.tex > /dev/null 2>&1 || true; done )
  if [ ! -f "$tmp/build2/main.pdf" ] || grep -q "^! \|LaTeX Error\|Emergency stop\|undefined" "$tmp/build2/main.log"; then
    echo "arxiv.sh: the package does not build cleanly with $ARXIV_PDFLATEX; see $tmp/build2/main.log:" >&2
    grep -n "^! \|LaTeX Error\|Emergency stop" "$tmp/build2/main.log" | head -5 >&2; trap - EXIT; exit 1
  fi
  pages2=$(pdfinfo "$tmp/build2/main.pdf" | gawk '/^Pages:/ { print $2 }')
  [ "$pages2" = "$ours" ] || { echo "arxiv.sh: with $ARXIV_PDFLATEX the package gives $pages2 pages, make's main.pdf $ours" >&2; exit 1; }
  also="; builds with $ARXIV_PDFLATEX too"
fi
( cd "$out" && tar czf ReBar-paper.tar.gz ReBar-paper )
chars=$(gawk '{ n += length($0) } END { print n }' "$out/abstract.txt")
echo "arxiv.sh: $pkg.tar.gz ($(du -h "$pkg.tar.gz" | cut -f1), $pages pages, same text as main.pdf$also); abstract in $out/abstract.txt"
[ "$chars" -le 1920 ] || echo "arxiv.sh: the abstract has $chars characters, the form of arXiv takes 1920: it needs a shorter one" >&2
