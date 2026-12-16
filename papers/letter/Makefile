# papers/letter/Makefile -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# The Letter.  Its numbers (generated/values.tex), the rows of its tables (generated/tableone.tex, tabletwo.tex)
# and its second figure (generated/ratiosfig.tex) are written by ../../instanton/letter.py (make -C ../../instanton
# letter) and checked by ../../checks/L38_letter.py; the first figure (figures/contractions.mp) is drawn with the
# FeynCAD macros of ../feyncad in the styles of the rules file ../../theories/instanton-ON.json (glyphs.mp: that of
# ../large-order/figures where that directory is part of the tree, else written into build/ by
# ../../theories/drawgraph.py --styles).
#
#   make            main.pdf (the figures first)
#   make clean      the files of the build
export TEXINPUTS := ../tex//:$(TEXINPUTS)
export BSTINPUTS := ../tex//:$(BSTINPUTS)

GENERATED := generated/values.tex generated/tableone.tex generated/tabletwo.tex
FIGURES   := figures/contractions.pdf figures/ratios.pdf

.PHONY: default clean

default: main.pdf

main.pdf: main.tex references.bib $(GENERATED) $(FIGURES)
	pdflatex -interaction=nonstopmode -halt-on-error main.tex > /dev/null
	bibtex main > /dev/null
	pdflatex -interaction=nonstopmode -halt-on-error main.tex > /dev/null
	pdflatex -interaction=nonstopmode -halt-on-error main.tex > /dev/null

# the styles of the graphs, glyphs.mp: the large-order paper's, or, where it is not part of the tree, written here
ifneq ($(wildcard ../large-order/figures/glyphs.mp),)
GLYPHS := ../large-order/figures
else
GLYPHS := build
build/glyphs.mp: ../../theories/drawgraph.py ../../theories/instanton-ON.json ../../theories/rules.py
	mkdir -p build && python3 -I -B ../../theories/drawgraph.py --styles --rules ../../theories/instanton-ON.json --out $@
endif

figures/contractions.pdf: figures/contractions.mp ../feyncad/FeynCAD.mp $(GLYPHS)/glyphs.mp
	cd figures && MPINPUTS=.:../../feyncad:../$(GLYPHS): mpost -tex=latex -interaction=nonstopmode \
	  -halt-on-error contractions.mp > /dev/null && epstopdf contractions-1.eps --outfile=contractions.pdf

figures/ratios.pdf: generated/ratiosfig.tex
	cd figures && pdflatex -interaction=nonstopmode -halt-on-error -jobname=ratios ../generated/ratiosfig.tex > /dev/null

clean:
	rm -f main.aux main.bbl main.blg main.log main.out mainNotes.bib figures/*.aux figures/*.log \
	  figures/*.eps figures/*.mpx figures/mpxerr.* figures/*.mps
	rm -rf build
