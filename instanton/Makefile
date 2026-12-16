# Makefile -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# Regenerates what is derived from the stored data of instanton/data, the instanton ledger (ledger/) and the ten-loop
# coefficients (../series/generated/coefficients.json): the intermediate outputs of generated/ (the formulas in d = 0
# and d = 1, the assembly of d1 in d = 3, d2, the first computation of d3, d3 in four gauges, the fits and the
# continuations with d1 to d4), and the tables, figure bodies and numbers of the large-order paper
# (../papers/large-order/generated/*.tex) and of the Letter (../papers/letter/generated/*.tex).  'make ledger'
# assembles d3 and d4 again from the ledger; 'make numerics', 'make freeenergy' and 'make exact' recompute the stored
# data.
#
# This program was designed and developed by the author(s),
# with the assistance of the following AI tool(s):
#   2026 Claude (Anthropic).
# The final logic and implementation were reviewed and verified in
# their entirety by the author(s).
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.
#
#   make             generated/zerodim.{json,txt} and the files of 'make higher' (about a minute); where
#                    ../papers/large-order is part of the tree, also the rest of generated/, the generated files
#                    of that paper and the copy of its figure of beta for the ten-loop paper
#                    (../papers/ten-loop/generated/largeorderfig.tex); 'make paper' stops otherwise
#   make letter      ../papers/letter/generated/*.tex, the numbers, tables and second figure of the Letter (letter.py,
#                    from generated/ and the inputs of paper.py; a few seconds)
#   make higher      d2, the first computation of d3, d3 in four gauges and the continuations with d1 to d4:
#                    generated/d2-d3, d3-d3, d3-gauges, refit-d3 (part of 'make')
#   make d1-third    generated/d3-d1.{json,txt}: the O(t^3) expansion against the exact d = 1 series (3 minutes)
#   make terms       generated/higher/: the term lists of the O(t^3) expansion regenerated (4 minutes)
#   make check       the checks of this component that use no compiled code (L4, L7, L8, L11, L12, L18; two
#                    minutes)
#   make ledger      data/d4-d3.json and data/d3-leaf-d3.json assembled again from the instanton ledger (ledger/,
#                    tools/ledger-assemble.py; 'make ledger-d4', 'make ledger-d3' one at a time), each compared with its first assembly,
#                    frozen in data/*-reference.json (the acceptance test of check L19); generated/instanton-runs.json,
#                    the runs of the ledger compared, which paper.py reads, comes first
#   make radial      data/radial-tests.json, the tests of the radial integrals of d3 and d4 read by paper.py, computed
#                    again (tools/radial-tests.py: four assemblies on copies of the ledger; about four minutes)
#   make numerics    the d = 3 integrals (data/integrals-d3.json ...): make -C numerics data (C++17, FLINT)
#   make freeenergy  the d = 2 free energy (data/free-energy-d2.json.new, compared with the stored file):
#                    make -C freeenergy data (C++17)
#   make exact       the exact series (data/exact-*.json ...): make -C exact data (C++17, FLINT)
#   make tropical    the tropical sampler of the d = 3 four-loop integrals: make -C tropical (C++17; CUDA: make -C
#                    tropical gpu)
#   make integrators the integrators of d4 and of d3 with leaf tables: make -C ../integrators/mpf (the sampler of
#                    the multi-point factors; CUDA: make -C ../integrators/mpf gpu) and make -C ../integrators/radial
#                    (the radial integrals and the leaf tables)
#
# Variables: PYTHON (>= 3.6, standard library only); FLINT_PREFIX is passed on to numerics/ and exact/.

PYTHON ?= python3
PY      = $(PYTHON) -I -B
GEN     = generated
PAPER   = ../papers/large-order/generated
PAPERFIG = ../papers/large-order/figures
TENLOOP = ../papers/ten-loop/generated
COEFFS  = ../series/generated/coefficients.json
LIB     = formula.py inputs.py
SERIES  = $(wildcard data/exact-d1-N*-K250.json.xz)

HIGHER  = higher/engine.py higher/pert.py transseries.py
LTOOLS  = tools/instanton_ledger.py tools/ledger-assemble.py tools/ledger_w1.py tools/ledger_cured.py higher/tablecorr.py
W1GEN   = $(GEN)/w1.json $(GEN)/w1s.json $(GEN)/w1-h025.json $(GEN)/w1s-h025.json
# the cured parts of the ledger (ledger/README.md, 'Cured parts'), which d3 and d4 read through assembly.cured
CURED   = $(wildcard ledger/*-rsurr*/*.tsv) $(wildcard ledger/*-rsurr*/inputs/*)

# ../papers/large-order is not part of every tree
LOPAPER := $(wildcard ../papers/large-order/main.tex)

ifneq ($(LOPAPER),)
all: $(GEN)/zerodim.json paper higher
else
all: $(GEN)/zerodim.json higher
endif

higher: $(GEN)/d2-d3.json $(GEN)/d3-d3.json $(GEN)/d3-gauges.json $(GEN)/refit-d3.json

d1-third: $(GEN)/d3-d1.json

ifneq ($(LOPAPER),)
paper: $(PAPER)/largeorderfig.tex $(PAPER)/values.tex $(PAPER)/elements.tex $(PAPERFIG)/glyphs.mp
else
paper:
	@echo "make paper: ../papers/large-order is not part of this tree" >&2
	@false
endif

$(PAPER)/elements.tex: elements.py ../theories/instanton-ON.json ../theories/rules.py ../theories/canon.py
	$(PY) elements.py

# the FeynCAD macro of every colour of the rules file, read by the hand-placed glyphs of figures/elements.mp
$(PAPERFIG)/glyphs.mp: ../theories/drawgraph.py ../theories/instanton-ON.json ../theories/rules.py
	$(PY) ../theories/drawgraph.py --styles --out $@

$(GEN)/zerodim.json: zerodim.py transseries.py $(LIB)
	@mkdir -p $(GEN)
	$(PY) zerodim.py --json $@ > $(GEN)/zerodim.txt

$(GEN)/onedim.json: onedim.py transseries.py oscillator.py $(LIB) data/integrals-d1.json data/exact-d1.json
	@mkdir -p $(GEN)
	$(PY) onedim.py --json $@ > $(GEN)/onedim.txt

$(GEN)/d1-d3.json: assemble.py $(LIB) data/integrals-d3.json data/d1-d3-reference.json $(COEFFS)
	@mkdir -p $(GEN)
	$(PY) assemble.py --json $@ > $(GEN)/d1-d3.txt

$(GEN)/fits.json: fits.py $(LIB) $(GEN)/d1-d3.json $(COEFFS) ../series/largeorder.py ../series/data/instanton-d3.json \
    data/exact-d1.json $(SERIES)
	$(PY) fits.py --json $@ > $(GEN)/fits.txt

# largeorderfig.tex stands for the two files largeorderfig.py writes: the bodies of the three figures of the paper and
# the copy of the first (beta) for the figure of the large-order ratios of the ten-loop paper, with the numbers of
# its caption
$(PAPER)/largeorderfig.tex: largeorderfig.py continuation.py higher/refit.py fits.py $(LIB) $(GEN)/fits.json \
    $(GEN)/refit-d3.json data/exact-d0-K100.json
	$(PY) largeorderfig.py --ten-loop $(TENLOOP)/largeorderfig.tex

# values.tex stands for the files paper.py writes: values.tex and the table bodies constantstable.tex,
# diagramstable.tex, dimstable.tex, d123table.tex, derivedtable.tex, combtable.tex, knowntable.tex, refittable.tex,
# freetable.tex; the figure sources ../papers/large-order/figures/{diagrams,example,reductions}.mp, drawn from the
# identifiers of their graphs by ../theories/drawgraph.py with the glyphs table of the rules file; and
# ledger/CONTRIBUTIONS.md, the table of the contributions of the ledger
$(PAPER)/values.tex: paper.py continuation.py derived.py higher/tablecorr.py $(LIB) $(GEN)/d1-d3.json $(GEN)/fits.json \
    $(GEN)/onedim.json ../series/data/instanton-d3.json ../series/largeorder.py \
    data/integrals-d3.json $(GEN)/d2-d3.json $(GEN)/d3-d3.json $(GEN)/refit-d3.json data/d2-terms-d3.json.xz \
    $(GEN)/d3-gauges.json \
    data/d3-leaf-d3.json data/d4-d3.json data/d34-leaf-runs.json data/d4-tab-run.json $(GEN)/instanton-runs.json \
    data/radial-tests.json $(W1GEN) ../integrators/radial/plans/leafplan-d3.txt $(wildcard ledger/d4/inputs/*.xz) \
    $(wildcard data/d3-gpu-*.txt.xz) $(wildcard data/d3-manifest-*.json.xz) ledger/orders.json \
    $(wildcard ledger/d3/*.tsv) $(wildcard ledger/d3/inputs/*) tools/instanton_ledger.py higher/d3.py \
    $(CURED) data/free-energy-d2.json higher/sens4.py higher/pert.py ../series/generated/coefficients.json \
    ../theories/drawgraph.py ../theories/identifier.py ../theories/instanton-ON.json ../theories/rules.py
	$(PY) paper.py

# the reduced units of d3 and d4 (the ledger's parts of kind w1): their counts, the comparison with the stored units
# on the kernel table of the runs and the change between the two kernel tables, read by paper.py (about a minute each)
$(W1GEN): $(GEN)/%.json: $(LTOOLS) ledger/orders.json $(wildcard ledger/w1*/*.tsv) $(wildcard ledger/w1*/*.xz) \
    $(wildcard ledger/w1*/inputs/*) $(wildcard ledger/d3/*.tsv) $(wildcard ledger/d4/*.tsv)
	$(PY) tools/ledger-assemble.py --part $* --json $@ --quiet

# the contributions of the instanton ledger compared, every part in one file (the d4 assembly is run for it, about two
# minutes; the d3 part needs no assembly)
$(GEN)/instanton-runs.json: $(LTOOLS) $(HIGHER) higher/sens4.py higher/compose4.py higher/d3.py higher/compose3.py \
    inputs.py $(GEN)/d2-d3.json $(GEN)/d3-d3.json data/d3-pieces3.json \
    data/d3-leaf-d3.json ledger/orders.json $(wildcard ledger/d4/*.tsv) $(wildcard ledger/d4/*.xz) \
    $(wildcard ledger/d4/inputs/*) $(wildcard ledger/d3/*.tsv) $(wildcard ledger/d3/inputs/*) $(CURED)
	$(PY) tools/ledger-assemble.py --part d4 --runs $@ --quiet
	$(PY) tools/ledger-assemble.py --part d3 --runs $@ --quiet

# data/d4-d3.json and data/d3-leaf-d3.json assembled again from the ledger (the paper reads them); their first
# assemblies stay frozen in data/d4-d3-reference.json and data/d3-leaf-d3-reference.json, the acceptance
# test of check L19 (the assembly without the products of lower-order pieces must reproduce them to 1e-12); ledger-d3
# needs the one-point integrals of d3, and comes first: d4 reads the third-order pieces from data/d3-leaf-d3.json
ledger: ledger-d3 ledger-d4

ledger-d4: $(GEN)/instanton-runs.json
	$(PY) tools/ledger-assemble.py --part d4 --json data/d4-d3.json --runs $(GEN)/instanton-runs.json \
	    --compare data/d4-d3-reference.json > $(GEN)/d4-ledger.txt

ledger-d3:
	$(PY) tools/ledger-assemble.py --part d3 --json data/d3-leaf-d3.json \
	    --compare data/d3-leaf-d3-reference.json > $(GEN)/d3-ledger.txt

# data/radial-tests.json, the tests of the radial integrals of d3 and d4 that paper.py reads, computed again from the
# stored data and the ledger (the assembly with the one-point integrals of the extended table of the propagators, on
# copies of the ledger; the paired run of the exposed MPFs; the two whole samplings of radial integrals; the order of
# the quadrature): about four minutes on one core (REBAR_JOBS=2: three); check L25 recomputes it
radial:
	$(PY) tools/radial-tests.py --json data/radial-tests.json > $(GEN)/radial-tests.txt

$(GEN)/d2-d3.json: higher/d2.py higher/compose.py higher/multipoint_d2.py higher/tablecorr.py $(HIGHER) inputs.py \
    $(COEFFS) data/integrals-d3.json data/d2-terms-d3.json.xz data/d2-integrals-d3.txt.xz \
    data/d2-multipoint-gpu-d3.txt.xz data/d3-gpu-table.txt.xz data/d2-multipoint-d3.txt data/d2-multipoint-runs-d3.txt \
    data/d2-d3-reference.json
	@mkdir -p $(GEN)
	$(PY) higher/d2.py --json $@ > $(GEN)/d2-d3.txt

$(GEN)/d3-d3.json: higher/d3.py higher/compose3.py higher/tablecorr.py $(HIGHER) inputs.py $(COEFFS) $(GEN)/d2-d3.json \
    data/d3-det.json data/d3-x3.json data/d3-pieces3.json \
    $(wildcard data/d3-manifest-*.json.xz) $(wildcard data/d3-gpu-*.txt.xz) data/d3-d3-reference.json
	$(PY) higher/d3.py --json $@ > $(GEN)/d3-d3.txt

# d3 in the four Gaussian gauges of the translations, lambda = 0, 1/4, 1/2, 1, on the samples of the ledger (the MPFs
# of degree >= 2 in lambda replayed: data/d3-gauge-replay.txt.xz; the exact parts: data/d3-gauge-exact.txt.xz; the
# reduced units from their cores in the ledger's parts of kind w1, as in the assembly, and again from the registers)
$(GEN)/d3-gauges.json: higher/gauges3.py higher/d3.py higher/d2.py higher/compose3.py higher/tablecorr.py $(HIGHER) \
    inputs.py tools/instanton_ledger.py tools/ledger_w1.py $(GEN)/d2-d3.json data/d3-leaf-d3.json data/d3-pieces3.json \
    data/d3-gauge-replay.txt.xz data/d3-gauge-exact.txt.xz ledger/orders.json $(wildcard ledger/d3/*.tsv) \
    $(wildcard ledger/d3/inputs/*) $(wildcard ledger/w1*/*.tsv) $(wildcard ledger/w1*/*.xz) $(wildcard ledger/w1*/inputs/*) \
    tools/ledger_cured.py $(CURED)
	$(PY) higher/gauges3.py --json $@ > $(GEN)/d3-gauges.txt

$(GEN)/refit-d3.json: higher/refit.py fits.py $(LIB) $(GEN)/d2-d3.json data/d3-leaf-d3.json data/d4-d3.json $(COEFFS) \
    ../series/largeorder.py ../series/data/instanton-d3.json data/exact-d1.json $(SERIES)
	$(PY) higher/refit.py --json $@ > $(GEN)/refit-d3.txt

$(GEN)/d3-d1.json: higher/d1.py higher/compose3.py $(HIGHER) oscillator.py inputs.py data/d3-pieces-d1.json.xz \
    data/d3-integrals-d1.txt.xz data/d3-targets-d1.json data/exact-d1.json
	@mkdir -p $(GEN)
	$(PY) higher/d1.py --json $@ > $(GEN)/d3-d1.txt

terms:
	$(PY) higher/generate.py all $(GEN)/higher

# The generated files of the Letter (papers/letter/generated: its numbers, the rows of its tables and its second
# figure), from the files that 'make' writes and from the cells of the large-order paper's table (its generated files,
# or the same computed by paper.py where the paper is not in the tree), so that the two papers agree (check L38); run
# it after 'make' (it reads generated/refit-d3.json and d1-d3.json)
letter:
	$(PY) letter.py

check:
	$(PYTHON) -I ../checks/L4_formulas.py
	$(PYTHON) -I ../checks/L7_assembly.py
	$(if $(wildcard ../checks/L8_paper.py),$(PYTHON) -I ../checks/L8_paper.py)
	$(PYTHON) -I ../checks/L11_d2.py
	$(PYTHON) -I ../checks/L12_d3.py
	$(PYTHON) -I ../checks/L18_table.py

numerics:
	$(MAKE) -C numerics data

freeenergy:
	$(MAKE) -C freeenergy data

exact:
	$(MAKE) -C exact data

tropical:
	$(MAKE) -C tropical

integrators:
	$(MAKE) -C ../integrators/mpf
	$(MAKE) -C ../integrators/radial

.PHONY: all paper letter higher d1-third terms check ledger ledger-d4 ledger-d3 radial numerics freeenergy exact tropical \
    integrators
