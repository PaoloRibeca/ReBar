# Makefile -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# The exact series against which the expansion around the instanton is checked: the d = 0 O(N) model, the
# d = 1 O(N) anharmonic oscillator with a constant source (rational arithmetic, FLINT), the extraction of
# the large-order corrections, the ground-state energy by logarithmic perturbation theory, and the d = 1
# instanton integrals in four gauges. See README.md.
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
#   make             the programs, in bin/ (integrals_d1 needs only g++; the others need FLINT >= 3)
#   make quick       every program in its quick mode, compared exactly with the stored outputs in
#                    ../data (20 s)
#   make data        recompute every stored output from scratch into build/data, write the readable
#                    summaries to generated/ and install in ../data what differs (make -j2 data: about
#                    1 h 15 min on two cores, see README.md)
#   make clean       remove bin/ and build/
#
# Variables (command line or environment):
#   FLINT_PREFIX     where FLINT 3 (with GMP and MPFR) is installed: $(FLINT_PREFIX)/include and
#                    $(FLINT_PREFIX)/lib; empty (default): the system's include and library directories
#   CXX, CXXFLAGS    the compiler and its flags (default g++, -O2)
#   PYTHON           the interpreter (>= 3.6, standard library only; default python3)
#   OMP_NUM_THREADS  threads of on_series (default 2)

SHELL := /bin/bash
CXX ?= g++
CXXFLAGS ?= -O2
PYTHON ?= python3
PY = $(PYTHON) -I
FLINT_PREFIX ?=
export OMP_NUM_THREADS ?= 2
FLINT_INC = $(if $(FLINT_PREFIX),-I$(FLINT_PREFIX)/include,)
FLINT_LIB = $(if $(FLINT_PREFIX),-L$(FLINT_PREFIX)/lib -Wl$(,)-rpath$(,)$(FLINT_PREFIX)/lib,) -lflint -lmpfr -lgmp \
  -lpthread -lm
, := ,
DATA = ../data
B = build
FLINT_PROGS = bin/on_series bin/n1_series bin/extract bin/lpt
PROGS = $(FLINT_PROGS) bin/integrals_d1

all: $(PROGS)

bin/on_series: on_series.cpp series.h
	@mkdir -p bin
	$(CXX) $(CXXFLAGS) -std=c++17 -fopenmp $(FLINT_INC) -o $@ $< $(FLINT_LIB)

bin/n1_series bin/extract bin/lpt: bin/%: %.cpp series.h
	@mkdir -p bin
	$(CXX) $(CXXFLAGS) -std=c++17 $(FLINT_INC) -o $@ $< $(FLINT_LIB)

bin/integrals_d1: integrals_d1.cpp
	@mkdir -p bin
	$(CXX) $(CXXFLAGS) -std=c++17 -o $@ $<

flint: $(FLINT_PROGS)

# Quick modes: 40 orders of d = 0 and of the d = 1 series, 150 of the ground-state energy, the d = 1 integrals
# with the coarser rule only.
quick: $(PROGS)
	@mkdir -p $(B)/quick
	$(PY) d0.py --K 40 --json $(B)/quick/d0.json --compare $(DATA)/exact-d0-K100.json
	for n in 0 1 2 3 4; do bin/on_series $$n 40 $(B)/quick/on$$n > $(B)/quick/on$$n.log || exit 1; \
	  $(PY) compare.py series $(B)/quick/on$$n.json $(DATA)/exact-d1-N$$n-K250.json.xz || exit 1; done
	bin/n1_series 40 $(B)/quick/n1 > $(B)/quick/n1.log
	cmp $(B)/quick/n1.json $(B)/quick/on1.json && echo "n1_series == on_series (N = 1, K = 40)"
	for n in 0 1 2 3 4; do bin/lpt $$n 150 > $(B)/quick/lpt$$n.txt || exit 1; \
	  $(PY) compare.py lpt $(B)/quick/lpt$$n.txt $(B)/quick/on$$n.exact.txt || exit 1; \
	  $(PY) compare.py lpt $(B)/quick/lpt$$n.txt $(DATA)/exact-d1-N$$n-K250.json.xz || exit 1; done
	bin/integrals_d1 --quick --json $(B)/quick/integrals-d1.json > $(B)/quick/integrals-d1.log
	$(PY) compare.py integrals $(B)/quick/integrals-d1.json $(DATA)/integrals-d1.json --tol 1e-15

# Full recomputation, into build/data: d = 0 (100 orders), d = 1 (250 orders, N = 0..4, and the N = 1
# cross-check), the extraction from the first 250, 200 and 150 orders, the ground-state energy (300
# orders) and its extraction (N = 1..4: at N = 0 it vanishes identically) and the integrals; then the
# readable summaries go to generated/ and the data files that differ to ../data (compare.py install).
# The steps are independent targets (make -j2 data runs two at a time; on_series uses OMP_NUM_THREADS
# threads of its own).
D = $(B)/data
NS = 0 1 2 3 4
NS_E0 = $(filter-out 0,$(NS))
EXTRACT_K = 250 200 150
define per_n
$(D)/on$(1).exact.txt: bin/on_series
	@mkdir -p $(D)
	bin/on_series $(1) 250 $(D)/on$(1) > $(D)/on$(1).log
$(D)/exact-d1-N$(1)-K250.json.xz: $(D)/on$(1).exact.txt
	xz -6 -c $(D)/on$(1).json > $$@
$(D)/lpt$(1).txt: bin/lpt
	@mkdir -p $(D)
	bin/lpt $(1) 300 > $$@
$(D)/lpt-extract-N$(1).txt: $(D)/lpt$(1).txt bin/extract
	bin/extract --richardson 40,60,80 $$< 300 $(1) E0 > $$@
$(foreach k,$(EXTRACT_K),$(D)/extract-N$(1)-K$(k).txt): $(D)/extract-N$(1)-K%.txt: $(D)/on$(1).exact.txt \
  bin/extract
	bin/extract $$< $$* $(1) > $$@
endef
$(foreach n,$(NS),$(eval $(call per_n,$(n))))

$(D)/exact-d0-K100.json: d0.py asymptotics.py
	@mkdir -p $(D)
	$(PY) d0.py --K 100 --json $@ > $(D)/d0.txt

$(D)/n1.json: bin/n1_series $(D)/on1.exact.txt
	bin/n1_series 250 $(D)/n1 > $(D)/n1.log
	cmp $(D)/n1.json $(D)/on1.json && cmp $(D)/n1.exact.txt $(D)/on1.exact.txt
	@echo "n1_series == on_series (N = 1, K = 250)"

$(D)/exact-d1.json: exact_d1.py asymptotics.py \
  $(foreach n,$(NS),$(foreach k,$(EXTRACT_K),$(D)/extract-N$(n)-K$(k).txt))
	$(PY) exact_d1.py --dir $(D) --json $@ > $(D)/exact-d1.txt

$(D)/integrals-d1.json: bin/integrals_d1
	@mkdir -p $(D)
	bin/integrals_d1 --json $@ > $(D)/integrals-d1.log

data: $(D)/exact-d0-K100.json $(D)/exact-d1.json $(D)/integrals-d1.json $(D)/n1.json \
  $(foreach n,$(NS),$(D)/exact-d1-N$(n)-K250.json.xz) $(foreach n,$(NS_E0),$(D)/lpt-extract-N$(n).txt)
	@mkdir -p generated
	cp $(D)/d0.txt generated/d0.txt
	cp $(D)/exact-d1.txt generated/exact-d1.txt
	cat $(foreach n,$(NS_E0),$(D)/lpt-extract-N$(n).txt) > generated/groundstate.txt
	$(PY) compare.py install $(D) $(DATA)

clean:
	rm -rf bin $(B)

.PHONY: all flint quick data clean
