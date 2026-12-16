# Makefile -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# The d = 3 numerics of d_1 (the expansion around the instanton to two loops): the
# instanton in ball arithmetic, the integrals of the two-loop expansion around it in four gauges, an
# independent second code, the exact identities. See README.md.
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
#   make                   the programs, in bin/: integrals, independent, mprmethod (g++ only) and,
#                          if FLINT is found, instanton_arb
#   make quick             integrals quick -> build/quick.json, compared with ../data/integrals-d3.json
#                          (about 20 seconds)
#   make data              the full recomputation: instanton_arb (if FLINT is found), independent and
#                          integrals full -> ../data/integrals-d3.json.new, compared with the stored
#                          file (about 8 minutes on two cores)
#   make check-identities  the exact identities and the checks of the machinery (integrals identities,
#                          about 15 seconds)
#   make clean             remove bin/ and build/
#
# Variables (command line or environment):
#   FLINT_PREFIX   where FLINT 3 (with GMP and MPFR) is installed: $(FLINT_PREFIX)/include and
#                  $(FLINT_PREFIX)/lib; empty (default): the system's include and library directories
#   THREADS        threads of integrals and independent (default 2)
#   CXX, CXXFLAGS  the compiler and its flags (default g++, -O2 -Wall)
#   PYTHON         the interpreter of compare.py (>= 3.6, standard library only; default python3)

SHELL := /bin/bash
CXX ?= g++
CXXFLAGS ?= -O2 -Wall
PYTHON ?= python3
PY = $(PYTHON) -I
THREADS ?= 2
FLINT_PREFIX ?=
, := ,
FLINT_INC = $(if $(FLINT_PREFIX),-I$(FLINT_PREFIX)/include,)
FLINT_LIB = $(if $(FLINT_PREFIX),-L$(FLINT_PREFIX)/lib -Wl$(,)-rpath$(,)$(FLINT_PREFIX)/lib,) -lflint \
  -lmpfr -lgmp -lpthread -lm
HAVE_FLINT := $(shell echo 'int main() { arb_t x; arb_init(x); arb_clear(x); }' | $(CXX) -x c++ \
  -include flint/arb.h $(FLINT_INC) - -o /dev/null $(FLINT_LIB) 2> /dev/null && echo yes)
DATA = ../data
B = build
PROGS = bin/integrals bin/independent bin/mprmethod $(if $(HAVE_FLINT),bin/instanton_arb,)

all: $(PROGS)
ifneq ($(HAVE_FLINT),yes)
	@echo "FLINT not found (FLINT_PREFIX = '$(FLINT_PREFIX)'): bin/instanton_arb not built"
endif

bin/integrals: integrals.cpp inst.cpp inst.hpp
	@mkdir -p bin
	$(CXX) -std=c++17 $(CXXFLAGS) -o $@ integrals.cpp inst.cpp -lpthread

bin/independent: independent.cpp inst.cpp inst.hpp
	@mkdir -p bin
	$(CXX) -std=c++17 $(CXXFLAGS) -o $@ independent.cpp inst.cpp -lpthread

bin/mprmethod: mprmethod.cpp inst.cpp inst.hpp
	@mkdir -p bin
	$(CXX) -std=c++17 $(CXXFLAGS) -o $@ mprmethod.cpp inst.cpp -lpthread

bin/instanton_arb: instanton_arb.cpp
	@mkdir -p bin
	$(CXX) -std=c++17 $(CXXFLAGS) $(FLINT_INC) -o $@ instanton_arb.cpp $(FLINT_LIB)

quick: bin/integrals
	@mkdir -p $(B)
	bin/integrals quick -t $(THREADS) -o $(B)/quick.json
	$(PY) compare.py $(B)/quick.json $(DATA)/integrals-d3.json

data: $(PROGS)
	@mkdir -p $(B)
	$(if $(HAVE_FLINT),bin/instanton_arb --json > $(B)/constants.json,@echo "FLINT not found: the \
	  constants are those of the double-precision instanton")
	bin/independent -t $(THREADS) -o $(B)/independent.json
	bin/integrals full -t $(THREADS) $(if $(HAVE_FLINT),-c $(B)/constants.json,) -i \
	  $(B)/independent.json -o $(DATA)/integrals-d3.json.new
	$(PY) compare.py $(DATA)/integrals-d3.json.new $(DATA)/integrals-d3.json

check-identities: bin/integrals
	@mkdir -p $(B)
	bin/integrals identities -o $(B)/identities.json

clean:
	rm -rf bin $(B)

.PHONY: all quick data check-identities clean
