# Makefile -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# The two-loop free energy of the one-component theory in d = 1, 2 and 3, by an independent radial code: its runs
# and the assembly of the
# d = 2 value, ../data/free-energy-d2.json. See README.md.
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
#   make             the programs, in bin/: diag1, sdiag, sdiag_q, rterm, rterm2 (g++ only)
#   make data        the d = 2 runs and their assembly -> ../data/free-energy-d2.json.new, compared with the
#                    stored file (about 2.5 minutes)
#   make d1          the d = 1 runs, against the exact diagrams and 95/96 (about 15 seconds)
#   make d3          the d = 3 runs, whose A X is compared with the repository's (about a minute)
#   make quadrature  S in d = 3 with the other quadrature of sdiag_q (14 points, panels of 0.35; about a minute)
#   make testbeds    the closed-form d = 1 diagrams, the propagator of MPR's Eq. (70) and the finite-dimensional
#                    model of the Faddeev-Popov determinant, compared with expected/ (NumPy; about a minute)
#   make clean       remove bin/ and build/
#
# Variables (command line or environment):
#   CXX, CXXFLAGS  the compiler and its flags (default g++, -O2 -Wall)
#   PYTHON         the interpreter of freeenergy.py (>= 3.6, standard library only; with NumPy for the testbeds;
#                  default python3)

SHELL := /bin/bash
CXX ?= g++
CXXFLAGS ?= -O2 -Wall
PYTHON ?= python3
PY = $(PYTHON) -I
DATA = ../data
B = build
PROGS = bin/diag1 bin/sdiag bin/sdiag_q bin/rterm bin/rterm2

all: $(PROGS)

bin/%: %.cpp inst.hpp green.hpp
	@mkdir -p bin
	$(CXX) -std=c++17 $(CXXFLAGS) -o $@ $<

bin/sdiag_q: sdiag_q.cpp inst.hpp green.hpp
	@mkdir -p bin
	$(CXX) -std=c++17 $(CXXFLAGS) -DNGQ=14 -DPWQ=0.35 -o $@ $<

data: $(PROGS)
	@mkdir -p $(B)/d2
	$(PY) freeenergy.py 2 --work $(B)/d2 --json $(DATA)/free-energy-d2.json.new --compare $(DATA)/free-energy-d2.json

d1: $(PROGS)
	@mkdir -p $(B)/d1
	$(PY) freeenergy.py 1 --work $(B)/d1

d3: $(PROGS)
	@mkdir -p $(B)/d3
	$(PY) freeenergy.py 3 --work $(B)/d3

quadrature: bin/sdiag_q
	bin/sdiag_q 3 60 0.002

testbeds:
	@mkdir -p $(B)
	for t in d1_propcheck d1_diagrams fdmodel; do \
	  $(PY) $$t.py > $(B)/$$t.txt && cmp $(B)/$$t.txt expected/$$t.txt && echo "$$t: as expected" || exit 1; \
	done

clean:
	rm -rf bin $(B)

.PHONY: all data d1 d3 quadrature testbeds clean
