# Makefile -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# The compiled programs of the transformation layer: bin/rebar-temper.forests, a rule of the kind sum in the
# decoration form (the renormalization of phi4-renormalization.json) applied to a list of graphs, its parts, its
# configurations of the dots and its forests; bin/rebar-temper.graphs, a rule of the kind choose in the materialized
# form (phi4-bubbles.json) applied to a list, the graphs with the matches of a strategy replaced by new lines. Both
# read their rules as data (src/temper.h) with the JSON reader, the exact arithmetic and the canonical form of
# ../theories/src.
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
#   make             bin/rebar-temper.forests and bin/rebar-temper.graphs
#   make check       check I6 (against check I5's reference, the integrator and the zero-dimensional test), through
#                    ../checks/run.py
#   make clean       rm -rf bin
#
# Variables: CXX (C++17), PYTHON (>= 3.6, standard library only).

PYTHON  ?= python3
CXX     ?= g++
CXXFLAGS = -O3 -std=c++17 -Wall -Wextra
BINS     = bin/rebar-temper.forests bin/rebar-temper.graphs
COMMON   = src/temper.cpp ../theories/src/json.cpp ../theories/src/exact.cpp
HDR      = src/temper.h ../theories/src/json.h ../theories/src/exact.h

all: $(BINS)

bin/rebar-temper.forests: src/forests_main.cpp $(COMMON) $(HDR)
	@mkdir -p bin
	$(CXX) $(CXXFLAGS) -o $@ src/forests_main.cpp $(COMMON)

bin/rebar-temper.graphs: src/graphs_main.cpp $(COMMON) ../theories/src/canon.cpp $(HDR) ../theories/src/canon.h
	@mkdir -p bin
	$(CXX) $(CXXFLAGS) -o $@ src/graphs_main.cpp $(COMMON) ../theories/src/canon.cpp

check: $(BINS)
	$(PYTHON) -I ../checks/run.py I6

clean:
	rm -rf bin

.PHONY: all check clean
