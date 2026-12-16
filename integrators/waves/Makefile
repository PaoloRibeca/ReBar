# Makefile -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# Builds the deterministic integrator in partial waves of the multi-point integrals of the expansion around the
# instanton: rebar-integrate.waves-sunset (the line dressed with the sunset at coincidence, D(x) = (K R K)(x, x), and
# the triangles with a sunset, whose exact values enter the instanton ledger), rebar-integrate.waves-ring (rings of
# points joined by single lines, with radial weights and leaf tables) and rebar-integrate.waves-check (the known
# answers of its foundations).  They compile the radial kernels of ../../instanton/numerics (inst.cpp, inst.hpp: the
# same sources as the integrals of d1 to d3), and the check and the rings read the kernel table and the leaf tables
# with the headers of ../mpf/src (kern.hpp, leaf.h).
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
#   make            bin/rebar-integrate.waves-sunset, -ring, -check (a minute)
#   make info       print the configuration
#
# Variables: CXX (default g++), CXXFLAGS (default -O2 -Wall), NUM (the radial kernels; default
# ../../instanton/numerics), MPF (the sampler's directory, whose src/ holds kern.hpp and leaf.h; default ../mpf),
# RBAR_INC (the include/ of ../tropical, for leaf.h's configuration; default ../tropical/include), BIN (default bin/).
SHELL := /bin/bash
CXX      ?= g++
CXXFLAGS ?= -O2 -Wall
BIN      ?= bin
NUM      ?= ../../instanton/numerics
MPF      ?= ../mpf
RBAR_INC ?= ../tropical/include
INC       = -Isrc -I$(NUM) -I$(MPF)/src -I$(RBAR_INC)
COMMON    = src/pw.hpp src/jobs.hpp $(NUM)/inst.cpp $(NUM)/inst.hpp
PROGS     = $(BIN)/rebar-integrate.waves-sunset $(BIN)/rebar-integrate.waves-ring $(BIN)/rebar-integrate.waves-check

.PHONY: all info clean
all: $(PROGS)

$(BIN)/rebar-integrate.waves-sunset: src/sunset.cpp $(COMMON)
	@mkdir -p $(BIN)
	$(CXX) -std=c++17 $(CXXFLAGS) $(INC) -o $@ src/sunset.cpp $(NUM)/inst.cpp -lpthread

$(BIN)/rebar-integrate.waves-ring: src/ring.cpp src/leafbin.hpp $(MPF)/src/leaf.h $(COMMON)
	@mkdir -p $(BIN)
	$(CXX) -std=c++17 $(CXXFLAGS) $(INC) -o $@ src/ring.cpp $(NUM)/inst.cpp -lpthread

$(BIN)/rebar-integrate.waves-check: src/check.cpp $(MPF)/src/kern.hpp $(COMMON)
	@mkdir -p $(BIN)
	$(CXX) -std=c++17 $(CXXFLAGS) $(INC) -o $@ src/check.cpp $(NUM)/inst.cpp -lquadmath -lpthread

info:
	@echo "CXX $(CXX) ($$($(CXX) -dumpversion 2> /dev/null)); CXXFLAGS $(CXXFLAGS); NUM $(NUM); MPF $(MPF);" \
	  "RBAR_INC $(RBAR_INC); BIN $(BIN)"

clean:
	rm -f $(PROGS)
	-rmdir $(BIN) 2> /dev/null
