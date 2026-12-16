# Makefile -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# Builds the integrator of the radial (one-point) integrals of the expansion around the instanton,
# rebar-integrate.radial: the CPU program that integrates every leaf of a plan out, by deterministic quadrature, into
# a radial table of its neighbour (the leaf tables that ../mpf reads), and computes the integrals that reduce to one
# point whole.  The code is that of the packages that built the leaf bundle of the runs, token for token, with
# comments rewritten for the public tree (IMPORTED.sha256); the program was called leafbuild there, and the build
# makes that name a link to the present program.  It includes the kernels of the device program and the
# interpolation of the leaf tables from ../mpf/src (d3dev.h, kern.hpp, leaf.h, token for token those of the
# packages), and is compiled with -ffp-contract=off (no FMA contraction)
# and without -march=native, as the CPU package built it.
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
#   make            bin/rebar-integrate.radial (and bin/leafbuild, its name in the packages, a link to it)
#   make info       print the configuration
#
# The kernel table of every run is instanton/tropical's build/s3-h025.bin (make -C ../../instanton/tropical table;
# SHA-256 b6d86d4b...).  Variables: CXX (default g++), LEAFFLAGS (default -O2, no -march=native, as the CPU package
# built it), MPF (the sampler's directory, whose src/ holds the shared headers; default ../mpf, or . in a package
# whose src/ holds them), RBAR_INC (the include/ of ../tropical: Philox and its configuration; default the
# repository's, or include/ when it holds rbar/philox.h), BIN (default bin/).
SHELL := /bin/bash
CXX       ?= g++
LEAFFLAGS ?= -O2
BIN       ?= bin
MPF       ?= $(if $(wildcard src/kern.hpp),.,../mpf)
RBAR_INC  ?= $(if $(wildcard include/rbar/philox.h),include,../tropical/include)
FP        = -ffp-contract=off
WARN      = -Wall -Wextra -Wno-unused-parameter -Wno-unused-function
INC       = -I$(RBAR_INC) -I$(MPF)/src

.PHONY: all info clean
all: $(BIN)/rebar-integrate.radial

$(BIN)/rebar-integrate.radial: src/leafbuild.cpp $(MPF)/src/leaf.h $(MPF)/src/d3dev.h $(MPF)/src/kern.hpp \
    $(wildcard $(RBAR_INC)/rbar/*.h)
	@mkdir -p $(BIN)
	$(CXX) -std=c++17 $(LEAFFLAGS) $(FP) -fopenmp $(WARN) $(INC) -o $@ src/leafbuild.cpp
	@ln -sf $(notdir $@) $(BIN)/leafbuild

info:
	@echo "CXX $(CXX) ($$($(CXX) -dumpversion 2> /dev/null)); LEAFFLAGS $(LEAFFLAGS); MPF $(MPF);" \
	  "RBAR_INC $(RBAR_INC); BIN $(BIN)"

clean:
	rm -f $(BIN)/rebar-integrate.radial $(BIN)/leafbuild
	-rmdir $(BIN) 2> /dev/null
