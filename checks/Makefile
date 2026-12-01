# Makefile -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# Runs the reproducibility checks of the paper's claims (README.md): 'make' runs them all and writes REPORT.md,
# 'make quick' the quick ones, 'make G2' (or any id) one of them; 'make clean' removes the helpers, the cache of
# their outputs and the logs (checks/build), not REPORT.md.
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
#   make             all the checks -> REPORT.md (about 40 minutes on a 4-core workstation the first time, 30 once cached)
#   make quick       the checks marked quick
#   make G1 ... T6   one check (its row of REPORT.md is updated)
#   make list        the checks and their claims
#   make clean       rm -rf build
#
# Variables: PYTHON (>= 3.6, standard library only), REBAR_THREADS (OpenMP threads of the binaries, default 2),
# REBAR_JOBS (Python worker processes, default 2), REBAR_MPMATH_PYTHON (an interpreter with mpmath, for I1).

PYTHON ?= python3
ALLIDS  = G1 G2 G3 G4 G5 G6 G7 G8 I1 I2 I3 I4 I5 I6 N1 N2 N3 N4 N5 N6 N7 N8 S1 S2 S3 S4 S5 S6 S7 T1 T2 T3 T4 T5 T6 T7 T8 T9 T10 L1 L2 L3 L4 L5 L6 L7 L8 L9 L10 L11 L12 L13 L14 L15 L16 L17 L18 L19 L20 L21 L22 L23 L24 L25 L26 L27 L28 L29 L30 L31 L32 L33 L34 L35 L36 L37
# the checks that this copy of the tree holds
IDS     = $(foreach i,$(ALLIDS),$(if $(wildcard $(i)_*.py),$(i)))

all:
	$(PYTHON) -I run.py

quick:
	$(PYTHON) -I run.py --quick

list:
	@$(PYTHON) -I run.py --list

$(IDS):
	$(PYTHON) -I run.py $@

clean:
	rm -rf build

.PHONY: all quick list clean $(IDS)
