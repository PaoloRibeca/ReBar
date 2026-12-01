# Makefile -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# The compiled programs of the theory layer: bin/rebar-forge.graphs, the generator of the graphs of a correlation function or of
# the pieces described as data, with their exact weights (src/forge.h, the core of forge.py in C++), with the shared
# exact arithmetic and JSON reader of src/ (also used by groups/src/strands.cpp, whose strand engine forge links for
# --group).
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
#   make             bin/rebar-forge.graphs (it calls ../graphs/bin/topologies: make -C ../graphs first)
#   make check       the check of the generator (G8: against forge.py, the integrator's lists, the class tables
#                    and, where instanton/ is present, the term list of topogen.py), through ../checks/run.py
#   make clean       rm -rf bin
#
# Variables: CXX (C++17), PYTHON (>= 3.6, standard library only).

PYTHON  ?= python3
CXX     ?= g++
CXXFLAGS = -O3 -std=c++17 -Wall -Wextra
BIN      = bin/rebar-forge.graphs
SRC      = src/forge_main.cpp src/forge.cpp src/canon.cpp src/exact.cpp src/json.cpp ../groups/src/strands.cpp
HDR      = src/forge.h src/canon.h src/exact.h src/json.h ../groups/src/strands.h

all: $(BIN)

$(BIN): $(SRC) $(HDR)
	@mkdir -p bin
	$(CXX) $(CXXFLAGS) -o $@ $(SRC)

check: $(BIN)
	$(PYTHON) -I ../checks/run.py G8

clean:
	rm -rf bin

.PHONY: all check clean
