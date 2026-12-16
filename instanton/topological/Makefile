# Makefile -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# The topological check of the expansion around the O(N) instanton: every piece through relative O(t^3) generated
# from the bare topologies of ../../graphs (topogen.py), checked against direct Laplace expansions in zero dimensions
# (toycheck.py) and compared graph by graph with the unreduced term list of the Wick-contraction generator of
# ../higher (compare.py).  Check L14 of ../../checks runs the same chain, with the negative controls.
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
#   make check    ../../graphs/bin/topologies, build/pieces.json (topogen.py from ../../theories/instanton-ON.json,
#                 40 s), build/terms3-wick.json (the Wick generator, the check, 80 s), then toycheck.py (30 s) and compare.py (the
#                 two lists graph by graph in the neutral identifier, 5 s); exit status 0 iff both pass
#   make idcheck  the neutral identifier (identifier.py) tested on build/pieces.json, build/terms3-wick.json (the other
#                 lists of ../higher/generate.py all if they are in build/) and the phi^4 lists (idcheck.py, 1-4 min)
#   make clean    removes build/
#
# Variables: PYTHON (>= 3.6, standard library only).

PYTHON ?= python3
PY      = $(PYTHON) -I -B
TOPO    = ../../graphs/bin/topologies
HIGHER  = $(wildcard ../higher/*.py) ../../theories/identifier.py
RULES   = ../../theories/instanton-ON.json ../../theories/rules.py

all: check

$(TOPO):
	$(MAKE) -C ../../graphs bin/topologies

build/pieces.json: $(TOPO) topogen.py ../../theories/forge.py ../../theories/canon.py ../../theories/identifier.py $(RULES)
	@mkdir -p build
	$(PY) topogen.py -o $@ 2> build/topogen.log

build/terms3-wick.json: $(HIGHER)
	@mkdir -p build
	$(PY) ../higher/generate.py wick build > build/generate.log

check: build/pieces.json build/terms3-wick.json
	$(PY) toycheck.py build/pieces.json
	$(PY) compare.py build/pieces.json build/terms3-wick.json

idcheck: build/pieces.json build/terms3-wick.json
	$(PY) idcheck.py --higher build --pieces build/pieces.json

clean:
	rm -rf build

.PHONY: all check idcheck clean
