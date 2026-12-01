#!/usr/bin/env python3
# G6_rules.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# Check G6: the conventions of the phi^4 rules file (theories/phi4-zm.json) give the symmetry factors of the lists, by
# Wick contraction and by the automorphisms of the neutral identifier.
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
"""G6 -- the phi^4 rules file against the lists: the symmetry factors by two routes.

Claim (theories/phi4-zm.json, "symmetry_factor"; theories/notes/phi4-zm.tex, "The rules file against the
lists"): with the quartic vertex of the rules file (four legs, factor 1/4!), 1/V! for V vertices and E
distinguishable one-leg sources (the convention "labelled-sources"), the coefficient of a graph in the Wick expansion
is S_G = E!/|Aut G|, the third column of the integrator's lists (integrators/tropical/data/lists/gamma<E>_L<L>.txt), with |Aut
G| counted on half-lines; and the neutral identifier of a graph (theories/identifier.py: the legs as
vertices of colour ext) converts to and from its Nickel index.

Inputs: theories/phi4-zm.json, theories/rules.py; the lists of integrators/tropical/data/lists through eight loops that carry the
weight (gamma4_L1..5, L8; gamma2_L2..5, L8; gamma2_L1..5_with_selfloops; the six- and seven-loop files are those of
Phi4tools, whose third column is another quantity, and are skipped); graphs/tools/phi4rules.py, gaugraph.py;
theories/identifier.py.
What runs (graphs/tools/phi4rules.py check 8):
  (a) by contraction: for (V, E) = (2, 4), (3, 4), (1, 2), (2, 2), (3, 2) every pairing of the 4 V + E half-lines,
      grouped by the isomorphism class of the graph it forms, counted and multiplied by (1/4!)^V / V! with the factor
      read from the rules file; the graphs of the lists of those orders must have the lists' weights (two million
      pairings at V = 3, E = 4);
  (b) by automorphisms: E!/|Aut G| of every graph of those lists, |Aut G| the vertex automorphisms found by the
      canonical search of the identifier times m! per m parallel lines and 2^m m! per m self-loops; and Nickel index
      -> identifier -> Nickel index the identity.
PASS: every weight of (a) and (b) equal to the list's as an exact fraction, every conversion the identity.
"""
import os
import re
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

CLAIM = ("the conventions of the phi^4 rules file (the quartic vertex with its factor 1/4!, labelled sources) give the "
         "symmetry factors E!/|Aut G| of the lists, by Wick contraction (V <= 3) and by the automorphisms of the "
         "neutral identifier (every list through eight loops that carries the weight)")
QUICK = False


def main():
    st, so, se = C.python(os.path.join(C.ROOT, "graphs", "tools", "phi4rules.py"), "check", "8", timeout=7200)
    for line in so.splitlines():
        print("  " + line)
    wick = len(re.findall(r"^Wick contraction.*: yes$", so, re.M))
    aut = len(re.findall(r"^E!/\|Aut G\| through the identifier.*all equal$", so, re.M))
    m = re.search(r"^(\d+) graphs in all: every weight reproduced$", so, re.M)
    ok = st == 0 and wick == 5 and bool(m)
    if st and se:
        print(se[-800:])
    C.verdict("G6", ok, "Wick contraction with the vertex of the rules file: %d of 5 orders with the lists' weights; "
              "E!/|Aut G| through the identifier: %d lists, %s graphs, %s" % (
                  wick, aut, m.group(1) if m else "?", "all equal, every Nickel index recovered" if ok else "DIFFERENCES"))


if __name__ == "__main__":
    main()
