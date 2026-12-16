#!/usr/bin/env python3
# generate.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# The term lists of the expansion to O(t^3), regenerated: the delta rotation gauge list (any d) from the bare
# topologies (../topological/topogen.py) and, as its check, the same list by Wick contraction (gen3.py); the Gaussian
# rotation gauge list of gen3.py for d = 0 and that of gen3rg.py for d <= 1; their reduced forms (reduce.py), the
# renormalised regrouping of the reduced delta list in d = 3 (regroup3.py) and the d = 1 integrals of the lists
# (export3.py); on request, the lists of relative O(t^4) by Wick contraction (gen4fast.py).  JSON files in a
# directory (default generated/higher).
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
"""generate.py -- regenerate the term lists of the O(t^3) expansion.

usage: generate.py WHAT [DIR]     (DIR default: generated/higher; WHAT: delta, wick, rotgauss, rg, regroup, export, all,
                                  or wick4, wick4rg, which all does not include)
  delta     DIR/terms3.json, terms3-red.json        the list of the results, delta rotation gauge (any d), and its
                                                    reduced form: generated from the bare topologies and the rules
                                                    file by ../topological/topogen.py (which writes DIR/pieces.json,
                                                    kept), renamed to the quantities of gen3.QUANTITIES
  wick      DIR/terms3-wick.json                    gen3.py, the same list by Wick contraction: the check of the
                                                    delta list (../topological/compare.py, check L14)
  wick4     DIR/terms4-wick.json                    gen4fast.py: the twelve pieces of relative O(t^4) by Wick
                                                    contraction (those of topogen.py --tmax 4 but K4ab), their
                                                    check (not in all)
  wick4rg   DIR/terms4-wick-rotgauss.json           the same with the Gaussian rotation gauge of d = 0, for the exact
                                                    check of that order in d = 0 (check L22; not in all)
  rotgauss  DIR/terms3-rotgauss.json                gen3.py with the Gaussian rotation gauge of d = 0
  rg        DIR/terms3rg.json, terms3rg-red.json    gen3rg.py, Gaussian rotation gauge with translations (d <= 1)
  regroup   DIR/regrouped3-d3.json                  regroup3.py on terms3-red.json (d = 3, MPR counterterm)
  export    DIR/specs.txt, specs-info.tsv, pieces3.json   export3.py: the d = 1 integrals of the four lists
The term lists are written by termio.py, which describes their format.
Times on one core: delta 60 s, wick 70 s, rotgauss 80 s, rg 150 s, regroup 140 s, export 60 s; memory below 200 MB
(wick4 and wick4rg: about five minutes and 250 MB each).
"""
import os
import resource
import subprocess
import sys
import time

sys.dont_write_bytecode = True
sys.setrecursionlimit(10000)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gen3 as G3  # noqa: E402
import reduce as R  # noqa: E402
from termio import dump_terms, load_terms  # noqa: E402

TOPOGEN = os.path.join(os.path.dirname(HERE), "topological", "topogen.py")
# the pieces of topogen.py in the names of gen3.QUANTITIES (beware: topogen.py's K4a and K4T are K4T and K4TT in
# gen3.PIECES, compose3.py and d3.py); K4ab (four transverse sources with two external indices) has no counterpart
# there and enters none of the functions computed here
PIECES = {"X": "X", "T": "T", "S": "S", "F2": "K00", "F2T": "KTT", "Q": "Q", "QT": "QT", "K3": "K000", "K3T": "K0TT",
          "K4": "K0000", "K4a": "K00TT", "K4T": "KTTTT"}


def topological(d):
    """The delta-gauge list from the bare topologies and the rules file: topogen.py writes DIR/pieces.json, read back
    as {piece: {order: [gen.Term]}} in the piece names and the order of gen3.QUANTITIES."""
    out = os.path.join(d, "pieces.json")
    r = subprocess.run([sys.executable, "-B", TOPOGEN, "-o", out], stderr=subprocess.PIPE, universal_newlines=True)
    if r.returncode:
        raise SystemExit("generate.py: topogen.py failed (graphs/bin/topologies built? make -C graphs): %s" % r.stderr[-2000:])
    sys.stderr.write(r.stderr)
    L = load_terms(out)
    if L["rotgauss"] is not False:
        raise SystemExit("generate.py: %s is not a delta-gauge list" % out)
    got = {PIECES[q]: byo for q, byo in L["terms"].items() if q in PIECES}
    for q, (src, ords, r2) in G3.QUANTITIES.items():
        if q not in got or sorted(got[q]) != sorted(ords):
            raise SystemExit("generate.py: piece %s of %s has orders %s, wanted %s" % (q, out, sorted(got.get(q, {})), sorted(ords)))
    return {q: {o: got[q][o] for o in G3.QUANTITIES[q][1]} for q in G3.QUANTITIES}


def generate(verts, log=True):
    res = {}
    for q in G3.QUANTITIES:
        src, ords, r2 = G3.QUANTITIES[q]
        res[q] = {}
        for o in ords:
            st = {}
            t1 = time.time()
            T = G3.generate(src, o, verts, st, r2)
            res[q][o] = list(T.values())
            if log:
                sys.stderr.write("%-6s %d: %6d terms  %5d multisets  %8d labelled graphs  %8.1f s  maxrss %d MB\n" % (
                    q, o, len(T), st.get("multisets", 0), st.get("canon", 0), time.time() - t1,
                    resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024))
    return res


def main(argv):
    what = argv[0] if argv else "all"
    d = argv[1] if len(argv) > 1 else os.path.join(os.path.dirname(HERE), "generated", "higher")
    os.makedirs(d, exist_ok=True)
    t0 = time.time()
    if what in ("delta", "all"):
        res = topological(d)
        dump_terms(os.path.join(d, "terms3.json"), res, False, "instanton/topological/topogen.py")
        dump_terms(os.path.join(d, "terms3-red.json"), R.reduce_all(res), False, "instanton/topological/topogen.py")
    if what in ("wick", "all"):
        dump_terms(os.path.join(d, "terms3-wick.json"), generate(G3.vertices(6, False)), False)
    if what == "wick4":
        import gen4fast as G4F
        G4F.main([os.path.join(d, "terms4-wick.json")])
    if what == "wick4rg":
        import gen4fast as G4F
        G4F.main([os.path.join(d, "terms4-wick-rotgauss.json"), "--rotgauss"])
    if what in ("rotgauss", "all"):
        dump_terms(os.path.join(d, "terms3-rotgauss.json"), generate(G3.vertices(6, True)), True)
    if what in ("rg", "all"):
        import gen3rg as RG
        res = generate(RG.vertices_rg(6))
        dump_terms(os.path.join(d, "terms3rg.json"), res, "d1")
        dump_terms(os.path.join(d, "terms3rg-red.json"), R.reduce_all(res), "d1")
    if what in ("regroup", "all"):
        import regroup3 as RG3
        if RG3.main([os.path.join(d, "terms3-red.json"), "--save", os.path.join(d, "regrouped3-d3.json")]):
            raise SystemExit("generate.py: regroup3.py: SOME DIVERGENT PARTS DO NOT CANCEL")
    if what in ("export", "all"):
        import export3 as EX
        sys.argv = [sys.argv[0], d]
        EX.main()
    sys.stderr.write("generate.py %s: %.0f s\n" % (what, time.time() - t0))


if __name__ == "__main__":
    main(sys.argv[1:])
