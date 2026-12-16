#!/usr/bin/env python3
# multipoint.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# The O(t^3) integrals whose skeleton has three points or more, with the values of the instanton constants used for
# their coefficients (a library and a report).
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
"""multipoint.py -- the O(t^3) integrals whose skeleton has >= 3 points (rule V of classify3: those that the quadrature of
eval_d3.cpp cannot reduce to one or two points) and those that stay >= 3-point under rule G; their coefficients in the pieces at N = 0..4 (d = 3
instanton constants, MPR's counterterm with c1, c2 set to 0: after the H = L - G0 regrouping the c1/c2 terms
become H-terms of the same size), and the error budget per integral for sigma(X3) = 1e-4.
usage: multipoint.py terms3-red.json [OUT.txt]"""
import collections
import math
import sys
sys.dont_write_bytecode = True
import classify3 as CL
import gen3 as G3
from termio import load_terms

D3 = {"A": 18.8972513025462, "I2": 18.8972513025462, "I4": 4 * 18.8972513025462, "I1": 31.691521838323485,
      "I3": 31.691521838323485, "J1": 203.71244300828775, "H3": 13.563311978346826, "d": 3.0, "sr": 0.0,
      "c1": 0.0, "c2": 0.0, "c3": 0.0, "c4": 0.0}


def val(poly, N):
    v = dict(D3)
    v["N"] = float(N)
    tot = 0.0
    unknown = set()
    for m, c in poly.t.items():
        x = float(c)
        for s, e in m:
            if s not in v:
                unknown.add(s)
                continue
            x *= v[s] ** e
        tot += x
    return tot, unknown


def main(argv):
    red = load_terms(argv[0])["terms"]
    rows = collections.defaultdict(lambda: collections.defaultdict(float))   # integral -> piece -> coef(N=4)
    rowsN = collections.defaultdict(lambda: collections.defaultdict(lambda: [0.0] * 5))
    unk = set()
    for q, byo in red.items():
        for o, ts in byo.items():
            pc = G3.PIECES[(q, o)]
            if pc not in CL.NEW:
                continue
            for t in ts:
                if not t.key[0]:
                    continue
                k = (t.key, t.subG0)
                for N in range(5):
                    v, u = val(t.coeff, N)
                    unk |= u
                    rowsN[k][pc][N] += v
    L = []
    if unk:
        L.append("(symbols set to 1 in the coefficient estimates: %s)" % sorted(unk))
    for rule in ("coreV", "coreG"):
        sel = {}
        for k in rowsN:
            a = CL.analyse(k[0])
            if a[rule][0] >= 3:
                sel[k] = a
        L.append("== rule %s: %d integrals with a >= 3-point skeleton" % (rule[-1], len(sel)))
        byk = collections.defaultdict(list)
        for k, a in sel.items():
            byk[a[rule][0]].append(k)
        for kpts in sorted(byk):
            ks = byk[kpts]
            pcs = collections.Counter()
            for k in ks:
                for pc in rowsN[k]:
                    pcs[pc] += 1
            # coefficient sizes in X3 and T5 at N = 1 and N = 4
            for pc in ("X3", "T5", "S5", "F2_2", "Q2_2"):
                cs1 = [abs(rowsN[k][pc][1]) for k in ks if pc in rowsN[k]]
                cs4 = [abs(rowsN[k][pc][4]) for k in ks if pc in rowsN[k]]
                if not cs4:
                    continue
                L.append("   k=%d (%2d-D) %-5s n=%4d  |c| at N=4: median %.3g max %.3g rms %.3g  sum|c| %.3g  (N=1: sum|c| %.3g)" % (
                    kpts, 3 * kpts - 3, pc, len(cs4), sorted(cs4)[len(cs4) // 2], max(cs4),
                    math.sqrt(sum(c * c for c in cs4) / len(cs4)), sum(cs4), sum(cs1)))
        # error budget for X3 at N = 4: equal sigma_i such that sqrt(sum c_i^2 sigma^2) = 1e-4
        for pc in ("X3", "T5"):
            c2 = sum(rowsN[k][pc][4] ** 2 for k in sel if pc in rowsN[k])
            if c2:
                L.append("   %s, N=4: sqrt(sum c_i^2) = %.3g -> sigma per integral %.2g for sigma(%s) = 1e-4" % (
                    pc, math.sqrt(c2), 1e-4 / math.sqrt(c2), pc))
    # rule G multipoint list in detail
    L.append("== rule G cores (>= 3 points), detail: points of the integral, lines (L/LT), loops, coefficient in "
             "X3/T5/S5 at N = 0..4")
    for k in sorted(rowsN, key=lambda k: (CL.analyse(k[0])["coreG"], str(k))):
        a = CL.analyse(k[0])
        if a["coreG"][0] < 3:
            continue
        desc, edges, r2, chains = k[0]
        lines = collections.Counter(t for i, j, t in edges)
        cstr = "; ".join("%s %s" % (pc, " ".join("%.3g" % x for x in v)) for pc, v in sorted(rowsN[k].items()))
        L.append("   core %-36s n=%d L=%d LT=%d loops=%d subG0=%d  %s" % (
            str(a["coreG"][:2]), a["n"], lines["L"], lines["LT"], a["loops"], int(k[1]), cstr))
    text = "\n".join(L) + "\n"
    sys.stdout.write(text)
    if len(argv) > 1:
        open(argv[1], "w").write(text)


if __name__ == "__main__":
    main(sys.argv[1:])
