#!/usr/bin/env python3
# gen4.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# The vertices and the quantities of the expansion around the O(N) instanton to relative order t^4 (five loops),
# for the Wick-contraction generator: gen3.py extended (the check of the generation from the topologies,
# ../topological/topogen.py --tmax 4).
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
"""gen4.py -- gen3.py extended to relative order t^4 (five loops around the instanton).

Same conventions and term format as gen.py / gen3.py, whose generate() and canon() are used unchanged.  New:
  vertices     up to eps^8: L7 = -c4 eps^7 int Phi eta, C4a/C4b = -(c4/2) eps^8 rho, the constant +c5 I2/2 at t^4
               (from -(1/2) dm2 phi.phi with dm2 = c1 g + c2 g^2 + c3 g^3 + c4 g^4 + c5 g^5, g = -t,
               phi = (Phi/eps + eta) n + xi: -(1/2) dm2 Phi^2/eps^2, -dm2 Phi eta/eps, -(1/2) dm2 rho);
               ln|det J| to order 8 from the same closed form as gen3 (delta rotation gauge, any d), enumerated
               recursively over compositions of the order instead of itertools.product (same result);
  quantities   X to eps^8 (X4), T, S to eps^7 (T7, S7), K00, KTT, Q, QT to eps^6 (F2_3, F2T_3, Q2_3, Q2T_3),
               K000, K0TT to eps^5 (K3_2, K3T_2), K0000, K00TT, KTTTT to eps^4 (K4_1, K4T_1, K4TT_1).
  (<(Psi.Psi)^2> is quartic in the fluctuations, so no five- or six-point cumulant enters w4 at any order.)
"""
import sys
import time
from fractions import Fraction as Fr

sys.dont_write_bytecode = True
import gen3 as G3  # noqa: E402
from gen import local, atom, functional  # noqa: E402
from poly import Poly, N, c1, c2, c3, c4, c5, iA, iI2  # noqa: E402,F401

generate = G3.generate
canon = G3.canon
_canon_word = G3._canon_word
rotgauss_terms = G3.rotgauss_terms

QUANTITIES = {
    "X": ((), (2, 4, 6, 8), ()),
    "T": (("Se",), (1, 3, 5, 7), ()),
    "S": (("Sx2",), (1, 3, 5, 7), ()),
    "K00": (("Se", "Se"), (0, 2, 4, 6), ()),
    "KTT": (("Sx", "Sx"), (0, 2, 4, 6), ()),
    "Q": (("Se", "Se"), (0, 2, 4, 6), ((0, 1),)),
    "QT": (("Sx", "Sx"), (0, 2, 4, 6), ((0, 1),)),
    "K000": (("Se", "Se", "Se"), (1, 3, 5), ()),
    "K0TT": (("Se", "Sx", "Sx"), (1, 3, 5), ()),
    "K0000": (("Se", "Se", "Se", "Se"), (2, 4), ()),
    "K00TT": (("Se", "Se", "Sx", "Sx"), (2, 4), ()),
    "KTTTT": (("Sx", "Sx", "Sx", "Sx"), (2, 4), ()),
}

PIECES = dict(G3.PIECES)
PIECES.update({("X", 8): "X4", ("T", 7): "T7", ("S", 7): "S7", ("K00", 6): "F2_3", ("KTT", 6): "F2T_3",
               ("Q", 6): "Q2_3", ("QT", 6): "Q2T_3", ("K000", 5): "K3_2", ("K0TT", 5): "K3T_2",
               ("K0000", 4): "K4_1", ("K00TT", 4): "K4T_1", ("KTTTT", 4): "K4TT_1"})


def jacobian_terms(maxorder):
    """as gen3.jacobian_terms, enumerated over the sequences of M entries with total order <= maxorder"""
    M = [(1, iA, 0, ("B",))]
    for j in range(0, maxorder):
        if 2 + j <= maxorder:
            M.append((2 + j, -iA * iI2 * iI2 ** j * (-1) ** j, j, ("C",)))
    acc = {}

    def rec(seq, o):
        if seq:
            k = len(seq)
            coef = Poly(Fr((-1) ** (k + 1), k))
            for s in seq:
                coef = coef * s[1]
            qp = sum(s[2] for s in seq)
            w = _canon_word(tuple(x for s in seq for x in s[3]))
            key = (o, qp, w)
            acc[key] = acc.get(key, Poly(0)) + coef
        for m in M:
            if o + m[0] <= maxorder:
                rec(seq + [m], o + m[0])
    rec([], 0)
    for k in range(1, maxorder + 1):
        key = (k, k, ())
        acc[key] = acc.get(key, Poly(0)) + (N - 1) * Fr((-1) ** (k + 1), k) * iI2 ** k
    out = []
    for (o, qp, w), coef in sorted(acc.items()):
        if coef.iszero():
            continue
        atoms = [atom("q")] * qp
        n = len(w)
        idx = ["m%d" % i for i in range(n)]
        for j, L in enumerate(w):
            a, b = idx[j], idx[(j + 1) % n]
            if L == "B":
                atoms.append(atom("B", a, b))
            else:
                atoms.append(atom("c", a, "a%d" % j))
                atoms.append(atom("c", b, "a%d" % j))
        name = "J%d_%s%s" % (o, "".join(w), "q%d" % qp if qp else "")
        out.append((name, o, coef, atoms))
    return out


def vertices(maxorder=8, rotgauss=False):
    P = [("Phi",)]
    V = [local("V3a", 1, 1, P, "eee"),
         local("V3b", 1, 1, P, ["e", ("x", "a"), ("x", "a")]),
         local("V4a", 2, Fr(1, 4), [], "eeee", ti=True),
         local("V4b", 2, Fr(1, 2), [], ["e", "e", ("x", "a"), ("x", "a")], ti=True),
         local("V4c", 2, Fr(1, 4), [], [("x", "a"), ("x", "a"), ("x", "b"), ("x", "b")], ti=True),
         local("C1a", 2, c1 * Fr(1, 2), [], "ee", ti=True),
         local("C1b", 2, c1 * Fr(1, 2), [], [("x", "a"), ("x", "a")], ti=True),
         local("C2a", 4, -c2 * Fr(1, 2), [], "ee", ti=True),
         local("C2b", 4, -c2 * Fr(1, 2), [], [("x", "a"), ("x", "a")], ti=True),
         local("C3a", 6, c3 * Fr(1, 2), [], "ee", ti=True),
         local("C3b", 6, c3 * Fr(1, 2), [], [("x", "a"), ("x", "a")], ti=True),
         local("C4a", 8, -c4 * Fr(1, 2), [], "ee", ti=True),
         local("C4b", 8, -c4 * Fr(1, 2), [], [("x", "a"), ("x", "a")], ti=True),
         local("L1", 1, c1, P, "e"),
         local("L3", 3, -c2, P, "e"),
         local("L5", 5, c3, P, "e"),
         local("L7", 7, -c4, P, "e")]
    V += [functional(n, o, k, a) for n, o, k, a in jacobian_terms(maxorder)]
    if rotgauss:
        V += [functional(n, o, k, a) for n, o, k, a in rotgauss_terms(maxorder)]
    return [v for v in V if v.order <= maxorder]


def constants():
    from poly import I2
    return {2: -c2 * I2 * Fr(1, 2), 4: c3 * I2 * Fr(1, 2), 6: -c4 * I2 * Fr(1, 2), 8: c5 * I2 * Fr(1, 2)}


if __name__ == "__main__":
    t0 = time.time()
    for o in range(1, 9):
        js = [x for x in jacobian_terms(8) if x[1] == o]
        print("Jacobian order %d: %d monomials" % (o, len(js)))
    print("%.1f s" % (time.time() - t0))
