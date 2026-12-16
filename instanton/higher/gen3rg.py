#!/usr/bin/env python3
# gen3rg.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# The Jacobian of gen3.py in the Gaussian rotation gauge for d <= 1, to any order: the full coset factor |v|^(N-2) v_N
# det(A/eps + B - c M c^T), with the c-v cross terms that gen3.py's d = 0 form lacks; used by the d = 1 check in two
# of its four gauges.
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
"""gen3rg.py -- the ln|det J| vertices of gen3.py extended to the GAUSSIAN ROTATION
GAUGE WITH TRANSLATIONS (d <= 1), as gen.py has it to order 4, here to any order.

gen3.py generates ln|det J| in the delta rotation gauge (v_a = int Phi xi_a = 0) and, for d = 0 only, adds the
v-terms ((N-2)/2) ln(1 + s/(1+w)^2) without the c-v cross terms; the gauges 2 and 3 of the d = 1 check (eval2_d1.cpp:
delta-gaussian1, gaussian2-gaussian2) are Gaussian rotation gauges and need the whole Faddeev-Popov factor (as in gen.py):
  kappa^(N-1) |v|^(N-2) v_N det(A/eps + B - c M c^T),  M_ab = (v_N^2 delta_ab + v_a v_b)/(v_N |v|^2),
  v_N = I2/eps + q,  |v|^2 = v_N^2 + v.v,
i.e. with w = eps q/I2, s = eps^2 v.v/I2^2:
  ln|det J| - ln[(A/eps)^d (I2/eps)^(N-1)] = (N-1) ln(1+w) + ((N-2)/2) ln(1 + s/(1+w)^2) + ln det(1 + Mt),
  Mt = eps B/A - (eps^2/(A I2)) f(w,s) C - (eps^4/(A I2^3)) g(w,s) D,
  C_mn = c_m.c_n, D_mn = (c_m.v)(c_n.v), f = (1+w)/((1+w)^2 + s), g = 1/((1+w)((1+w)^2 + s)).
At s = 0, D -> absent this is gen3's delta-gauge Jacobian; to order 4 it is gen.py's jacobian() (J2_vv, J3_qvv, J4_qqvv,
J4_vvvv, J4_cvcv, J4_vvcc); without c, B it is gen3.rotgauss_terms.  The v-terms vanish identically in the delta
rotation gauge (L_T Phi = 0), so the term list holds in all four gauges.
"""
import itertools
import sys
from fractions import Fraction as Fr

sys.dont_write_bytecode = True
import gen3 as G3  # noqa: E402
from gen3 import atom, functional, local  # noqa: E402,F401
from poly import Poly, N, iA, iI2  # noqa: E402


def _binom(n, k):
    r = Fr(1)
    for i in range(k):
        r = r * (n - i) / (i + 1)
    return r


def _canon_word(w):
    n = len(w)
    c = []
    for r in range(n):
        x = w[r:] + w[:r]
        c.append(x)
        c.append(x[::-1])
    return min(c)


def jacobian_terms_rg(maxorder):
    """[(name, order, coeff Poly, atoms)] of ln|det J| - ln[(A/eps)^d (I2/eps)^(N-1)], Gaussian rotation gauge with
    translations (exact in d <= 1; the delta rotation gauge is v = 0)"""
    # entries of Mt: (order, coeff, qpow, spow, letter)
    M = [(1, iA, 0, 0, "B")]
    for k in range(0, maxorder):
        for j in range(0, maxorder):
            o = 2 + 2 * k + j
            if o <= maxorder:
                cf = -iA * iI2 * Fr((-1) ** k) * iI2 ** (2 * k) * Fr((-1) ** j) * _binom(2 * k + j, j) * iI2 ** j
                M.append((o, cf, j, k, "C"))
            o = 4 + 2 * k + j
            if o <= maxorder:
                cf = -iA * iI2 ** 3 * Fr((-1) ** k) * iI2 ** (2 * k) * Fr((-1) ** j) * _binom(2 * k + 2 + j, j) * iI2 ** j
                M.append((o, cf, j, k, "D"))
    acc = {}                                            # (order, qpow, spow, canonical word) -> coeff
    for kk in range(1, maxorder + 1):
        pref = Fr((-1) ** (kk + 1), kk)
        for seq in itertools.product(M, repeat=kk):
            o = sum(s[0] for s in seq)
            if o > maxorder:
                continue
            coef = Poly(pref)
            for s in seq:
                coef = coef * s[1]
            qp = sum(s[2] for s in seq)
            sp = sum(s[3] for s in seq)
            w = _canon_word(tuple(s[4] for s in seq))
            key = (o, qp, sp, w)
            acc[key] = acc.get(key, Poly(0)) + coef
    for k in range(1, maxorder + 1):                    # (N-1) ln(1 + w)
        key = (k, k, 0, ())
        acc[key] = acc.get(key, Poly(0)) + (N - 1) * Fr((-1) ** (k + 1), k) * iI2 ** k
    for name, o, coef, atoms in G3.rotgauss_terms(maxorder):   # ((N-2)/2) ln(1 + s/(1+w)^2)
        qp = sum(1 for a in atoms if a[1] == "e")
        sp = sum(1 for a in atoms if a[1] == "x") // 2
        key = (o, qp, sp, ())
        acc[key] = acc.get(key, Poly(0)) + coef
    out = []
    for (o, qp, sp, w), coef in sorted(acc.items()):
        if coef.iszero():
            continue
        atoms = [atom("q")] * qp
        for i in range(sp):
            atoms += [atom("v", "s%d" % i), atom("v", "s%d" % i)]
        n = len(w)
        idx = ["m%d" % i for i in range(n)]
        for j, L in enumerate(w):
            a, b = idx[j], idx[(j + 1) % n]
            if L == "B":
                atoms.append(atom("B", a, b))
            elif L == "C":
                atoms.append(atom("c", a, "a%d" % j))
                atoms.append(atom("c", b, "a%d" % j))
            else:
                atoms += [atom("c", a, "a%d" % j), atom("v", "a%d" % j), atom("c", b, "b%d" % j),
                          atom("v", "b%d" % j)]
        name = "J%d_%s%s%s" % (o, "".join(w), "q%d" % qp if qp else "", "s%d" % sp if sp else "")
        out.append((name, o, coef, atoms))
    return out


def vertices_rg(maxorder=6):
    """gen3's vertices with the Jacobian of jacobian_terms_rg"""
    V = [v for v in G3.vertices(maxorder, False) if not v.name.startswith("J")]
    V += [functional(n, o, k, a) for n, o, k, a in jacobian_terms_rg(maxorder)]
    return [v for v in V if v.order <= maxorder]


if __name__ == "__main__":
    mo = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    for n, o, k, a in jacobian_terms_rg(mo):
        print("%-22s %d  %s" % (n, o, k))
