#!/usr/bin/env python3
# compose4.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# From the connected pieces of gen3.py and gen4.py to the relative corrections w^(1) to w^(4) of the free energy and
# of Im W2, Im W4, Im dW2/dp^2 (a library): compose3.py to relative order t^4.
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
"""compose4.py -- compose3.py to relative order t^4 (X4, T7, S7, F2_3, F2T_3, Q2_3, Q2T_3, K3_2, K3T_2, K4_1, K4T_1,
K4TT_1 added; K = 5): from the connected pieces of the expansion to w^(1..4).

Moments of Psi = (I1/eps + int eta) n + sum_a (int xi_a) e_a under the normalised instanton measure, averaged over
n: W2 ~ <Psi.Psi>/N, W4 ~ 3 <(Psi.Psi)^2>/(N(N+2)), times e^X.  With U = 1 + eps int eta/I1, Y_a = eps int xi_a/I1
and their cumulants k1 = <U>, k00, k3, k4 (U), kT (Y), k3T = <U Y Y>_c, k4T = <U U Y Y>_c, k4TT = <Y_1^4>_c
(<Y_1 Y_1 Y_2 Y_2>_c = k4TT/3 by O(N-1) symmetry):
  <(Psi.Psi)^2>/(I1/eps)^4 = k1^4 + 6 k1^2 k00 + 4 k1 k3 + 3 k00^2 + k4
                             + 2(N-1)(k4T + k00 kT + 2 k1 k3T + k1^2 kT) + (N^2-1) kT^2 + (N^2-1) k4TT/3
k1 = 1 + (T1 t + T3 t^2 + T5 t^3 + T7 t^4)/I1, k00 = t (F2 + F2_1 t + F2_2 t^2 + F2_3 t^3)/I1^2, kT likewise,
k3 = t^2 (K3 + K3_1 t + K3_2 t^2)/I1^3, k3T likewise, k4 = t^3 (K4 + K4_1 t)/I1^4, k4T and k4TT likewise; dW2/dp^2 as
in compose.py with S5, S7, Q2_2, Q2_3, Q2T_2, Q2T_3 added.  The free energy is e^X, X = X1 t + X2 t^2 + X3 t^3 + X4 t^4.

The w^(4) are affine in the twelve pieces of relative order t^4 (FOURTH), with coefficients that no other piece
enters (linear()); the rest of them is made of products of pieces of lower order (X1 X3, T1 T5, X2 X2, ...), which
products() gives: the w^(4) at the pieces of FOURTH = 0, the point about which d4 is expanded in them.
"""
from fractions import Fraction

K = 5
# the pieces of relative order t^4 and those of lower order (compose3.LOWER + compose3.THIRD)
FOURTH = ("X4", "T7", "S7", "F2_3", "F2T_3", "Q2_3", "Q2T_3", "K3_2", "K3T_2", "K4_1", "K4T_1", "K4TT_1")
LOWER = ("X1", "X2", "T1", "T3", "S1", "S3", "F2", "F2_1", "F2T", "F2T_1", "Q2", "Q2_1", "Q2T", "Q2T_1", "K3", "K3T",
         "X3", "T5", "S5", "F2_2", "F2T_2", "Q2_2", "Q2T_2", "K3_1", "K3T_1", "K4", "K4T", "K4TT")


def _mul(a, b):
    return [sum(a[i] * b[m - i] for i in range(m + 1)) for m in range(K)]


def _add(*xs):
    return [sum(x[i] for x in xs) for i in range(K)]


def _sc(a, s):
    return [s * x for x in a]


def _exp(x1, x2, x3, x4):
    z = 0 * x1
    return [1 + z, x1, x2 + x1 * x1 * Fraction(1, 2), x3 + x1 * x2 + x1 ** 3 * Fraction(1, 6),
            x4 + x1 * x3 + x2 * x2 * Fraction(1, 2) + x1 * x1 * x2 * Fraction(1, 2) + x1 ** 4 * Fraction(1, 24)]


def _norm(W):
    return [x / W[0] for x in W]


def compose(N, q, I1, J1=None):
    z = 0 * q["X1"]
    E = _exp(q["X1"], q["X2"], q["X3"], q["X4"])
    k1 = [1 + z, q["T1"] / I1, q["T3"] / I1, q["T5"] / I1, q["T7"] / I1]
    k00 = [z, q["F2"] / I1 ** 2, q["F2_1"] / I1 ** 2, q["F2_2"] / I1 ** 2, q["F2_3"] / I1 ** 2]
    kT = [z, q["F2T"] / I1 ** 2, q["F2T_1"] / I1 ** 2, q["F2T_2"] / I1 ** 2, q["F2T_3"] / I1 ** 2]
    k3 = [z, z, q["K3"] / I1 ** 3, q["K3_1"] / I1 ** 3, q["K3_2"] / I1 ** 3]
    k3T = [z, z, q["K3T"] / I1 ** 3, q["K3T_1"] / I1 ** 3, q["K3T_2"] / I1 ** 3]
    k4 = [z, z, z, q["K4"] / I1 ** 4, q["K4_1"] / I1 ** 4]
    k4T = [z, z, z, q["K4T"] / I1 ** 4, q["K4T_1"] / I1 ** 4]
    k4TT = [z, z, z, q["K4TT"] / I1 ** 4, q["K4TT_1"] / I1 ** 4]
    W2 = _mul(E, _add(_mul(k1, k1), k00, _sc(kT, N - 1)))
    k12 = _mul(k1, k1)
    W4 = _add(_mul(k12, k12), _sc(_mul(k12, k00), 6), _sc(_mul(k1, k3), 4), _sc(_mul(k00, k00), 3), k4,
              _sc(_add(k4T, _mul(k00, kT), _sc(_mul(k1, k3T), 2), _mul(k12, kT)), 2 * (N - 1)),
              _sc(_mul(kT, kT), N * N - 1), _sc(k4TT, Fraction(N * N - 1, 3) if isinstance(N, int) else (N * N - 1) / 3))
    W4 = _mul(E, W4)
    out = {"f": E, "w2": _norm(W2), "w4": _norm(W4)}
    if J1 is not None and "S1" in q:
        s = [1 + z, q["S1"] / J1, q["S3"] / J1, q["S5"] / J1, q["S7"] / J1]
        qq = [z] + [(q[a] + (N - 1) * q[b]) / (2 * I1 * J1) for a, b in
                    (("Q2", "Q2T"), ("Q2_1", "Q2T_1"), ("Q2_2", "Q2T_2"), ("Q2_3", "Q2T_3"))]
        out["w2p"] = _norm(_mul(E, _add(_mul(s, k1), qq)))
    return out


def products(N, q, I1, J1=None):
    """compose() with the pieces of FOURTH at zero: {f, w2, w4, [w2p]: [1, w^(1), ..., w^(4)]}, whose w^(4) are the
    products of the pieces of lower order alone (the pieces of FOURTH in q are ignored)"""
    z = dict(q)
    for k in FOURTH:
        z[k] = 0 * q["X1"]
    return compose(N, z, I1, J1)


def linear(N, I1, J1=None, zero=0):
    """the derivatives of the w^(4) with respect to the pieces of FOURTH, {f, w2, w4, [w2p]: {piece: dw^(4)/dpiece}}:
    the same whatever the pieces of lower order, here computed with all of them at zero (of the type of zero)"""
    z = {k: zero for k in LOWER + FOURTH}
    o0 = compose(N, z, I1, J1)
    out = {f: {} for f in o0}
    for k in FOURTH:
        q = dict(z)
        q[k] = zero + 1
        o = compose(N, q, I1, J1)
        for f in o0:
            out[f][k] = o[f][4] - o0[f][4]
    return out
