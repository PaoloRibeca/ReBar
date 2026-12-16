#!/usr/bin/env python3
# compose.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# From the connected pieces of gen.py (the connected correlation functions of the fluctuations around the instanton,
# order by order in t: X1, X2, T1, ..., listed in gen.py's docstring) to the relative corrections w^(1), w^(2) (the
# coefficients of t, t^2 of each discontinuity relative to its leading term) of the free energy and of Im W2, Im W4,
# Im dW2/dp^2 (a library).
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
"""compose.py -- from the connected pieces of gen.py to the relative corrections w^(1), w^(2) (a library).

The discontinuities of the zero-momentum functions of the first component, averaged over the orientation n of the
instanton (<m_0^2> = 1/N, <m_0^4> = 3/(N(N+2)), <m_0^2 |m_perp|^2> = (N-1)/(N(N+2)), <|m_perp|^4> = (N^2-1)/(N(N+2))),
are moments (not cumulants) of the instanton measure, Im ln Z(h) = Z_inst(h)/Z_pert(h):
  Im ln Z/V   ~ t^-((d+N-1)/2) e^(-A/t) exp(X1 t + X2 t^2)                         = ... [1 + f1 t + f2 t^2]
  Im W2       ~ (I1^2/N) t^-((d+N+1)/2) e^(-A/t) e^X [k1^2 + k00 + (N-1) kT]           = ... [1 + w2_1 t + w2_2 t^2]
  Im W4       ~ (3 I1^4/(N(N+2))) t^-((d+N+3)/2) e^(-A/t) e^X [k1^4 + 2 k1^2 (3 k00 + (N-1) kT)
                + 3 k00^2 + 2(N-1) k00 kT + (N^2-1) kT^2 + 4 k1 (k3 + (N-1) k3T)]       = ... [1 + w4_1 t + w4_2 t^2]
  Im dW2/dp^2 ~ -(I1 J1/(N d)) t^-((d+N+1)/2) e^(-A/t) e^X [(1 + S1 t/J1 + S3 t^2/J1) k1
                + t (Q2 + Q2_1 t + (N-1)(Q2T + Q2T_1 t))/(2 I1 J1)]                    = ... [1 + w2p_1 t + w2p_2 t^2]
with k1 = 1 + T1 t/I1 + T3 t^2/I1, k00 = t (F2 + F2_1 t)/I1^2, kT = t (F2T + F2T_1 t)/I1^2, k3 = t^2 K3/I1^3,
k3T = t^2 K3T/I1^3.  (The connected four-point function enters at relative t^3 and is not needed.)
"""
from fractions import Fraction


def _mul(a, b):
    return [a[0] * b[0], a[0] * b[1] + a[1] * b[0], a[0] * b[2] + a[1] * b[1] + a[2] * b[0]]


def _add(*xs):
    return [sum(x[i] for x in xs) for i in range(3)]


def _sc(a, s):
    return [s * x for x in a]


def _exp(x1, x2):
    return [1 + 0 * x1, x1, x2 + x1 * x1 * Fraction(1, 2)]


def _norm(W):
    """W / W[0]; W[0] = 1 exactly for Poly inputs"""
    if hasattr(W[0], "t"):
        assert W[0] == 1
        return W
    return [x / W[0] for x in W]


def compose(N, q, I1, J1=None):
    """q: the connected pieces {X1, X2, T1, T3, F2, F2_1, F2T, F2T_1, K3, K3T, [S1, S3, Q2, Q2_1, Q2T, Q2T_1]}
    (numbers); returns {'f': [1, f1, f2], 'w2': [...], 'w4': [...], ['w2p': [...]]}"""
    z = 0 * q["X1"]
    E = _exp(q["X1"], q["X2"])
    k1 = [1 + z, q["T1"] / I1, q["T3"] / I1]
    k00 = [z, q["F2"] / I1 ** 2, q["F2_1"] / I1 ** 2]
    kT = [z, q["F2T"] / I1 ** 2, q["F2T_1"] / I1 ** 2]
    k3 = [z, z, q["K3"] / I1 ** 3]
    k3T = [z, z, q["K3T"] / I1 ** 3]
    W2 = _mul(E, _add(_mul(k1, k1), k00, _sc(kT, N - 1)))
    k12 = _mul(k1, k1)
    W4 = _add(_mul(k12, k12), _sc(_mul(k12, _add(_sc(k00, 3), _sc(kT, N - 1))), 2),
              _sc(_mul(k00, k00), 3), _sc(_mul(k00, kT), 2 * (N - 1)), _sc(_mul(kT, kT), N * N - 1),
              _sc(_mul(k1, _add(k3, _sc(k3T, N - 1))), 4))
    W4 = _mul(E, W4)
    out = {"f": E, "w2": _norm(W2), "w4": _norm(W4)}
    if J1 is not None and "S1" in q:
        s = [1 + z, q["S1"] / J1, q["S3"] / J1]
        qq = [z, (q["Q2"] + (N - 1) * q["Q2T"]) / (2 * I1 * J1), (q["Q2_1"] + (N - 1) * q["Q2T_1"]) / (2 * I1 * J1)]
        W2p = _mul(E, _add(_mul(s, k1), qq))
        out["w2p"] = _norm(W2p)
    return out


# the names of the pieces: quantity of gen.QUANTITIES and order in eps -> piece
PIECES = {("X", 2): "X1", ("X", 4): "X2", ("T", 1): "T1", ("T", 3): "T3", ("S", 1): "S1", ("S", 3): "S3",
          ("K00", 0): "F2", ("K00", 2): "F2_1", ("KTT", 0): "F2T", ("KTT", 2): "F2T_1", ("Q", 0): "Q2",
          ("Q", 2): "Q2_1", ("QT", 0): "Q2T", ("QT", 2): "Q2T_1", ("K000", 1): "K3", ("K0TT", 1): "K3T"}
