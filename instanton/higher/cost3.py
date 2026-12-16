#!/usr/bin/env python3
# cost3.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# The coefficients of every O(t^3) piece in d3 of beta, eta_phi2 and eta (paper scheme, N = 0..4), from the
# composition and the sensitivities of the engine (a library).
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
"""cost3.py -- d = 3: per piece of relative order t^3, its coefficient in d3 of each function, the derivative of d3
with respect to the pieces of relative order t^3,
  d3(beta)     = A^3 w4^(3) + ...,  w4^(3) = X3 + 4 T5/I1 + 2 (3 F2_2 + (N-1) F2T_2)/I1^2 + 4 (K3_1 + (N-1) K3T_1)/I1^3
                                  + (K4 + 2(N-1) K4T + (N^2-1) K4TT/3)/I1^4 + (products of lower-order pieces)
  d3(eta_phi2) = A^3 w2^(3) + ...,  w2^(3) = X3 + 2 T5/I1 + (F2_2 + (N-1) F2T_2)/I1^2 + ...
  d3(eta)      = gp w2p^(3) + g2 w2^(3) + ...,  w2p^(3) = X3 + T5/I1 + S5/J1 + (Q2_2 + (N-1) Q2T_2)/(2 I1 J1) + ...
(gp = 101355.6, g2 = -94607.3, A^3 = 6748.3: the rounded sensitivities of the engine, d3.py's A3R and GPR), and the
eta - eta_phi2 difference (X3-free).  These are only
the parts of the w^(3) linear in the third-order pieces (omega(): compose3.linear, check L26), not their composition:
the w^(3) also hold products of lower-order pieces (X1 X2, T1 T3, S1 Q2, ...; compose3.products), which no integral
of d3 carries and which d3 takes in its offset, d3 at the third-order pieces = 0 (higher/d3.py)."""
import collections
import sys
sys.dont_write_bytecode = True

A3, GP = 6748.32, 101355.6
G2 = A3 - GP                     # X3 enters every d3 with A^3 exactly
I1, J1 = 31.691521838323485, 203.71244300828775


def omega(N, I1=I1, J1=J1):
    """the derivatives of w4^(3), w2^(3), w2p^(3) with respect to the pieces of relative order t^3 (with the d = 3
    instanton's I1, J1 unless others are given)"""
    n1 = N - 1
    w4 = {"X3": 1, "T5": 4 / I1, "F2_2": 6 / I1 ** 2, "F2T_2": 2 * n1 / I1 ** 2, "K3_1": 4 / I1 ** 3,
          "K3T_1": 4 * n1 / I1 ** 3, "K4": 1 / I1 ** 4, "K4T": 2 * n1 / I1 ** 4, "K4TT": (N * N - 1) / 3 / I1 ** 4}
    w2 = {"X3": 1, "T5": 2 / I1, "F2_2": 1 / I1 ** 2, "F2T_2": n1 / I1 ** 2}
    wp = {"X3": 1, "T5": 1 / I1, "S5": 1 / J1, "Q2_2": 1 / (2 * I1 * J1), "Q2T_2": n1 / (2 * I1 * J1)}
    return {"w4": w4, "w2": w2, "w2p": wp}


def weights(N):
    """d(d3)/d(piece) for each function"""
    o = omega(N)
    w4, w2, wp = o["w4"], o["w2"], o["w2p"]
    beta = {k: A3 * v for k, v in w4.items()}
    etap = {k: A3 * v for k, v in w2.items()}
    eta = collections.defaultdict(float)
    for k, v in wp.items():
        eta[k] += GP * v
    for k, v in w2.items():
        eta[k] += G2 * v
    diff = {k: eta.get(k, 0) - etap.get(k, 0) for k in set(eta) | set(etap)}
    return {"beta": beta, "eta_phi2": etap, "eta": dict(eta), "eta-eta_phi2": diff}

