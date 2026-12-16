#!/usr/bin/env python3
# sens4.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# The fourth correction d4 in d = 3 as an affine function of the fourth-order relative corrections w^(4) (and its
# gradient in the w^(3) and the w^(2)), from the one-instanton engine (engine.py) at nmax = 4 on the w^(1), w^(2) of
# d2 and the w^(3) of d3: the lower-order part of the assembly of d4, d4 at the fourth-order pieces = 0, the engine at
# the point expansion_point() composes (compose4.py) from the pieces of orders t to t^3 (tools/ledger-assemble.py uses
# engine(), expansion_point() and ORDERS).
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
"""sens4.py -- d = 3, N = 0..4: d4 = d4(w^(4) = 0) + sum_f g4_f w_f^(4) (exact: d4 is affine in the w^(4)), the
gradient in the w^(3) (d4 is affine in them too at fixed w^(1), w^(2)) and in the w^(2) (numerical, step 1e-4), for
beta, eta_phi2 (paper and test schemes) and eta (paper).  Inputs (read only): generated/d2-d3.json
(w^(1), w^(2), Gaussian translation gauge, as d3.py's offset), generated/d3-d3.json (w^(3): the dd values, the gd
ones as a variant), the perturbative series of coefficients.json through pert.d3_input with beta to ubar^6 and eta,
eta_phi2 to ubar^5 (one more order than d3), P = 12; checked with two more orders and P = 14.  The w^(3) of d3 are the full ones (their sums plus the products of lower-order
pieces); the w^(4) are not linear in the fourth-order pieces either, and d4 at the fourth-order pieces = 0 is the
engine at expansion_point(), whose w^(4) are the products of the pieces of lower order (compose4.products):
tools/ledger-assemble.py composes it from the pieces of d2 and d3.
"""
import os
import sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import compose4 as C4  # noqa: E402
import engine as E  # noqa: E402
import inputs as IN  # noqa: E402,F401  (check L34 reads it as sens4.IN)
import pert as PT  # noqa: E402

E.use_float_pow()
WS = ("w2", "w4", "w2p")
ORDERS = {"beta": 6, "eta": 5, "eta_phi2": 5}


def expansion_point(N, q, I1, J1):
    """the w's at the fourth-order pieces = 0 from the pieces of orders t to t^3 q: {w2, w4, w2p: [1, w^(1), w^(2),
    w^(3), the products of lower-order pieces of the w^(4)]} (compose4.products), the point about which d4 is affine in
    the fourth-order pieces"""
    w = C4.products(N, q, I1, J1)
    return {f: list(w[f]) for f in WS}


def engine(N, ws, sym, P=12, orders=None):
    """{key: [d1, d2, d3, d4]} from the w's {'w2': [1, w1, w2, w3, w4], ...} (floats), d = 3"""
    G, G4, G2p, C, nk, rg = PT.d3_input(N, P, orders or ORDERS)
    E.set_P(P)
    A, I1, J1 = sym["A"], sym["I1"], sym["J1"]
    b0 = (N + 4) / 2.0
    r42 = 3 * I1 ** 2 / (N + 2)
    rp = -J1 / (3 * I1)
    dW2 = E.Tr(A, b0, {j: ws["w2"][j] for j in range(5)}, 4)
    dW4 = E.Tr(A, b0, {j - 1: r42 * ws["w4"][j] for j in range(5)}, 3)
    dW2p = E.Tr(A, b0, {j: rp * ws["w2p"][j] for j in range(5)}, 4)
    res = E.dn_all(3, nk, G, G4, C, dW2, dW4, G2p, dW2p, nmax=4)
    return {k[1] + "_" + k[0]: list(v[0]) for k, v in res.items()}

