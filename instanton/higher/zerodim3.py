#!/usr/bin/env python3
# zerodim3.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# The exact d = 0 reference of the corrections to any order: the bare W2, W4 and free energy of the zero-dimensional O(N)
# model from its Gaussian moments, as exact one-instanton transseries (perturbative series and discontinuity, both in
# rationals), their relative corrections w^(1..3) bare and with the counterterm of Malatesta, Parisi and Rizzo, and
# d1, d2, d3 of beta and eta_phi2 through the engine (a library).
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
"""zerodim3.py -- the exact d = 0 O(N) model as a one-instanton transseries, to any order (a library).

The moments M_2n = int d^Nphi (phi_1^2)^n e^(-phi^2/2 - g phi^4/4!) .. of the zero-dimensional model are, at negative
coupling, a perturbative series and a discontinuity around the instanton (A = 1/4 in t = -x, x = g/6, beta0 =
(N+1)/2) known in closed form (Gamma functions): moment() gives both as a Dual of the engine, bare() the
zero-momentum W2 = M2/M0, W4 = M4/M0 - 3 W2^2 and the normalised ln Z, compute() their relative corrections and the
d1 .. d3 of beta and eta_phi2 (test scheme) bare and with MPR's counterterm (c1 = -(N+2), c2 = 2(N+2)).
"""
import os
import sys
from fractions import Fraction as Fr
from math import factorial

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import engine as E  # noqa: E402

A = Fr(1, 4)
MT = 6                      # terms of each discontinuity (t^0 .. t^5)


def dfact(n):
    r = 1
    while n > 1:
        r *= n
        n -= 2
    return r


def rising(x, q):
    r = Fr(1)
    for i in range(q):
        r *= x + i
    return r


def binom(x, m):
    r = Fr(1)
    for i in range(m):
        r *= (x - i)
    return r / factorial(m)


def moment(N, n, gamma0=None):
    """the Dual M_2n: perturbative series in x = g and the Tr (A = 1/4, beta0 = (N+1)/2, j = 1-n+m)"""
    N = Fr(N)
    nu = N / 2 + n
    p = [Fr(dfact(2 * n - 1) * (-1) ** k, factorial(k)) * rising(nu, 2 * k) for k in range(E.TS.P)]
    if n == 0:
        g = N / 2 if gamma0 is None else gamma0
    else:
        g = Fr(dfact(2 * n - 1), 2 ** n) / rising(N / 2 + 1, n - 1)
    c = {1 - n + m: g * (-1) ** m * binom(nu - 1, 2 * m) * dfact(2 * m - 1) * 2 ** m for m in range(MT)}
    return E.Dual(p, E.Tr(A, (N + 1) / 2, c, 1 - n + MT - 1))


def bare(N):
    """the exact bare W2, W4 (Duals) and the Tr of ln Z (normalised: gamma0 = 1)"""
    M0, M2, M4 = moment(N, 0), moment(N, 1), moment(N, 2)
    iM0 = M0.inv()
    W2 = M2 * iM0
    W4 = M4 * iM0 - (W2 * W2).scal(3)
    M0n = moment(N, 0, gamma0=Fr(1))
    lnZ = M0n.tr.mul_ps(E.TS.ps_inv(M0n.p))
    return W2, W4, lnZ


def rel(tr, n):
    """the leading j of a Tr and [1, w1, ..., w_n] relative to its leading term"""
    jm = tr.jmin()
    return jm, [tr.c[jm + i] / tr.c[jm] for i in range(n + 1)]


def compute(N, nmax=3):
    """{'bare': {...}, 'mpr': {...}}: w2, w4, X (= f) [w1 .. w_nmax], r42 and d1 .. d_nmax of beta, eta_phi2 (test)"""
    E.set_P(10)
    W2, W4, lnZ = bare(N)
    g2 = E.TS.ps_inv(W2.p)
    g4 = E.TS.ps_scal(E.TS.ps_mul(W4.p, E.TS.ps_pow(g2, 4)), -1)
    out = {}
    nk = Fr(N + 8, 6)
    for label in ("bare", "mpr"):
        dW2, dW4, dZ = W2.tr, W4.tr, lnZ
        G2, G4, C = g2, g4, [1]
        if label == "mpr":
            c1, c2 = Fr(-(N + 2)), Fr(2 * (N + 2))
            G2, G4, _, C = E.counterterm_series(0, c1, c2, g2, g4)
            assert G2[1] == 0 and G2[2] == 0, "MPR's counterterm: Gamma2 = 1 + O(g^3)"
            dW2 = E.counterterm_tr(dW2, 0, c1, c2, 2)
            dW4 = E.counterterm_tr(dW4, 0, c1, c2, 4)
            dZ = E.counterterm_tr(dZ, 0, c1, c2, 0)
        j2, w2 = rel(dW2, nmax)
        j4, w4 = rel(dW4, nmax)
        jz, X = rel(dZ, nmax)
        assert (j2, j4, jz) == (0, -1, 1)
        res = E.dn_all(0, nk, G2, G4, C, dW2, dW4, nmax=nmax)
        out[label] = dict(w2=w2[1:], w4=w4[1:], X=X[1:], r42=dW4.c[-1] / dW2.c[0],
                          beta=res[("test", "beta")][0], eta_phi2=res[("test", "eta_phi2")][0],
                          b_beta=res[("test", "beta")][1], b_eta_phi2=res[("test", "eta_phi2")][1])
    return out
