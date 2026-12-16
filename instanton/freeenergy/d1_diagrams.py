#!/usr/bin/env python3
# d1_diagrams.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# d = 1: the two-loop diagrams of the free energy in the notation of Malatesta, Parisi and Rizzo, Nucl. Phys. B 922
# (2017) 293 (MPR), with the closed-form propagator L_perp of their Eq. (70) (orthogonal to the zero mode, as
# d1_propcheck.py shows) and with L_G = L_perp + chi chi/A^2 = (M + chi chi)^-1 of their Eqs. (67) and (76):
# prints the diagrams Da, Db, Dc - V/4 and Dg (also through the identity L Phi'' = -x Phi'/2) against MPR's values
# of Eq. (72), and xi + 3V/16 against 95/96 in both gauges.  Composite Gauss-Legendre quadrature, twice the
# triangle y > x for the symmetric double integrals.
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
"""usage: d1_diagrams.py

Python >= 3.6 with NumPy (about a minute)."""
import numpy as np

sech = lambda x: 1 / np.cosh(x)
Phi = lambda x: np.sqrt(2) * sech(x)
d2Phi = lambda x: Phi(x) - Phi(x) ** 3
chi = lambda x: -np.sqrt(2) * np.sinh(x) * sech(x) ** 2
u = lambda x: np.sinh(x) * sech(x) ** 2
v = lambda x: -0.5 * np.cosh(x) + 1.5 * sech(x) - 1.5 * x * np.sinh(x) * sech(x) ** 2
A = 4 / 3.


def Lperp(x, y):
    """MPR's Eq. (70)"""
    lo = np.minimum(x, y)
    hi = np.maximum(x, y)
    return 0.5 * (u(lo) * v(hi) - v(lo) * u(hi)) + np.sinh(x) * np.sinh(y) / 4 * (sech(x) ** 2 + sech(y) ** 2
                                                                                   - sech(x) ** 2 * sech(y) ** 2)


X = 36.0
NP = 72
NG = 24
gx, gw = np.polynomial.legendre.leggauss(NG)
e = np.linspace(-X, X, NP + 1)
xs = np.concatenate([(e[i] + e[i + 1]) / 2 + (e[i + 1] - e[i]) / 2 * gx for i in range(NP)])
ws = np.concatenate([(e[i + 1] - e[i]) / 2 * gw for i in range(NP)])
# the triangle y > x: y = x + t, t in [0, T]
T = 36.0
NT = 72
et = np.linspace(0, T, NT + 1)
ts = np.concatenate([(et[i] + et[i + 1]) / 2 + (et[i + 1] - et[i]) / 2 * gx for i in range(NT)])
wt = np.concatenate([(et[i + 1] - et[i]) / 2 * gw for i in range(NT)])


def run(c):
    """the diagrams with L_perp (c = 0) or L_G (c = 1)"""
    L = lambda x, y: Lperp(x, y) + c * chi(x) * chi(y) / A ** 2
    Ld = lambda x: L(x, x)
    # the single integral: int (L(x,x)^2 - G0(0)^2), G0(0) = 1/2
    Dc_ren = np.sum(ws * (Ld(xs) ** 2 - 0.25))
    # the double integrals over the plane: twice the triangle (all the integrands are symmetric)
    Da = Db = Dg = 0.0
    for (x, w) in zip(xs, ws):
        y = x + ts
        L_ = L(x, y)
        Da += 2 * w * np.sum(wt * Phi(x) * Ld(x) * L_ * Ld(y) * Phi(y))
        Db += 2 * w * np.sum(wt * Phi(x) * L_ ** 3 * Phi(y))
        # Dg = int dx dy Phi''(x) L(x,y) L(y,y) Phi(y) is not symmetric: both triangles
        Dg += w * np.sum(wt * (d2Phi(x) * L_ * Ld(y) * Phi(y) + d2Phi(y) * L_ * Ld(x) * Phi(x)))
    # the identity L Phi'' = -x Phi'/2 gives Dg = -1/2 int x Phi'(x) L(x,x) Phi(x)
    Dg_id = -0.5 * np.sum(ws * xs * chi(xs) * Ld(xs) * Phi(xs))
    xi = -4.5 * Da - 3 * Db - 0.75 * Dc_ren + 3 / A * Dg
    return Da, Db, Dc_ren, Dg, Dg_id, xi


for c, name in [(0, "L_perp"), (1, "L_G=(M+P)^-1")]:
    Da, Db, Dc, Dg, Dgi, xi = run(c)
    print(name)
    print("  Da=%.12f (13/168=%.12f)" % (Da, 13 / 168))
    print("  Db=%.12f (-71/2016=%.12f)" % (Db, -71 / 2016))
    print("  Dc-V/4=%.12f (-319/420=%.12f)" % (Dc, -319 / 420))
    print("  Dg=%.12f  via identity %.12f (53/180=%.12f)" % (Dg, Dgi, 53 / 180))
    print("  xi+3V/16 = %.12f   (95/96=%.12f)" % (xi, 95 / 96))
