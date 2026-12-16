#!/usr/bin/env python3
# d1_propcheck.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# d = 1: which propagator Eq. (70) of Malatesta, Parisi and Rizzo, Nucl. Phys. B 922 (2017) 293 (MPR) is, the
# inverse L_perp of M orthogonal to the zero mode chi = Phi' or (M + |chi><chi|)^-1 of their Eqs. (67) and (76),
# and that it inverts M: prints the norm of chi (A = 4/3), int L70(x, y) chi(y) dy at four points (zero for
# L_perp, chi(x)/A for the other) and M_x L70(x, y) at three pairs of points against -chi(x) chi(y)/A (the
# projector of L_perp).  Composite Gauss-Legendre quadrature, finite differences.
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
"""usage: d1_propcheck.py

Python >= 3.6 with NumPy."""
import numpy as np

sech = lambda x: 1 / np.cosh(x)
Phi = lambda x: np.sqrt(2) * sech(x)
u = lambda x: np.sinh(x) * sech(x) ** 2
v = lambda x: -0.5 * np.cosh(x) + 1.5 * sech(x) - 1.5 * x * np.sinh(x) * sech(x) ** 2


def L70(x, y):
    """MPR's Eq. (70)"""
    lo = np.minimum(x, y)
    hi = np.maximum(x, y)
    return 0.5 * (u(lo) * v(hi) - v(lo) * u(hi)) + np.sinh(x) * np.sinh(y) / 4 * (sech(x) ** 2 + sech(y) ** 2
                                                                                   - sech(x) ** 2 * sech(y) ** 2)


chi = lambda x: -np.sqrt(2) * np.sinh(x) * sech(x) ** 2   # = Phi'
A = 4 / 3.
# Gauss-Legendre on [-40, 40] with panels, split at x
gx, gw = np.polynomial.legendre.leggauss(30)


def integ(f, a, b, npan=80):
    e = np.linspace(a, b, npan + 1)
    s = 0
    for i in range(npan):
        m = (e[i] + e[i + 1]) / 2
        h = (e[i + 1] - e[i]) / 2
        s += np.sum(gw * f(m + h * gx)) * h
    return s


print("norm chi^2 =", integ(lambda y: chi(y) ** 2, -40, 40), " (A=4/3)")
for x in [-1.3, 0.2, 0.7, 2.5]:
    f = lambda y: L70(x, y) * chi(y)
    val = integ(f, -40, x) + integ(f, x, 40)
    print("x=%5.2f  int L70 chi = % .12e   chi/A = % .12e" % (x, val, chi(x) / A))
# M_x L70(x, y) = 0 for x != y, but for the projector
h = 1e-3
for (x, y) in [(0.3, 1.1), (-0.8, 0.5), (1.7, -0.4)]:
    Lxx = (L70(x + h, y) - 2 * L70(x, y) + L70(x - h, y)) / h ** 2
    ML = -Lxx + (1 - 3 * Phi(x) ** 2) * L70(x, y)
    print("x,y=", x, y, " M_x L70 =", ML, "  -chi(x)chi(y)/A =", -chi(x) * chi(y) / A)
