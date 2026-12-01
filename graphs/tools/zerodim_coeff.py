#!/usr/bin/env python3
# zerodim_coeff.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# The exact zero-dimensional sum rules of the graph lists: for every loop order L the absolute value of the
# coefficient of g^V, V = L + E/2 - 1, in the 1PI E-point function Gamma_E of the zero-dimensional phi^4 model with
# action x^2/2 + g x^4/24 (E = 2: 1/<x^2>; E = 4: -W_4/<x^2>^4; E = 6, 8, 10: the Legendre transform of ln Z(J)),
# which the sum of E!/|Aut G| over the 1PI graphs with E legs and L loops (self-loops included; topologies -w) must
# equal (g^V has V vertices: L loops with two legs, L - 1 with four, L - 2 with six, ...).
#   python3 -I zerodim_coeff.py [Lmax (default 12)] [-c]     -c prints the C++ table ZERODIM of topologies.cpp
# Standard library only.  The two-point coefficients are those of tools/sumrule_check.py.  The Legendre transform
# is done parametrically: with s = J^2, w(s) = ln Z(J)/Z(0), the field is phi = 2 w'(s) J, so t = phi^2 = 4 s w'(s)^2
# and Gamma = J phi - W = 2 s w'(s) - w(s); Gamma_E = E! [t^(E/2)] Gamma(t).  Gamma_2 and Gamma_4 so obtained are
# asserted equal to 1/<x^2> and -W_4/<x^2>^4.  The O(N) polynomials behind these numbers (N = 1 here) are those of
# integrators/tropical/tools/lists/zerodim_on.py.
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

import sys
from fractions import Fraction
from math import factorial

KMAX = 5   # Gamma_2 ... Gamma_10
args = [a for a in sys.argv[1:] if a != '-c']
Lmax = int(args[0]) if args else 12
K = Lmax + KMAX   # series length: g^(L + KMAX - 1) is needed for 2 KMAX legs


def dfact(n):   # n!! for odd n, (-1)!! = 1
    r = 1
    while n > 1:
        r *= n
        n -= 2
    return r


def moments(p):   # the series in g of the integral of x^p exp(-x^2/2 - g x^4/24), up to normalisation
    return [Fraction((-1)**k * dfact(4*k + p - 1), 24**k * factorial(k)) for k in range(K)]


def mul(a, b):
    return [sum(a[i] * b[n - i] for i in range(n + 1)) for n in range(K)]


def div(a, b):
    q = []
    for n in range(K):
        q.append((a[n] - sum(q[i] * b[n - i] for i in range(n))) / b[0])
    return q


Z, X2, X4 = moments(0), moments(2), moments(4)
W2 = div(X2, Z)                                   # <x^2>
W4 = [a - 3 * b for a, b in zip(div(X4, Z), mul(W2, W2))]   # <x^4> - 3 <x^2>^2
one = [Fraction(1)] + [Fraction(0)] * (K - 1)
G2 = div(one, W2)                                 # 1PI two-point function
G4 = [-x for x in div(W4, mul(mul(W2, W2), mul(W2, W2)))]   # 1PI four-point function


# Bivariate series: lists over the power of s (0..KMAX) of series in g (lists of K Fractions)
def bzero(): return [[Fraction(0)] * K for _ in range(KMAX + 1)]
def badd(a, b): return [[x + y for x, y in zip(p, q)] for p, q in zip(a, b)]
def bscale(a, c): return [[x * c for x in p] for p in a]
def bmul(a, b):
    r = bzero()
    for i in range(KMAX + 1):
        for j in range(KMAX + 1 - i):
            p = mul(a[i], b[j]); r[i + j] = [x + y for x, y in zip(r[i + j], p)]
    return r
def bcompose(q, s):   # q(s(t)) for s without constant term
    r = bzero(); r[0] = q[0][:]; p = bzero(); p[0] = one[:]
    for k in range(1, KMAX + 1):
        p = bmul(p, s); r = badd(r, bmul(p, [q[k]] + [[Fraction(0)] * K] * KMAX))
    return r
def binv(a):   # 1/a, a[0] with a nonzero constant term
    i0 = div(one, a[0]); u = [[Fraction(0)] * K] + [mul(x, i0) for x in a[1:]]
    r = bzero(); r[0] = one[:]; p = [x[:] for x in r]
    for n in range(1, KMAX + 1):
        p = bmul(p, u); r = badd(r, bscale(p, (-1) ** n))
    return [mul(x, i0) for x in r]


# Z(J)/Z(0) = sum_k <x^(2k)> s^k/(2k)!, w = ln of it, then the parametric Legendre transform
z = [[x / factorial(2 * k) for x in div(moments(2 * k), Z)] for k in range(KMAX + 1)]
u = [[Fraction(0)] * K] + z[1:]
w = bzero(); p = bzero(); p[0] = one[:]
for n in range(1, KMAX + 1):
    p = bmul(p, u); w = badd(w, bscale(p, Fraction((-1) ** (n + 1), n)))
wp = [[x * (k + 1) for x in w[k + 1]] for k in range(KMAX)] + [[Fraction(0)] * K]   # w'(s)
s1 = bzero(); s1[1] = one[:]                                                        # the series s
q = binv(bscale(bmul(wp, wp), 4))                                                   # 1/(4 w'^2)
s = bzero()
for _ in range(KMAX): s = bmul(s1, bcompose(q, s))                                  # s(t) = t q(s(t))
gam = bcompose(badd(bscale(bmul(s1, wp), 2), bscale(w, -1)), s)                     # 2 s w' - w at s(t)
G = {2 * k: [x * factorial(2 * k) for x in gam[k]] for k in range(1, KMAX + 1)}
assert G[2] == G2 and G[4] == G4


def coeff(E, L):   # |coefficient of g^V|, V = L + E/2 - 1
    V = L + E // 2 - 1
    return abs(G[E][V]) if 0 <= V < K else None


if '-c' in sys.argv:
    print('const char *ZERODIM[%d][%d] = {' % (KMAX, Lmax + 1))
    for k in range(1, KMAX + 1):
        row = ', '.join('"%s"' % coeff(2 * k, L) for L in range(Lmax + 1))
        print('  {%s}%s' % (row, ',' if k < KMAX else '};'))
else:
    for L in range(1, Lmax + 1):
        print('L=%d\t%s' % (L, '\t'.join('E=%d: %s' % (2 * k, coeff(2 * k, L)) for k in range(1, KMAX + 1))))
