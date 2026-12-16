#!/usr/bin/env python3
# series.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# Truncated power series in one variable with exact rational coefficients (a library for d0direct3.py and
# d0direct4.py).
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
"""series.py -- truncated power series in one variable with exact (Fraction) coefficients (a small library)."""
from fractions import Fraction as Fr

K = 6                                            # number of coefficients kept: t^0 .. t^(K-1)


def ps(c, k=None):
    k = k or K
    c = [Fr(x) for x in list(c)[:k]]
    return c + [Fr(0)] * (k - len(c))


def add(a, b):
    return [x + y for x, y in zip(a, b)]


def sub(a, b):
    return [x - y for x, y in zip(a, b)]


def scal(a, s):
    return [s * x for x in a]


def mul(a, b):
    n = len(a)
    return [sum(a[i] * b[m - i] for i in range(m + 1)) for m in range(n)]


def powr(a, r):
    """a^r for a[0] = 1, any rational r (Miller's recurrence)"""
    assert a[0] == 1
    n = len(a)
    b = [Fr(0)] * n
    b[0] = Fr(1)
    r = Fr(r)
    for m in range(1, n):
        b[m] = sum((k * (r + 1) - m) * a[k] * b[m - k] for k in range(1, m + 1)) / m
    return b


def inv(a):
    s = Fr(1) / a[0]
    return scal(powr(scal(a, s), -1), s)


def div(a, b):
    return mul(a, inv(b))


def deriv(a):
    return [(m + 1) * a[m + 1] for m in range(len(a) - 1)] + [Fr(0)]


def exp(a):
    """exp(a) for a[0] = 0"""
    assert a[0] == 0
    n = len(a)
    e = [Fr(0)] * n
    e[0] = Fr(1)
    da = deriv(a)
    for m in range(1, n):
        e[m] = sum(da[k] * e[m - 1 - k] for k in range(m)) / m
    return e


def log(a):
    """log(a) for a[0] = 1"""
    assert a[0] == 1
    da = deriv(a)
    q = div(da, a)
    return [Fr(0)] + [q[m - 1] / m for m in range(1, len(a))]


def shift_down(a):
    """a(t)/t for a[0] = 0"""
    assert a[0] == 0
    return a[1:] + [Fr(0)]


def tpow(a, j):
    """t^j a(t), j >= 0"""
    return ([Fr(0)] * j + a)[:len(a)]
