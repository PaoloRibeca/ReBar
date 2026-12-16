#!/usr/bin/env python3
# asymptotics.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# Shared code of instanton/exact and of the checks L1-L3, in decimal arithmetic (Python's decimal module):
# the constants pi, zeta(3) and Gamma at half-integers to any precision; the leading large-order
# estimate of series/largeorder.py (after R. Guida's ribeta.asymptotics.m) transcribed to d = 0 and d = 1;
# the closed forms of d1 in d = 0 and d = 1; and the extrapolations of the ratios
# r_k = 1 + d1/k + d2/k^2 + ..., iterated Richardson and the factorial-series fit of extract.cpp.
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
"""asymptotics.py -- constants, leading large-order estimates and extrapolations in decimal arithmetic.

Every function works at the precision of the current decimal context (decimal.getcontext().prec); the
constants are computed with a few guard digits and cached per precision.

The leading estimate (series/largeorder.py, any d): the coefficient of ubar^k is about
    c (-a)^k Gamma(k + b + 1),   a = 1/(A nk),
with A the instanton action in g0/4! (6 times MPR's), nk = (N+8) B_d/6 (B_0 = 1, B_1 = 1/4, B_3 = 1/(8 pi)),
b = (N+3+d)/2 for beta and eta_phi2 and (N+1+d)/2 for eta, and
    c_beta = (4-d) nk e^(-nk A) dzs(4) ff(4),   c_eta_phi2 = ((4-d)^2/2) e^(-nk A) dzs(2) ff(2),
    c_eta = -(4-d) e^(-nk A) dzs(2) 6 H3 I1/d,   dzs(e) = -(1/2pi) A^(-(N-1+d+e)/2) dz kk(e),
    ff(e) = -(sqrt(6) I1)^e,   kk(e) = pi^(N/2) e!/((e/2)! 2^(e-1) Gamma((N+e)/2)),
    dz = d^(-d/2) (2A/pi)^((N-1+d)/2) DBAR1^(-1/2) DBAR13^(-(N-1)/2) (I6/I4 - 1)^(d/2),   I4 = 2A/3,
with the d-dependent constants of CONSTANTS (d = 0: Phi = 1; d = 1: Phi = sqrt(2) sech t)."""
import decimal
import math
from decimal import Decimal as D
from fractions import Fraction as F

_CACHE = {}


def _cached(name, compute):
    prec = decimal.getcontext().prec
    key = (name, prec)
    if key not in _CACHE:
        with decimal.localcontext() as ctx:
            ctx.prec = prec + 10
            v = compute()
        _CACHE[key] = +v
    return _CACHE[key]


def _atan_inv(n):
    """atan(1/n) by its Taylor series"""
    x = D(1) / n
    x2, t, s, k = x * x, x, x, 1
    eps = D(10) ** -(decimal.getcontext().prec + 2)
    while abs(t) > eps:
        t = -t * x2
        k += 2
        s += t / k
    return s


def pi():
    return _cached("pi", lambda: 16 * _atan_inv(5) - 4 * _atan_inv(239))


def zeta3():
    """zeta(3) = (5/2) sum_(n>=1) (-1)^(n+1) / (n^3 binom(2n, n))"""
    def compute():
        s, n, b = D(0), 1, 2
        eps = D(10) ** -(decimal.getcontext().prec + 2)
        while True:
            t = D(1) / (D(n) ** 3 * b)
            s += t if n % 2 else -t
            if t < eps:
                return s * 5 / 2
            n += 1
            b = b * 2 * (2 * n - 1) // n
    return _cached("zeta3", compute)


def gamma_half(m):
    """Gamma(m/2) for an integer m >= 1, exactly in terms of sqrt(pi)"""
    if m % 2 == 0:
        return D(math.factorial(m // 2 - 1))
    g = pi().sqrt()
    for j in range(1, m // 2 + 1):          # Gamma(j + 1/2) = (j - 1/2) Gamma(j - 1/2)
        g *= D(2 * j - 1) / 2
    return g


def halfpow(x, m):
    """x^(m/2) for an integer m (x > 0)"""
    return x.sqrt() ** m if m % 2 else x ** (m // 2)


def constants(d):
    """the instanton constants of series/largeorder.py in d = 0 or 1 (A in the coupling g0/4!)"""
    if d == 0:
        e = D(1).exp()
        return {"A": D(3) / 2, "I1": D(1), "I6": D(1), "DBAR1": 2 * e ** 3, "DBAR13": e, "H3": None,
                "nk": lambda n: D(n + 8) / 6}
    if d == 1:
        p = pi()
        return {"A": D(8), "I1": D(2).sqrt() * p, "I6": D(128) / 15, "DBAR1": D(6).exp() / 5, "DBAR13": D(2).exp() / 3,
                "H3": 2 * D(2).sqrt() * (p ** 3 / 8 - p), "nk": lambda n: D(n + 8) / 24}
    raise ValueError("d = %r: only d = 0 and 1 are transcribed" % d)


def leading(d, f, n):
    """(a, b, c) of the leading estimate c (-a)^k Gamma(k+b+1) of the coefficients of f = 'beta', 'eta_phi2' or
    'eta' in d = 0 or 1 at N = n, or of 'E0' in d = 1 (the ground-state energy of the O(N) oscillator, a = 1/8,
    b = N/2 - 1, c = -6^(N/2)/(pi Gamma(N/2)))"""
    p = pi()
    if f == "E0":
        if d != 1:
            raise ValueError("E0: d = 1 only")
        return D(1) / 8, F(n - 2, 2), -halfpow(D(6), n) / (p * gamma_half(n))
    K = constants(d)
    A, nk = K["A"], K["nk"](n)
    i4 = 2 * A / 3
    dz = halfpow(2 * A / p, n - 1 + d) / K["DBAR1"].sqrt() / halfpow(K["DBAR13"], n - 1)
    if d:
        dz *= halfpow(D(d), -d) * halfpow(K["I6"] / i4 - 1, d)

    def dzs(e):
        kk = halfpow(p, n) * math.factorial(e) / (math.factorial(e // 2) * 2 ** (e - 1) * gamma_half(n + e))
        return -1 / (2 * p) / halfpow(A, n - 1 + d + e) * dz * kk

    def ff(e):
        return -(D(6).sqrt() * K["I1"]) ** e
    ex = (-nk * A).exp()
    a = 1 / (A * nk)
    if f == "beta":
        return a, F(n + 3 + d, 2), (4 - d) * nk * ex * dzs(4) * ff(4)
    if f == "eta_phi2":
        return a, F(n + 3 + d, 2), D((4 - d) ** 2) / 2 * ex * dzs(2) * ff(2)
    if f == "eta":
        if not d:
            raise ValueError("eta: not in d = 0")
        return a, F(n + 1 + d, 2), -(4 - d) * ex * dzs(2) * 6 * K["H3"] * K["I1"] / d
    raise ValueError(f)


def gamma_q(x):
    """Gamma(x) for x a positive integer or half-integer (a Fraction or an int)"""
    x = F(x)
    if x.denominator not in (1, 2) or x <= 0:
        raise ValueError(x)
    return gamma_half(int(2 * x))


def estimate(d, f, n, k):
    """the leading estimate of the coefficient of order k"""
    a, b, c = leading(d, f, n)
    return c * (-a) ** k * gamma_q(k + b + 1)


def closed_d1(d, f, n, scheme="paper"):
    """the closed forms of d1: d = 0, f = beta or eta_phi2; d = 1, f = beta or eta_phi2 in the paper
    or the test scheme (smaller by 4(N+2)/243), or E0 (any scheme)"""
    if d == 0:
        return D({"beta": 3 * n * n - 24, "eta_phi2": 3 * n * n - 4 * n - 32}[f]) / 16
    if f == "E0":
        return -D(21 * n * n + 54 * n + 20) / 72
    p2, z3 = pi() ** 2, zeta3()
    if f == "beta":
        v = D(405 * n * n + 890 * n + 124) / 1944 - (48 + 2 * (n - 1) * (7 * z3 - 2)) / (3 * p2)
    elif f == "eta_phi2":
        v = D(405 * n * n - 82 * n - 1172) / 1944 - (8 + (n - 1) * (7 * z3 - 2)) / (3 * p2) - p2 / 8
    else:
        raise ValueError(f)
    return v if scheme == "paper" else v - D(4 * (n + 2)) / 243


def normalized(coeffs, a, b, K):
    """{k: t_k} for k = 1..K, t_k = f_k / prod_(i=1)^k [-a (i + b)] -> C (1 + d1/k + ...), C = c Gamma(b+1)"""
    t, nrm = {}, D(1)
    for k in range(1, K + 1):
        nrm *= -a * (D(k * b.denominator + b.numerator) / b.denominator)
        t[k] = D(coeffs[k]) / nrm
    return t


def richardson(s, k0, m):
    """the Richardson extrapolation of order m of the sequence s (a dict or list indexed by k) from s[k0..k0+m]:
    sum_j (-1)^(j+m) (k0+j)^m s_(k0+j) binom(m, j) / m!"""
    t, binom = D(0), 1
    for j in range(m + 1):
        x = D(k0 + j) ** m * s[k0 + j] * binom
        t += -x if (j + m) % 2 else x
        binom = binom * (m - j) // (j + 1)
    return t / math.factorial(m)


def extract_richardson(t, kend, m, nd):
    """iterated Richardson on [kend-m, kend] of t_k -> C (1 + d1/k + ...): [C, d1, ..., d_nd]"""
    k0 = kend - m
    C = richardson(t, k0, m)
    out = [C]
    u = {k: k * (t[k] / C - 1) for k in range(k0, kend + 1)}
    for _ in range(nd):
        dn = richardson(u, k0, m)
        out.append(dn)
        u = {k: k * (u[k] - dn) for k in range(k0, kend + 1)}
    return out


def extract_factorial(t, kend, m, b, nd):
    """the factorial-series fit of extract.cpp on [kend-m, kend]: t_k = sum_(j=0)^m e_j phi_j(k), phi_j(k) =
    1/((k+b)(k+b-1)...(k+b-j+1)); returns [C = e_0, d1, ..., d_nd] (Gaussian elimination with partial pivoting)"""
    k0 = kend - m
    b = D(b.numerator) / b.denominator if isinstance(b, F) else D(b)
    rows = []
    for r in range(m + 1):
        k, row = k0 + r, [D(1)]
        for j in range(1, m + 1):
            row.append(row[-1] / (k + b - j + 1))
        rows.append(row + [t[k]])
    n = m + 1
    for i in range(n):
        piv = max(range(i, n), key=lambda q: abs(rows[q][i]))
        rows[i], rows[piv] = rows[piv], rows[i]
        ri = rows[i]
        for q in range(i + 1, n):
            rq = rows[q]
            c = rq[i] / ri[i]
            if c:
                for j in range(i, n + 1):
                    rq[j] -= c * ri[j]
    e = [D(0)] * n
    for i in reversed(range(n)):
        s = rows[i][n] - sum(rows[i][j] * e[j] for j in range(i + 1, n))
        e[i] = s / rows[i][i]
    eps = [e[j] / e[0] for j in range(nd + 1)]
    # P_j(y) = prod_(i<j) 1/(1 + (b-i) y) up to y^nd; d_n = sum_(j=1)^n eps_j [y^(n-j)] P_j
    P = [[D(1)] + [D(0)] * nd]
    for j in range(1, nd + 1):
        c, row = -(b - (j - 1)), []
        for q in range(nd + 1):
            s, pw = D(0), D(1)
            for l in range(q, -1, -1):
                s += P[j - 1][l] * pw
                pw *= c
            row.append(s)
        P.append(row)
    return [e[0]] + [sum(eps[j] * P[j][q - j] for j in range(1, q + 1)) for q in range(1, nd + 1)]
