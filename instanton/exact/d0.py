#!/usr/bin/env python3
# d0.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# The zero-dimensional O(N) model, Z(g, h) = int d^N phi exp(-phi.phi/2 - g (phi.phi)^2/24 + h phi_1): the series
# of beta and eta_phi2 in the paper scheme to order K for N = 0..4 (N = 0 by continuation), from the Gaussian moments,
# and their ratios to the leading large-order estimate of series/largeorder.py in d = 0.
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
"""d0.py -- the d = 0 O(N) series of beta and eta_phi2 and their large-order ratios.

usage: d0.py [--K K] [--N 0,1,2,3,4] [--json OUT] [--compare STORED]

The moments are <phi_1^(2a) (phi.phi)^q> = (2a-1)!! 2^q Gamma(N/2+a+q)/Gamma(N/2+a), so that the coefficients of
Z_a = <phi_1^(2a) exp(-g (phi.phi)^2/24)> are exact; W2 = Z_1/Z_0, W4 = 3 Z_2/Z_0 - 3 W2^2, Gamma2 = 1/W2,
Gamma4 = -W4/W2^4. The scheme is the paper's with d = 0 (Z = 1, there is no momentum): m^2 = Gamma2, x = g/m^4,
ubar = nk Gamma4/m^4 with nk = (N+8)/6 (the bubble is 1), beta = m dubar/dm = -4 x dubar/dx at fixed g,
Gamma21 = dGamma2/dm0^2 = Gamma2 - 2 g dGamma2/dg, eta_phi2 = -4 x d ln(1/Gamma21)/dx, both composed with x(ubar).
The series algebra is done in decimal arithmetic with 200 significant digits, which is exact to far more digits
than any use of the series needs (K = 100: about 70 s; K = 40: 5 s); $D0PREC sets another number of digits (the 300
orders of instanton/data/exact-d0-N<N>-K300-p<digits>.json.xz, at 300 and 400 digits: about ten minutes per N).

The ratios are r_k = f_k / [c (-a)^k Gamma(k+b+1)] with the constants of asymptotics.leading(0, ...): A = 3/2,
I1 = I6 = 1 (Phi = 1), the longitudinal determinant DBAR1 = 2 e^3 and the transverse one DBAR13 = e (renormalized
as in d = 3), a = 1/(A nk) = 4/(N+8), b = (N+3)/2; they are computed with the same 200 digits and written as the
nearest doubles.

--json writes {"_comment", "series": {N: {f: [coefficients as decimal strings, k = 0..K]}}, "ratios": {N: {f: {k:
r_k}}}} (instanton/data/exact-d0-K100.json); --compare checks that the series and the ratios equal those of a stored
file of at least K orders, string for string (exit status 1 if not)."""
import json
import math
import os
import sys
from decimal import Decimal as Dec, getcontext

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import asymptotics as AS  # noqa: E402

PREC = int(os.environ.get("D0PREC", "200"))
FUNCTIONS = ("beta", "eta_phi2")
ZERO, ONE = Dec(0), Dec(1)


class Series:
    """truncated power series of length K + 1 (lists of Decimals)"""

    def __init__(self, K):
        self.K = K

    def mul(self, a, b):
        out = [ZERO] * (self.K + 1)
        for i, ai in enumerate(a):
            if ai:
                for j in range(self.K + 1 - i):
                    out[i + j] += ai * b[j]
        return out

    def powr(self, a, r):
        """a^r, a[0] != 0"""
        r = Dec(r)
        a0 = a[0]
        b = [ZERO] * (self.K + 1)
        b[0] = a0 ** int(r) if r == int(r) else a0 ** r
        for n in range(1, self.K + 1):
            s = ZERO
            for k in range(1, n + 1):
                if a[k]:
                    s += (k * (r + 1) - n) * a[k] * b[n - k]
            b[n] = s / (n * a0)
        return b

    def inv(self, a):
        return self.powr(a, -1)

    def log1(self, a):
        """log a, a[0] = 1"""
        d = self.mul([(i + 1) * a[i + 1] for i in range(self.K)] + [ZERO], self.inv(a))
        return [ZERO] + [d[i - 1] / i for i in range(1, self.K + 1)]

    def compose(self, f, g):
        """f(g), g[0] = 0"""
        out = [ZERO] * (self.K + 1)
        for c in reversed(f):
            out = self.mul(out, g)
            out[0] += c
        return out

    def revert(self, f):
        """the inverse series of f (f[0] = 0, f[1] != 0), by Lagrange inversion"""
        h = self.inv(f[1:] + [ZERO])
        out = [ZERO] * (self.K + 1)
        for n in range(1, self.K + 1):
            out[n] = self.powr(h, n)[n - 1] / n
        return out


def scal(a, s):
    return [s * x for x in a]


def add(a, b):
    return [x + y for x, y in zip(a, b)]


def xder(a):
    return [i * a[i] for i in range(len(a))]


def series(N, K):
    """{'beta': [...], 'eta_phi2': [...]} (coefficients of ubar^k, k = 0..K) at N"""
    S = Series(K)
    nh = Dec(N) / 2

    def moments(a, dfact):
        # coefficients of g^p of Z_a/Z_(0) at g = 0: (-1/24)^p/p! (2a-1)!! 4^p (N/2 + a)_(2p)
        out = []
        for p in range(K + 1):
            prod = ONE
            for i in range(2 * p):
                prod *= nh + a + i
            out.append((Dec(-1) / 24) ** p / math.factorial(p) * dfact * Dec(4) ** p * prod)
        return out
    z0, z1, z2 = moments(0, 1), moments(1, 1), moments(2, 3)
    iz0 = S.inv(z0)
    w2 = S.mul(z1, iz0)
    m4 = S.mul(z2, iz0)
    w4 = add(m4, scal(S.mul(w2, w2), Dec(-3)))
    g2 = S.inv(w2)
    g4 = scal(S.mul(w4, S.powr(g2, 4)), Dec(-1))
    nk = Dec(N + 8) / 6
    m4inv = S.inv(S.mul(g2, g2))
    xg = [ZERO] + m4inv[:K]                                   # x(g) = g/m^4
    gx = S.revert(xg)
    u = S.compose(scal(S.mul(g4, m4inv), nk), gx)            # ubar(x)
    xu = S.revert(scal(u, ONE / nk))
    xu = [xu[k] / nk ** k for k in range(K + 1)]               # x(ubar)
    beta = S.compose(scal(xder(u), Dec(-4)), xu)
    g21 = add(g2, scal(xder(g2), Dec(-2)))
    eta_phi2 = S.compose(scal(xder(S.compose(S.log1(S.inv(g21)), gx)), Dec(-4)), xu)
    return {"beta": beta, "eta_phi2": eta_phi2}


def ratios(N, f, coeffs):
    """{k: r_k} for k >= 1, in decimal arithmetic"""
    a, b, c = AS.leading(0, f, N)
    out, g = {}, AS.gamma_q(b + 1)
    for k in range(1, len(coeffs)):
        g *= Dec((k + b).numerator) / (k + b).denominator        # Gamma(k+b+1)
        out[k] = coeffs[k] / (c * (-a) ** k * g)
    return out


def compute(K, Ns):
    """(series as strings, ratios as floats, ratios as Decimals) for every N in Ns"""
    getcontext().prec = PREC
    ser, rat, rdec = {}, {}, {}
    for N in Ns:
        s = series(N, K)
        ser[str(N)] = {f: [str(x) for x in s[f]] for f in FUNCTIONS}
        rdec[N] = {f: ratios(N, f, s[f]) for f in FUNCTIONS}
        rat[str(N)] = {f: {str(k): float(v) for k, v in rdec[N][f].items()} for f in FUNCTIONS}
    return ser, rat, rdec


def compare(ser, rat, stored):
    """the differences between a computation and a stored file (its first K + 1 orders)"""
    bad = []
    for N in ser:
        for f in FUNCTIONS:
            a, b = ser[N][f], stored["series"][N][f]
            bad += ["series N=%s %s k=%d: %s, stored %s" % (N, f, k, a[k][:30], b[k][:30]) for k in range(len(a))
                    if k >= len(b) or a[k] != b[k]]
            ra, rb = rat[N][f], stored["ratios"][N][f]
            bad += ["ratio N=%s %s k=%s: %r, stored %r" % (N, f, k, ra[k], rb.get(k)) for k in ra if ra[k] != rb.get(k)]
    return bad


def main(argv):
    K, Ns, out, ref = 100, [0, 1, 2, 3, 4], None, None
    i = 0
    while i < len(argv):
        if argv[i] == "--K":
            K = int(argv[i + 1])
        elif argv[i] == "--N":
            Ns = [int(x) for x in argv[i + 1].split(",")]
        elif argv[i] == "--json":
            out = argv[i + 1]
        elif argv[i] == "--compare":
            ref = argv[i + 1]
        else:
            sys.exit(__doc__)
        i += 2
    ser, rat, rdec = compute(K, Ns)
    for N in Ns:
        s = ser[str(N)]
        print("N = %d: beta = %s ...; eta_phi2 = %s ..." % (N, " ".join("%.6g" % float(x) for x in s["beta"][1:4]),
                                                           " ".join("%.6g" % float(x) for x in s["eta_phi2"][1:4])))
        print("   k     r_k(beta)    r_k(eta_phi2)")
        for k in (10, 20, 40, 60, 80, 100):
            if k <= K:
                print("  %3d   %.10f   %.10f" % (k, rat[str(N)]["beta"][str(k)], rat[str(N)]["eta_phi2"][str(k)]))
        if K >= 40:
            m = 12
            for f in FUNCTIONS:
                C, d1 = AS.extract_richardson(rdec[N][f], K, m, 1)
                print("   %-8s Richardson (m = %d, k = %d..%d): limit %.12f, d1 %.12f (closed form %s)" % (
                    f, m, K - m, K, C, d1, AS.closed_d1(0, f, N)))
    if out:
        doc = {"_comment": "The d = 0 O(N) series of beta and eta_phi2 (paper scheme), N = %s, %d orders, and their "
               "ratios to the leading large-order estimate.  Written by instanton/exact/d0.py --K %d." % (
                   ", ".join(map(str, Ns)), K, K),
               "series": ser, "ratios": rat}
        with open(out, "w") as fh:
            json.dump(doc, fh)
    if ref:
        with open(ref) as fh:
            bad = compare(ser, rat, json.load(fh))
        for x in bad[:20]:
            print("DIFFERENT: " + x)
        print("d0.py: the %d orders of N = %s %s the stored %s" % (K, ",".join(map(str, Ns)),
              "equal" if not bad else "DIFFER (%d values) from" % len(bad), ref))
        return 1 if bad else 0
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
