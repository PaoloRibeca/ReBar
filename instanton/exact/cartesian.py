#!/usr/bin/env python3
# cartesian.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# An independent check of the angular-momentum reduction of on_series.cpp at low orders: the same
# Rayleigh-Schroedinger quantities of the O(N) anharmonic oscillator with a source, E0, chi, W4 and Z, in the
# N-dimensional Cartesian Fock basis, in exact rational arithmetic.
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
"""cartesian.py -- E0, chi, W4, Z of the O(N) oscillator in the Cartesian Fock basis (low orders, exact).

usage: cartesian.py N K [REF]

H = -(1/2) nabla^2 + (1/2) x.x + (g/24) (x.x)^2 - h x_1 in the basis |n_1..n_N) = prod_j (a_j+)^(n_j) |0> (norm
prod_j n_j!), with X_j = a_j + a_j+, W = (sum_j X_j^2)^2/96 and H0 - N/2 = sum_j n_j: no O(N) towers, no su(1,1)
algebra, no c_2. The ground state, u1 = (H - E0)^-1 X_1 psi, u2 = (H - E0)^-1 u1 and the reduced resolvent of b =
X_1 u1 are solved order by order with fractions.Fraction, and chi = S1/Npsi, W4 = 6 (S4/Npsi - S2 S1/Npsi^2),
Z = S1^2/(Npsi S3) as in on_series.cpp. Prints the coefficients of g^0..g^K; with REF (a .exact.txt, or a .json[.xz]
of on_series) compares them, exactly or to 418 digits (exit status 1 if they differ). The cost grows fast with N
and K: N = 4, K = 4 takes a few seconds, N = 2, K = 6 about as long."""
import decimal
import os
import sys
from fractions import Fraction as F
from math import factorial

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def _addto(d, s, c):
    if c:
        v = d.get(s, 0) + c
        if v:
            d[s] = v
        else:
            d.pop(s, None)


def compute(N, K):
    """{'E0': [...], 'chi': [...], 'W4': [...], 'Z': [...]}, coefficients of g^0..g^K as Fractions"""
    z0 = (0,) * N

    def x_j(v, j):
        out = {}
        for s, c in v.items():
            _addto(out, s[:j] + (s[j] + 1,) + s[j + 1:], c)
            if s[j]:
                _addto(out, s[:j] + (s[j] - 1,) + s[j + 1:], c * s[j])
        return out

    def x2(v):
        out = {}
        for j in range(N):
            for s, c in x_j(x_j(v, j), j).items():
                _addto(out, s, c)
        return out

    def w(v):
        return {s: c / 96 for s, c in x2(x2(v)).items()}

    def norm(s):
        p = 1
        for n in s:
            p *= factorial(n)
        return p

    def ip(a, b):
        if len(a) > len(b):
            a, b = b, a
        return sum(c * b[s] * norm(s) for s, c in a.items() if s in b)

    def lin(*terms):
        out = {}
        for coef, v in terms:
            for s, c in v.items():
                _addto(out, s, coef * c)
        return out
    E, psi = [F(N, 2)], [{z0: F(1)}]
    for k in range(1, K + 2):
        wp = w(psi[k - 1])
        E.append(wp.get(z0, F(0)))
        if k > K:
            break
        rhs = lin((-1, wp), *[(E[j], psi[k - j]) for j in range(1, k)])
        psi.append({s: c / sum(s) for s, c in rhs.items() if s != z0})

    def solve(src):
        """(H - E0) u = src, src orthogonal to |0) (odd in n_1)"""
        u = []
        for k in range(K + 1):
            rhs = lin((1, src[k]), *([(-1, w(u[k - 1]))] if k else []), *[(E[j], u[k - j]) for j in range(1, k + 1)])
            assert z0 not in rhs
            u.append({s: c / sum(s) for s, c in rhs.items()})
        return u
    xpsi = [x_j(p, 0) for p in psi]
    u1 = solve(xpsi)
    u2 = solve(u1)
    b = [x_j(u, 0) for u in u1]
    wr, beta = [], []
    for k in range(K + 1):                                   # the reduced resolvent of b, gauge w_0 = 0
        ww = w(wr[k - 1]) if k else {}
        beta.append(b[k].get(z0, F(0)) - ww.get(z0, F(0)))
        rhs = lin((1, b[k]), *[(-beta[j], psi[k - j]) for j in range(k + 1)], (-1, ww),
                  *[(E[j], wr[k - j]) for j in range(1, k + 1)])
        assert z0 not in rhs
        wr.append({s: c / sum(s) for s, c in rhs.items()})

    def cauchy(A, B):
        return [sum(ip(A[j], B[k - j]) for j in range(k + 1)) for k in range(K + 1)]

    def mul(a, b):
        return [sum(a[j] * b[k - j] for j in range(k + 1)) for k in range(K + 1)]

    def inv(a):
        r = [1 / a[0]]
        for k in range(1, K + 1):
            r.append(-sum(a[j] * r[k - j] for j in range(1, k + 1)) / a[0])
        return r
    npsi, s1, s2, s3 = cauchy(psi, psi), cauchy(xpsi, u1), cauchy(u1, u1), cauchy(u1, u2)
    s4 = [x - y for x, y in zip(cauchy(b, wr), mul(beta, cauchy(psi, wr)))]
    inp = inv(npsi)
    return {"E0": E[:K + 1], "chi": mul(s1, inp),
            "W4": [6 * (x - y) for x, y in zip(mul(s4, inp), mul(mul(s2, s1), mul(inp, inp)))],
            "Z": mul(mul(s1, s1), inv(mul(npsi, s3)))}


def compare(res, ref):
    """the names whose coefficients differ from REF (exactly for a .exact.txt, else to 418 digits)"""
    import compare as CMP
    bad = []
    if ref.endswith(".exact.txt"):
        other = CMP.read_exact(ref)
        for name, ser in res.items():
            if any(other[name][k] != v for k, v in enumerate(ser)):
                bad.append(name)
        return bad
    other = CMP.load_json(ref)
    with decimal.localcontext() as ctx:
        ctx.prec = 450
        for name, ser in res.items():
            for k, v in enumerate(ser):
                x = decimal.Decimal(v.numerator) / v.denominator
                if abs(x - decimal.Decimal(other[name][k])) > decimal.Decimal(10) ** -418 * abs(x):
                    bad.append(name)
                    break
    return bad


def main(argv):
    if len(argv) < 2:
        sys.exit(__doc__)
    N, K = int(argv[0]), int(argv[1])
    res = compute(N, K)
    for name, ser in res.items():
        print("N = %d  %-4s %s" % (N, name, " ".join(str(x) for x in ser)))
    if len(argv) > 2:
        bad = compare(res, argv[2])
        print("N = %d: E0, chi, W4, Z, orders 0..%d, %s %s" % (N, K, "equal to" if not bad else
              "DIFFERENT (%s) from" % ", ".join(bad), argv[2]))
        return 1 if bad else 0
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
