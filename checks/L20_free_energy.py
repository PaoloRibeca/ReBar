#!/usr/bin/env python3
# L20_free_energy.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# Check L20: the large-order corrections of the free energy, the formula of the d_n with Atilde = A and b = (d + N - 3)/2, reproduce
# the large-order behaviour of the ground-state energy of the O(N) anharmonic oscillator (d = 1) to three orders.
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
"""L20 -- d = 1: d_1..d_3 of the free energy from the formula of the d_n against the exact series of the ground-state energy.

Claim (the comparison with MPR): with omega_n the relative corrections of the
discontinuity of the free energy (the exact series of the vacuum part, data/d3-targets-d1.json: X order 1 and 2, the
third order of E0), the formula of the d_n with Atilde = A = 4/3 and b = (d + N - 3)/2 (the zero modes of the d translations and N - 1
rotations; d = 1) gives d_1, d_2, d_3 equal to those of the exact ground-state energy E0 of the O(N) anharmonic
oscillator at N = 1..4 (data/exact-d1-N*-K250.json.xz, 250 orders), extracted by solving r_(k+1) - q_k r_k = 0 with
r_k = 1 + sum_(n<=8) d_n k^-n and q_k = E_(k+1)/(-a (k + b + 1) E_k) on k = 230..237 (a = 1/8 in the files' coupling,
E_(k+1)/E_k -> -(k + b + 1)/8; the d_n do not depend on its scale).  At N = 1, d_1 = -95/72 (Bender and Wu).
The leading term (the leading term of the free energy, the leading term of the free energy): in d = 1, without counterterm, the determinants are
D_L = R_L Omega_R^L e^-6 = -1/12 and D_T = R_T Omega_R^T e^-2 = 1/4 (R_L = 5/12, R_T = 3/4, Omega_R^L = -e^6/5,
Omega_R^T = e^2/3), and Im E = -K (-g)^(-N/2) e^(A/g) with A = 4/3 and
K = [pi^(N/2)/Gamma(N/2)] 3^((N-1)/2) (A/(2 pi))^(N/2) 12^(1/2) 2^(N-1); in the coupling g0 = 6 g of the files the
dispersion relation gives E_k = (-1)^(k+1) (K 6^(N/2)/pi) Gamma(k + N/2) 8^-(k + N/2) [1 + sum d_n/k^n].
PASS: |d_n(the formula of the d_n) - d_n(exact)| <= 1e-8, 1e-5, 1e-3 relative for n = 1, 2, 3 (the extrapolation, not the formula,
limits the last two), d_1 = -95/72 at N = 1 to 1e-12, and at k = 240 the exact coefficient divided by this leading
term and by 1 + sum_(n<=8) d_n/k^n (the d_n extracted from the series) is 1 to 1e-10, N = 1..4.
"""
import json
import lzma
import os
import sys
from decimal import Decimal as D, getcontext

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

sys.path.insert(0, os.path.join(C.ROOT, "instanton"))
import formula as FO  # noqa: E402

getcontext().prec = 120
CLAIM = ("d = 1: d_1..d_3 of the free energy from the formula of the d_n with b = (d + N - 3)/2 equal those of the exact series of "
         "the ground-state energy of the O(N) anharmonic oscillator, N = 1..4, and the closed form of the leading term "
         "(the leading term of the free energy) gives its leading large-order behaviour")
PI = D("3.141592653589793238462643383279502884197169399375105820974944592307816406286208998628034825342117067982148086513282306647")
TOL_LEAD = D("1e-10")


def gamma_half(n2):
    """Gamma(n2/2) for an integer n2 >= 1"""
    if n2 % 2 == 0:
        g = D(1)
        for j in range(1, n2 // 2):
            g *= j
        return g
    g, x = PI.sqrt(), D(1) / 2
    for _ in range((n2 - 1) // 2):
        g *= x
        x += 1
    return g


def leading(N, k):
    """the leading term of E_k in the coupling of the files, from the leading term of the free energy in d = 1 (see the docstring)"""
    At = D(4) / 3
    K = (PI ** (D(N) / 2) / gamma_half(N)) * D(3) ** (D(N - 1) / 2) * (At / (2 * PI)) ** (D(N) / 2) * D(12).sqrt() * D(2) ** (N - 1)
    return (-1) ** (k + 1) * (K * D(6) ** (D(N) / 2) / PI) * gamma_half(2 * k + N) * D(8) ** (-(D(k) + D(N) / 2))
TOL = (D("1e-8"), D("1e-5"), D("1e-3"))


def exact_dn(E, a, b, ks, M=8):
    """d_1..d_M from the ratios of the exact coefficients on the window ks"""
    rows, rhs = [], []
    for k in ks:
        q = E[k + 1] / (-a * (k + b + 1) * E[k])
        rows.append([D(k + 1) ** -n - q * D(k) ** -n for n in range(1, M + 1)])
        rhs.append(q - 1)
    n = len(rows)
    A = [r[:] + [v] for r, v in zip(rows, rhs)]
    for c in range(n):
        p = max(range(c, n), key=lambda i: abs(A[i][c]))
        A[c], A[p] = A[p], A[c]
        for i in range(n):
            if i != c:
                f = A[i][c] / A[c][c]
                A[i] = [x - f * y for x, y in zip(A[i], A[c])]
    return [A[i][n] / A[i][i] for i in range(n)]


def main():
    print(CLAIM)
    T = json.load(open(os.path.join(C.ROOT, "instanton", "data", "d3-targets-d1.json")))
    At, a = D(4) / 3, D(1) / 8
    ok, worst, worst_lead = True, [D(0)] * 3, D(0)
    for N in (1, 2, 3, 4):
        b = (D(1) + N - 3) / 2
        w1 = D(T["second"][str(N)]["X"]["order1"])
        w2 = D(T["second"][str(N)]["X"]["order2"])
        w3 = D(T["third"][str(N)]["w"]["E0"][2])
        dn = FO.free_energy_dn(At, b, w1, w2, w3)       # the function of instanton/formula.py that paper.py uses
        with lzma.open(os.path.join(C.ROOT, "instanton", "data", "exact-d1-N%d-K250.json.xz" % N), "rt") as fh:
            E = [D(x) for x in json.load(fh)["E0"]]
        ex = exact_dn(E, a, b, range(230, 238))
        rel = [abs(x - y) / abs(y) for x, y in zip(dn, ex[:3])]
        worst = [max(u, v) for u, v in zip(worst, rel)]
        good = all(r <= t for r, t in zip(rel, TOL))
        ok = ok and good
        print("  N = %d, b = %s: the formula of the d_n d1 %.12f d2 %.10f d3 %.8f; exact series %.12f %.10f %.8f; relative %.1e %.1e %.1e %s"
              % (N, b, dn[0], dn[1], dn[2], ex[0], ex[1], ex[2], rel[0], rel[1], rel[2], "" if good else "FAIL"))
        k = 240
        amp = abs(E[k] / leading(N, k) / (1 + sum(ex[n] / D(k) ** (n + 1) for n in range(8))) - 1)
        worst_lead = max(worst_lead, amp)
        ok = ok and amp <= TOL_LEAD
        print("  N = %d: E_%d / [leading term of the leading term of the free energy x (1 + sum d_n/k^n)] - 1 = %.1e %s"
              % (N, k, amp, "" if amp <= TOL_LEAD else "FAIL"))
        if N == 1:
            bw = abs(dn[0] + D(95) / 72)
            print("  N = 1: d1 + 95/72 = %.1e (Bender and Wu)" % bw)
            ok = ok and bw < D("1e-12")
    C.verdict("L20", ok, "d1..d3 of the free energy, the formula of the d_n with b = (d + N - 3)/2, against the exact ground-state "
              "energy at N = 1..4: largest relative differences %.1e, %.1e, %.1e; d1 = -95/72 at N = 1; the leading "
              "term of the leading term of the free energy to %.0e" % (worst[0], worst[1], worst[2], worst_lead))


if __name__ == "__main__":
    main()
