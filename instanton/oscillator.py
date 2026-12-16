#!/usr/bin/env python3
# oscillator.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# The perturbative input of the d = 1 evaluation: the bare zero-momentum functions of the O(N) anharmonic
# oscillator H = p^2/2 + r^2/2 + (x/4) r^4 (MPR's x = g0/6, unit mass, no counterterm) as exact rational power
# series in x, by Rayleigh-Schroedinger perturbation theory in the su(1,1) towers of the N-dimensional oscillator.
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
"""oscillator.py -- exact low orders of Gamma2, Gamma4 and dGamma^(2)/dp^2 of the d = 1 O(N) oscillator.

usage: oscillator.py [K]      (prints the series of N = 1..4 through x^K, default 4)

Unnormalised bases of the towers (K+ = a+.a+/2, K- = a.a/2, K0 = (a+.a + N/2)/2, r^2 = K+ + K- + 2 K0, H0 = 2 K0):
  tower 0 (l = 0):            e_n = K+^n |0>,                    lowest weight k0 = N/4
  tower 1 (l = 1, comp. 1):   f_n = K+^n a1+ |0>,                k1 = (N+2)/4
  tower 2 (l = 2, comp. 11):  g_n = K+^n (a1+^2 - (2/N) K+) |0>, k2 = (N+4)/4 (norm 2(N-1)/N)
with K- K+^n |k> = n (2k + n - 1) K+^(n-1) |k> and X = sqrt2 x1 = a1 + a1+: X e_n = f_n + n f_(n-1),
X f_n = (1 + 2n/N) e_n + (2/N) e_(n+1) + n g_(n-1) + g_n.  With u1 = R X psi, u2 = R u1, w = R X u1 (gauge w_0 = 0),
S1 = <X psi|u1>, S2 = <u1|u1>, S3 = <u1|u2>, S4 = <b|w> - beta <psi|w> (b = X u1) and Npsi = <psi|psi>:
W2 = S1/Npsi, W4 = 6 (S4/Npsi - S1 S2/Npsi^2), dW2/dp^2 = -S3/Npsi.
"""
import sys
from fractions import Fraction as Fr


def series(N, K):
    """{E, W2, W4, W2p, g2, g4, g2p}: exact coefficients of x^0 .. x^K (E: the ground-state energy)"""
    N = Fr(N)
    tk = [N / 2, (N + 2) / 2, (N + 4) / 2]          # 2k of the towers
    gap = [0, 1, 2]                                  # 2(k_T - k0): H0 - E0 = 2n + gap
    norm0 = [Fr(1), Fr(1), 2 * (N - 1) / N]
    D = 2 * K + 6                                    # size of a tower

    def nu(T, n):
        r = norm0[T]
        for j in range(1, n + 1):
            r *= j * (tk[T] + j - 1)
        return r
    NU = [[nu(T, n) for n in range(D + 2)] for T in range(3)]

    def r2(T, c):
        out = [Fr(0)] * D
        for n in range(D):
            v = (tk[T] + 2 * n) * c[n]
            if n > 0:
                v += c[n - 1]
            if n + 1 < D:
                v += (n + 1) * (tk[T] + n) * c[n + 1]
            out[n] = v
        return out

    def V(T, c):
        return [x / 4 for x in r2(T, r2(T, c))]

    def add(a, b, s=1):
        return [x + s * y for x, y in zip(a, b)]

    def scal(a, s):
        return [s * x for x in a]

    def dot(T, a, b):
        return sum(x * y * NU[T][n] for n, (x, y) in enumerate(zip(a, b)))

    def X01(c):                                      # tower 0 -> tower 1
        return [c[n] + ((n + 1) * c[n + 1] if n + 1 < D else 0) for n in range(D)]

    def X1(c):                                       # tower 1 -> (tower 0, tower 2)
        c0 = [(1 + 2 * n / N) * c[n] + ((2 / N) * c[n - 1] if n > 0 else 0) for n in range(D)]
        c2 = [c[n] + ((n + 1) * c[n + 1] if n + 1 < D else 0) for n in range(D)]
        return c0, c2

    # the ground state
    psi = [[Fr(1)] + [Fr(0)] * (D - 1)]
    E = [N / 2]
    for k in range(1, K + 1):
        Vp = V(0, psi[k - 1])
        E.append(Vp[0])
        rhs = scal(Vp, -1)
        for j in range(1, k + 1):
            rhs = add(rhs, psi[k - j], E[j])
        psi.append([Fr(0)] + [rhs[n] / (2 * n) for n in range(1, D)])

    def resolvent(T, src, gauge0=False):
        """solves (H - E) w = src order by order in tower T; in tower 0 with the gauge w_0 = 0, returning the
        multiplier beta of psi (src - beta psi)"""
        w, beta = [], []
        for k in range(K + 1):
            rhs = list(src[k])
            if k > 0:
                rhs = add(rhs, V(T, w[k - 1]), -1)
            for j in range(1, k + 1):
                rhs = add(rhs, w[k - j], E[j])
            if gauge0:
                beta.append(rhs[0])                  # the 0 component: beta_k (psi_m[0] = delta_m0)
                for j in range(k + 1):
                    rhs = add(rhs, psi[k - j], -beta[j])
                assert rhs[0] == 0
                w.append([Fr(0)] + [rhs[n] / (2 * n + gap[T]) for n in range(1, D)])
            else:
                w.append([rhs[n] / (2 * n + gap[T]) for n in range(D)])
        return w, beta

    Xpsi = [X01(p) for p in psi]
    u1, _ = resolvent(1, Xpsi)
    u2, _ = resolvent(1, u1)
    b0, b2 = [], []
    for c in u1:
        c0, c2 = X1(c)
        b0.append(c0)
        b2.append(c2)
    w0, beta = resolvent(0, b0, gauge0=True)
    w2, _ = resolvent(2, b2)

    def sprod(T, a, b):                              # the series of <a|b>
        return [sum(dot(T, a[i], b[k - i]) for i in range(k + 1)) for k in range(K + 1)]

    def smul(a, b):
        return [sum(a[i] * b[k - i] for i in range(k + 1)) for k in range(K + 1)]

    def sinv(a):
        out = [1 / a[0]]
        for k in range(1, K + 1):
            out.append(-sum(a[i] * out[k - i] for i in range(1, k + 1)) / a[0])
        return out
    Np = sprod(0, psi, psi)
    S1 = sprod(1, Xpsi, u1)
    S2 = sprod(1, u1, u1)
    S3 = sprod(1, u1, u2)
    S4 = [x - y + z for x, y, z in zip(sprod(0, b0, w0), smul(beta, sprod(0, psi, w0)), sprod(2, b2, w2))]
    assert smul(sprod(0, psi, b0), sinv(Np)) == beta, "the multiplier beta is not <psi|b>/<psi|psi>"
    iN = sinv(Np)
    W2 = smul(S1, iN)
    W4 = [6 * (a - b) for a, b in zip(smul(S4, iN), smul(smul(S1, S2), smul(iN, iN)))]
    W2p = [-x for x in smul(S3, iN)]
    g2 = sinv(W2)
    g4 = [-x for x in smul(W4, smul(smul(g2, g2), smul(g2, g2)))]
    g2p = [-x for x in smul(W2p, smul(g2, g2))]
    return dict(E=E, W2=W2, W4=W4, W2p=W2p, g2=g2, g4=g4, g2p=g2p)


def main(argv):
    K = int(argv[0]) if argv else 4
    for N in (1, 2, 3, 4):
        s = series(N, K)
        print("N = %d" % N)
        for k in ("E", "g2", "g4", "g2p"):
            print("   %-4s %s" % (k, "  ".join(str(x) for x in s[k])))


if __name__ == "__main__":
    main(sys.argv[1:])
