#!/usr/bin/env python3
# d0direct4.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# The d = 0 O(N) integral with a source by the direct Laplace method around its saddle, in exact rationals: the
# discontinuities of the free energy, W2 and W4 to relative order t^4, the independent reference of the generated
# expansion in d = 0.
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
"""d0direct4.py -- d0direct3.py with c5 and the fourth order returned.  d = 0: the discontinuities of the O(N)
integral with a source, by the direct Laplace method (exact rationals), independently of the expansion around the
instanton.

Z(h) = int d^N phi exp(-(1 + dm2) phi^2/2 - (g/4) (phi.phi)^2 + h phi_1),  g = -t,  dm2 = c1 g + c2 g^2 + c3 g^3
+ c4 g^4 + c5 g^5.
Polar coordinates: the angular integral is exact, int dOmega e^(h r n_1) = Omega sum_k (h r)^(2k)/(2k)! mu_2k,
mu_2k = <n_1^2k> = prod_{j<k} (2j+1)/(N+2j); the radial moments R_m = int_0^inf dr r^m e^(-S(r)) are
  perturbative:   R^p_m = (1/2) sum_j (t/4)^j/j! Gamma(alpha+2j) (2/(1+dm2))^(alpha+2j),   alpha = (m+1)/2,
  discontinuity:  Im R_m ~ (1+dm2)^(alpha-1) t^(1/2-alpha) e^(-(1+dm2)^2/(4t)) sum_j C(alpha-1,2j) (-1)^j (2j-1)!!
                           (2t)^j (1+dm2)^(-2j)
(Laplace method at the saddle s = r^2 = (1+dm2)/t, exact to every order; the common constants are dropped).  Then
Im ln Z(h) = Im Z(h)/Z_pert(h) and, normalised to their leading terms,
  Im ln Z(0)  ~ t^(-(N-1)/2) e^(-1/4t) [1 + F1 t + F2 t^2 + ...],    X1 = F1, X2 = F2 - F1^2/2 (connected parts)
  Im W2       ~ ... [1 + w2_1 t + w2_2 t^2 + ...],   Im W4 ~ ... [1 + w4_1 t + w4_2 t^2 + ...].
usage: d0direct4.py  (prints a table for N = 1..6, no counterterm and MPR's)
"""
import sys
from fractions import Fraction as Fr

sys.dont_write_bytecode = True
import series as S  # noqa: E402


def binom(x, n):
    r = Fr(1)
    for i in range(n):
        r *= (x - i)
    for i in range(1, n + 1):
        r /= i
    return r


def dfact(n):
    r = 1
    while n > 1:
        r *= n
        n -= 2
    return r


def poch(a, n):
    r = Fr(1)
    for i in range(n):
        r *= a + i
    return r


def direct(N, c1=0, c2=0, c3=0, c4=0, c5=0):
    """{'F': [1, F1, ..., F4], 'X1', ..., 'X4', 'w2': [1, w2_1, ..., w2_4], 'w4': [1, w4_1, ..., w4_4]} (exact)"""
    K = S.K
    c1, c2, c3, c4, c5 = Fr(c1), Fr(c2), Fr(c3), Fr(c4), Fr(c5)
    dl = S.ps([0, -c1, c2, -c3, c4, -c5])                   # dm2 as a series in t
    od = S.add(S.ps([1]), dl)                       # 1 + dm2
    a0 = Fr(N, 2)

    def Sa(alpha):
        out = S.ps([0])
        for j in range(K):
            term = S.tpow(S.scal(S.powr(od, -2 * j), binom(alpha - 1, 2 * j) * (-1) ** j * dfact(2 * j - 1) * 2 ** j), j)
            out = S.add(out, term)
        return out

    q = S.add(S.scal(dl, 2), S.mul(dl, dl))         # 2 dm2 + dm2^2 = (1+dm2)^2 - 1
    q = S.shift_down(q)                             # /t
    q = S.scal(q, Fr(1, 4))
    q[0] = Fr(0)                                    # the constant e^(c1/2) is dropped
    E = S.exp(S.scal(q, -1))

    def Rp(k):                                      # R^p_(N-1+2k) / ((1/2) Gamma(a0) 2^a0)
        out = S.ps([0])
        for j in range(K):
            c = Fr(1, 4 ** j) / poch(1, j) * poch(a0, k + 2 * j) * 2 ** (k + 2 * j)
            out = S.add(out, S.tpow(S.scal(S.powr(od, -(a0 + k + 2 * j)), c), j))
        return out

    S0 = Sa(a0)
    Rp0 = Rp(0)
    F = S.div(S.mul(S.mul(S.powr(od, a0 - 1), E), S0), Rp0)
    F = S.scal(F, 1 / F[0])
    tr1 = S.div(S.mul(od, Sa(a0 + 1)), S0)                       # t rho_1
    tr2 = S.div(S.mul(S.mul(od, od), Sa(a0 + 2)), S0)            # t^2 rho_2
    p1 = S.div(Rp(1), Rp0)
    p2 = S.div(Rp(2), Rp0)
    W2 = S.mul(F, S.sub(tr1, S.tpow(p1, 1)))
    r = Fr(2 * (N + 2), N)
    inner = S.sub(S.sub(tr2, S.scal(S.sub(S.tpow(S.mul(tr1, p1), 1), S.tpow(S.mul(p1, p1), 2)), r)), S.tpow(p2, 2))
    W4 = S.mul(F, inner)
    lf = S.log(F)
    return {"F": F[:5], "X1": lf[1], "X2": lf[2], "X3": lf[3], "X4": lf[4], "w2": [x / W2[0] for x in W2[:5]],
            "w4": [x / W4[0] for x in W4[:5]], "lnF": lf[:5]}


if __name__ == "__main__":
    for ct in ("none", "MPR"):
        print("counterterm:", ct)
        for N in range(1, 7):
            c1, c2 = (0, 0) if ct == "none" else (-(N + 2), 2 * (N + 2))
            r = direct(N, c1, c2)
            print("  N=%d  X1 %-10s X2 %-12s w2 %-10s %-14s w4 %-10s %-14s" % (
                N, r["X1"], r["X2"], r["w2"][1], r["w2"][2], r["w4"][1], r["w4"][2]))
