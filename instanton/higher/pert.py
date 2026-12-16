#!/usr/bin/env python3
# pert.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# The perturbative input of the engine in d = 3: the zero-momentum Gamma2, Gamma4 and dGamma^(2)/dp^2 = 1/Z of the
# theory with the counterterm of Malatesta, Parisi and Rizzo as series in its bare coupling, reconstructed from the
# renormalisation-group functions of the paper scheme (the ten-loop coefficients) and the exact dm0^2/dmu^2; in d = 1
# the same reconstruction returns the exact series of the oscillator (a library; 'pert.py test' runs that check).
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
"""pert.py -- the perturbative input of the engine (engine.py) in d = 3, the zero-momentum
Gamma2, Gamma4, dGamma^(2)/dp^2 = 1/Z of the theory with MPR's counterterm as series in its bare coupling x = g,
reconstructed from the RG functions of the paper scheme (ReBar's series/generated/coefficients.json) and the exact
dm0^2/dmu^2.

At fixed bare coupling g0, with mu the mass parameter of MPR's action (m0^2 = mu^2 + c1(mu) g + c2(mu) g^2, c1 =
-(N+2) G0(0), c2 = 2(N+2) K(0), c3 = 0), x = g/mu^eps, Gamma2 = mu^2 G(x), Z = Z(x), ubar = U(x) (the paper scheme
ubar = n_k Z^2 Gamma4/m^eps, m^2 = Z Gamma2), every RG function is a function of x through
  beta(U) = -eps x U'/R,  eta(U) = -eps x (ln Z)'/R,  eta_phi2(U) = eps x (ln Gamma21)'/R,
  R = 1 - (eps/2) x (ln Z G)',  Gamma21 = dGamma2/dm0^2 = (G - (eps/2) x G')/C,  C = dm0^2/dmu^2,
the definitions of transseries.functions.  Given beta, eta, eta_phi2 to some order and C, these fix G, Z and U order by
order (U = u1 x + ..., u1 = 6 n_k).  In d = 3 (eps = 1)
  C = 1 - (N+2) x dG0(0)/dmu^2 + 2(N+2) x^2 dK(0)/dmu^2 = 1 + (N+2) x/(8 pi) - (N+2) x^2/(16 pi^2)   (exact),
from dG0(0)/dmu^2 = -int_p (p^2+1)^-2 = -1/(8 pi), dK(0)/dmu^2 = 3 int G0^2 dG0/dmu^2 = -1/(32 pi^2) (UV finite).
In d = 1 the same procedure applied to the exact RG series of the oscillator must give back the exact MPR series (test()).

usage: pert.py test     (d = 1, N = 1..4: reconstruction vs the exact series)
"""
import math
import os
import sys
from fractions import Fraction as Fr

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import engine as E  # noqa: E402
import inputs as IN  # noqa: E402
from engine import TS  # noqa: E402


def series_eval(c, U):
    """sum_n c[n] U^n (c a dict n -> coefficient, U a power series with U[0] = 0)"""
    out = [0] * TS.P
    pw = [1] + [0] * (TS.P - 1)
    for n in range(1, TS.P):
        pw = TS.ps_mul(pw, U)
        if n in c:
            out = [a + c[n] * b for a, b in zip(out, pw)]
    return out


def ps_log(a):
    """ln a for a[0] = 1"""
    da = TS.ps_deriv(a)
    q = TS.ps_mul(da, TS.ps_inv(a))
    return [0] + [q[n - 1] / n for n in range(1, TS.P)]


def ps_div_x(a):
    assert a[0] == 0
    return a[1:] + [0]


def reconstruct(d, N, beta, eta, etap, C, nk, one=1, iters=None):
    """(G, Gamma4, Gamma2p = 1/Z) as lists of P coefficients; beta, eta, etap: {n: coefficient of ubar^n}"""
    P = TS.P
    eps = 4 - d
    u1 = 6 * nk
    zero = 0 * one
    G = [one] + [zero] * (P - 1)
    Z = [one] + [zero] * (P - 1)
    U = [zero, u1 * one] + [zero] * (P - 2)
    Cs = TS.ps(C)
    for it in range(iters or P + 2):
        lnZG = ps_log(TS.ps_mul(Z, G))
        R = TS.ps_add([one] + [zero] * (P - 1), TS.ps_scal(TS.ps_xmul(TS.ps_deriv(lnZG)), -eps * one / 2))
        # x U' = -beta(U) R / eps: order n gives n U_n = [-beta R/eps]_n, the term U_n itself appearing as U_n
        rhs = TS.ps_scal(TS.ps_mul(series_eval(beta, U), R), -one / eps)
        Un = [zero, u1 * one]
        for n in range(2, P):
            # [-beta R/eps]_n = U_n + (the rest); the linear term -beta_1 U/eps * R_0 = U
            rest = rhs[n] - U[n]
            Un.append(rest / (n - 1))
        U = Un
        # (ln Z)' = -eta(U) R/(eps x)
        lz = TS.ps_scal(ps_div_x(TS.ps_mul(series_eval(eta, U), R)), -one / eps)
        lnZ = [zero] + [lz[n - 1] / n for n in range(1, P)]
        Z = TS.ps_exp(lnZ)
        # (ln Gamma21)' = etap(U) R/(eps x); Gamma21 = (G - (eps/2) x G')/C
        lg = TS.ps_scal(ps_div_x(TS.ps_mul(series_eval(etap, U), R)), one / eps)
        lnG21 = [zero] + [lg[n - 1] / n for n in range(1, P)]
        G21 = TS.ps_mul(TS.ps_exp(lnG21), Cs)
        # G - (eps/2) n G_n x^n = G21_n: G_n = G21_n/(1 - eps n/2)
        # in d = 3 the x^2 term of Gamma2 does not enter Gamma21 (mu^2 x^2 is mu-independent): Gamma2 = 1 + O(x^3)
        # with MPR's counterterm (c1 removes the tadpoles, c2 the zero-momentum sunset), and the x^2 term of
        # Gamma21 C must vanish (a check of eta_phi2 at two loops against C)
        G = []
        resid = 0
        for n in range(P):
            den = 1 - eps * n * one / 2
            if den == 0:
                G.append(zero)
                resid = G21[n]
            else:
                G.append(G21[n] / den)
    reconstruct.resid = resid
    m2 = TS.ps_mul(Z, G)
    # Gamma4 = U m^eps / (nk Z^2)
    G4 = TS.ps_scal(TS.ps_mul(TS.ps_mul(U, TS.ps_pow(m2, Fr(eps, 2) if isinstance(one, Fr) else eps / 2)),
                              TS.ps_pow(Z, -2)), one / nk)
    return G, G4, TS.ps_inv(Z)


def rg_series(d, nk, g2, g4, C, g2p):
    """beta, eta_phi2, eta (paper scheme) in ubar from the bare series, by transseries.functions (perturbative parts)"""
    dummy = TS.Tr(Fr(1), Fr(1), {0: Fr(1)}, 2)
    fs = TS.functions(d, nk, g2, g4, C, dummy, dummy, g2p, dummy)
    U, beta, etap, eta = fs["paper"]
    Xp = TS.ps_revert(U.p)
    out = {}
    for name, F in (("beta", beta), ("eta_phi2", etap), ("eta", eta)):
        s = TS.ps_compose(F.p, Xp)
        out[name] = {n: s[n] for n in range(1, TS.P) if s[n] != 0}
    return out


def test():
    """d = 1, the exact series of the oscillator: RG series -> reconstruction -> the same series"""
    import oscillator as OS
    TS.P = 8
    worst = 0
    for N in (1, 2, 3, 4):
        o = OS.series(N, TS.P - 1)
        g2, g4, g2p = o["g2"], o["g4"], o["g2p"]
        g2, g4, g2p, C = E.counterterm_series(1, Fr(-(N + 2), 2), Fr(N + 2, 6), g2, g4, g2p)
        nk = Fr(N + 8, 24)
        rg = rg_series(1, nk, g2, g4, C, g2p)
        # C from the derivative of the counterterm graphs (as in d = 3): dG0(0)/dmu^2 = -1/4, dK(0)/dmu^2 = -1/6
        Cd = [Fr(1), Fr(N + 2, 4), -Fr(N + 2, 3)]
        assert TS.ps(Cd) == TS.ps(C), (Cd, C)
        G, G4, G2p = reconstruct(1, N, rg["beta"], rg["eta"], rg["eta_phi2"], Cd, nk, one=Fr(1))
        dev = max(abs(a - b) for x, y in ((G, g2), (G4, g4), (G2p, g2p)) for a, b in zip(x, TS.ps(y)))
        # with MPR's counterterm Gamma2 = 1 + O(x^3): the x and x^2 terms of the exact series vanish, what the d = 3
        # branch of reconstruct() assumes (G_2 = 0), never taken in d = 1
        worst = max(worst, dev, abs(TS.ps(g2)[1]), abs(TS.ps(g2)[2]))
        print("d = 1, N = %d: reconstructed Gamma2, Gamma4, Gamma2p - exact series: max %s; the x, x^2 terms of the "
              "exact Gamma2: %s, %s" % (N, float(dev), TS.ps(g2)[1], TS.ps(g2)[2]))
        print("   Gamma2  %s" % [str(x) for x in G[:5]])
        print("   Gamma4  %s" % [str(x) for x in G4[:5]])
        print("   Gamma2p %s" % [str(x) for x in G2p[:5]])
    return worst


def d3_input(N, P=8, orders=None):
    """(g2, g4, g2p, C, nk, rg) in d = 3 from coefficients.json; orders: max order of each RG function used"""
    js = IN.coefficients()["coefficients"]
    orders = orders or {"beta": 4, "eta": 3, "eta_phi2": 3}
    rg = {}
    for f in ("beta", "eta", "eta_phi2"):
        rg[f] = {int(n): v["N"][str(N)][0] for n, v in js[f].items() if int(n) <= orders[f]}
    nk = (N + 8) / (48 * math.pi)
    C = [1.0, (N + 2) / (8 * math.pi), -(N + 2) / (16 * math.pi ** 2)]
    TS.P = P
    G, G4, G2p = reconstruct(3, N, rg["beta"], rg["eta"], rg["eta_phi2"], C, nk, one=1.0)
    return G, G4, G2p, C, nk, rg


if __name__ == "__main__":
    if sys.argv[1:] == ["test"]:
        test()
        for N in range(5):
            G, G4, G2p, C, nk, rg = d3_input(N)
            print("d = 3, N = %d: Gamma2 %s   (x^2 term of Gamma21 C: %.1e)" % (N, ["%.6g" % x for x in G[:5]],
                                                                         reconstruct.resid))
            print("              Gamma4 %s" % ["%.10g" % x for x in G4[:5]])
            print("              Gamma2p %s" % ["%.6g" % x for x in G2p[:5]])
