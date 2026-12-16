#!/usr/bin/env python3
# zerodim.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# The formulas of the expansion to two loops evaluated in zero dimensions (the exact checks), in exact rational arithmetic: the
# O(N) integral, whose only collective coordinates are the N-1 rotations, in the delta gauge and in Gaussian gauges
# with and without the Jacobian of the gauge map on the coset, through the closed forms (R1)-(R2) and through the
# brute-force transseries route with the exact bare series.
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
"""zerodim.py -- d = 0: the formulas against the exact d1(beta) = (3N^2-24)/16, d1(eta_phi2) = (3N^2-4N-32)/16.

usage: zerodim.py [--N 0,1,...,6] [--json OUT] [--quiet]

d = 0: Phi = 1, I_k = 1, A = 1/4, no translations; M = -2 (L = -1/2), M_T = 0, G0 = 1, K(0) = 1.  The rotations, with
gauge functions G_a = kappa <e_a(n) Phi|phi>:
  delta gauge (kappa -> infinity): xi_a = 0, L_T = 0, the same as polar coordinates;
  Gaussian gauge of weight kappa: L_T = 1/kappa^2 = tk (the transverse fluctuations are present and couple to the
  sources); the Faddeev-Popov factor is the generator-based determinant times the coset factor (|v|/v_N)^(N-2),
  v = int Phi phi, whose second-order term is the "coset" term of formula.unreduced.  d1 must not depend on tk.
Routes: formula.unreduced (no counterterm and MPR's, c1 = -(N+2), c2 = 2(N+2)), formula.reduced (the general-d
reduction, also with cbar1, cbar2 != 0), then the transseries engine on the exact bare series (any counterterm) and
the closed forms (R1)-(R2) (MPR's counterterm, with the beta3 the engine finds).  N = 0 by continuation.  The only
scheme is the test scheme (Z = 1 in d = 0).
"""
import os
import sys
from fractions import Fraction as Fr
from math import factorial

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import formula as F  # noqa: E402
import inputs as IN  # noqa: E402
import transseries as TS  # noqa: E402

NS = (0, 1, 2, 3, 4, 5, 6)
GAUGES = (Fr(0), Fr(1), Fr(4), Fr(1, 3))           # tk = 1/kappa^2 (0: the delta gauge)


def exact(N):
    """the exact d1 of beta and eta_phi2 in d = 0 (test scheme = paper scheme)"""
    return Fr(3 * N * N - 24, 16), Fr(3 * N * N - 4 * N - 32, 16)


def bare_series(N):
    """Gamma2(x), Gamma4(x) of the d = 0 O(N) integral without counterterm, exactly, through x^(P-1): the moments
    <(phi_1^2)^a> of exp(-phi^2/2 - x (phi^2)^2/4), expanded in x"""
    def dfact(n):
        r = 1
        while n > 1:
            r *= n
            n -= 2
        return r

    def rising(a, q):                               # (N/2 + a)_q
        r = Fr(1)
        for i in range(q):
            r *= Fr(N, 2) + a + i
        return r

    def mom(a):
        return [Fr((-1) ** k, 4 ** k * factorial(k)) * dfact(2 * a - 1) * 2 ** (2 * k) * rising(a, 2 * k)
                for k in range(TS.P)]
    Z0, M2, M4 = mom(0), mom(1), mom(2)
    iZ = TS.ps_inv(Z0)
    W2 = TS.ps_mul(M2, iZ)
    W4 = TS.ps_add(TS.ps_mul(M4, iZ), TS.ps_scal(TS.ps_mul(W2, W2), -3))
    g2 = TS.ps_inv(W2)
    return g2, TS.ps_scal(TS.ps_mul(W4, TS.ps_pow(g2, 4)), -1)


def with_counterterm(g2, g4, c1, c2, d=0):
    """Gamma2, Gamma4 with the mass counterterm dm2 = c1 g + c2 g^2 (rescaling to the unit mass)"""
    M2 = TS.ps([1, c1, c2])
    Mp = TS.ps_pow(M2, Fr(4 - d, 2))
    y = TS.ps_mul(TS.ps([0, 1]), TS.ps_inv(Mp))
    return TS.ps_mul(M2, TS.ps_compose(g2, y)), TS.ps_mul(Mp, TS.ps_compose(g4, y))


def integrals(tk):
    """every integral of formula.unreduced and formula.reduced in d = 0; tk = 1/kappa^2 (0: the delta gauge)"""
    L, G, t = Fr(-1, 2), Fr(1), Fr(tk)
    P = dict(A=Fr(1, 4), I1=Fr(1), I2=Fr(1), J1=Fr(0), H3=Fr(1))
    P.update(VLL=L * L - G * G, VLT=L * t - G * G, VTT=t * t - G * G, EL=L - G, ET=t - G,
             g_aa=L ** 3, g_ab=L * L * t, g_bb=L * t * t, g_aP=L * L, g_bP=L * t, g_aD=0, g_bD=0, g_PP=L, g_PD=0,
             g_DD=0, SunL=L ** 3, SunT=L * t * t, trB2=0, cTc=0, PTP=t, uA=L * L, uB=L * t, uP=L, uD=0,
             F2=L - G, F2T=t - G, x2A=0, x2B=0, x2P=0, x2D=0, Q2=0, Q2T=0)
    H, HT = L - G, t - G
    P.update(DH=H * L * H, DHT=H * L * HT, DTT=HT * L * HT, PH=H, KP=0, PT=HT, KT=0, SL=L ** 3 - 1, ST=L * t * t - 1,
             R=0, H2=H * H, HHT=H * HT, HT2=HT * HT, EH=H, EHT=HT, uPH=L * H, uPHT=L * HT, sH=0, sT=0)
    return P


def engine(N, P, R, g2, g4, ct):
    """d1 of beta and eta_phi2 (test scheme), their exponents b' and the perturbative beta3, by the engine"""
    d, A = 0, P["A"]
    w = F.ws(N, d, P, R)
    G2, G4 = with_counterterm(g2, g4, -(N + 2), 2 * (N + 2)) if ct else (g2, g4)
    C = [1, N + 2, -6 * (N + 2)] if ct else [1]
    b0 = Fr(N + 1, 2)
    r42 = Fr(3, N + 2) * P["I1"] ** 2
    dW2 = TS.Tr(A, b0, {0: Fr(1), 1: w["w2"]}, 1)
    dW4 = TS.Tr(A, b0, {-1: r42, 0: r42 * w["w4"]}, 0)
    res = TS.d1_all(d, Fr(N + 8, 6), G2, G4, C, dW2, dW4)
    (db, bb, pb), (de, be, _) = res[("test", "beta")], res[("test", "eta_phi2")]
    return dict(beta=db, eta_phi2=de, b_beta=bb, b_eta_phi2=be, beta3=pb[3], w=w)


def evaluate(N, tk):
    """every route for one N and one rotation gauge: {route: {beta, eta_phi2, ...}}"""
    g2, g4 = bare_series(N)
    P = integrals(tk)
    out = {}
    for label, ct, c1, c2 in (("no c.t.", False, 0, 0), ("MPR c.t.", True, -(N + 2), 2 * (N + 2))):
        R = F.unreduced(N, 0, P, Fr(c1), Fr(c2))
        cb1, cb2 = Fr(c1 + N + 2), Fr(c2 - 2 * (N + 2))     # c1 + (N+2) G0(0), c2 - 2(N+2) K(0)
        Rr = F.reduced(N, 0, P, cb1, cb2, s_r=tk)
        e = engine(N, P, R, g2, g4, ct)
        out["engine, " + label] = dict(beta=e["beta"], eta_phi2=e["eta_phi2"], b=e["b_beta"], b_eta_phi2=e["b_eta_phi2"],
                                       X=R["X"], w2=e["w"]["w2"], w4=e["w"]["w4"],
                                       reduced_equal=Rr["X"] == R["X"] and Rr["T1"] == R["T1"])
        if ct:
            cl = F.closed(N, 0, P, e["w"], F.bd(0), e["beta3"], Fr(0))
            out["closed, " + label] = dict(beta=cl["beta"], eta_phi2=cl["eta_phi2"], beta3=e["beta3"])
    if N >= 3 and tk != 0:
        Q = dict(P, PTP=Fr(0))                           # the naive generator-based Faddeev-Popov factor
        e = engine(N, Q, F.unreduced(N, 0, Q, Fr(-(N + 2)), Fr(2 * (N + 2))), g2, g4, True)
        out["engine, MPR c.t., no coset Jacobian"] = dict(beta=e["beta"], eta_phi2=e["eta_phi2"])
    return out


def compute(ns=NS):
    """{N: {tk: evaluate(N, tk)}} (one gauge for N = 1, which has no rotations)"""
    return {N: {tk: evaluate(N, tk) for tk in (GAUGES if N != 1 else GAUGES[:1])} for N in ns}


def report(res):
    """(text, ok, JSON-able summary)"""
    L, ok, js = [], True, {}
    L.append("d = 0, O(N): d1 of beta and eta_phi2 (exact rationals), collective coordinates for the N-1 rotations")
    for N, byg in res.items():
        xb, xe = exact(N)
        L.append("N = %d   exact (3N^2-24)/16 = %s, (3N^2-4N-32)/16 = %s" % (N, xb, xe))
        js[str(N)] = {}
        for tk, routes in byg.items():
            L.append("   %s" % ("delta gauge" if tk == 0 else "Gaussian gauge, 1/kappa^2 = %s" % tk))
            js[str(N)][str(tk)] = {}
            for route, r in routes.items():
                extra = ""
                if "X" in r:
                    extra = "   X %s, w2 %s, w4 %s; Gamma(k+%s); reduced form equal: %s" % (
                        r["X"], r["w2"], r["w4"], r["b"], "yes" if r["reduced_equal"] else "NO")
                    ok &= r["reduced_equal"] and r["b"] == Fr(N + 5, 2) and r["b_eta_phi2"] == Fr(N + 5, 2)
                if "coset" in route:
                    want = (xb - Fr((N - 1) * (N - 2), 8) * tk, xe - Fr((N - 1) * (N - 2), 8) * tk)
                    good = (r["beta"], r["eta_phi2"]) == want
                    extra = "   = exact - (N-1)(N-2)/(8 kappa^2): %s" % ("yes" if good else "NO")
                else:
                    good = (r["beta"], r["eta_phi2"]) == (xb, xe)
                ok &= good
                L.append("      %-38s %8s %8s%s" % (route, r["beta"], r["eta_phi2"], extra))
                js[str(N)][str(tk)][route] = {"beta": str(r["beta"]), "eta_phi2": str(r["eta_phi2"])}
    L.append("ALL EXACT" if ok else "MISMATCH")
    return "\n".join(L) + "\n", ok, js


def main(argv):
    ns, out, quiet = NS, None, False
    it = iter(argv)
    for x in it:
        if x == "--N":
            ns = tuple(int(t) for t in next(it).split(","))
        elif x == "--json":
            out = next(it)
        elif x == "--quiet":
            quiet = True
        else:
            raise SystemExit(__doc__)
    text, ok, js = report(compute(ns))
    if out:
        IN.write_json(out, {"_comment": "d1 of beta and eta_phi2 in d = 0 (exact rationals), per N, per rotation gauge "
                                        "(1/kappa^2; 0 = delta), per route; written by instanton/zerodim.py",
                            "N": js, "all_exact": ok})
    if not quiet:
        sys.stdout.write(text)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
