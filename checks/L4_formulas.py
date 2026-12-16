#!/usr/bin/env python3
# L4_formulas.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# Check L4: the formulas of the expansion to two loops reproduce the exact results in zero and one dimensions.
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
"""L4 -- the formulas of the expansion around the instanton reproduce the exact results in d = 0 and d = 1.

Claim (the exact checks and the comparison with MPR):
  d = 0: for N = 0..6 the formulas give, as exact rationals, d1(beta) = (3N^2-24)/16 and d1(eta_phi2) =
  (3N^2-4N-32)/16, in the delta gauge of the rotations and in Gaussian gauges (1/kappa^2 = 1, 4, 1/3) with the
  Jacobian of the gauge map on the coset; without it they are off by exactly -(N-1)(N-2)/(8 kappa^2);
  d = 1: with the stored integrals of the instanton in four gauges the formulas reproduce the d1 of the exact
  250-order series of the O(N) oscillator for N = 1..4, all five functions (beta, eta_phi2, eta in the paper scheme,
  beta, eta_phi2 in the test scheme), to about 1e-13, and the closed forms of the exact checks (to the uncertainty of the
  extraction); X = (3N^2-38N-84)/96 with the counterterm, F2T = 1 - pi^2/4 - 7 zeta(3)/2, the test scheme smaller by
  4(N+2)/243; without counterterm, w2, w4, w2p and X equal the corrections of Giorgini et al., PRD 101, 125001 (2020),
  Eqs. (4.2), (4.6), (4.8), (4.12) (1 + g {...}, g = -t), to 1e-14, at N = 1 w2 = -95/96 - 2/pi^2 and w4 = -95/96 -
  12/pi^2; the ground-state coefficient A X equals -(21N^2+54N+20)/72 with the determinant of the determinant of the Jacobian and is off
  by exactly (N-1)/4 with the product of its diagonal elements; the d = 1 diagrams of Malatesta, Parisi and Rizzo are
  13/168, -71/2016, -319/420, 53/180 and the Bender-Wu coefficient -95/72.

Inputs: instanton/formula.py, transseries.py, oscillator.py, zerodim.py, onedim.py; instanton/data/integrals-d1.json
(the d = 1 integrals), instanton/data/exact-d1.json (the d1 extracted from the exact series).
What runs: zerodim.py (exact rationals: the unreduced and the reduced forms, the closed forms (R1)-(R2) and the
transseries route on the exact bare series, with and without counterterm), onedim.py (the closed forms (R1)-(R3) and
the transseries route on the exact low orders of the oscillator, in four gauges, with and without counterterm; the
closed forms in 50 digits), and the comparisons above.
PASS: every d = 0 value exact; every d = 1 comparison within its tolerance (1e-13 for the d1 from the integrals, the
quoted uncertainty for the closed forms against the series, 1e-14 for the bare corrections and the free energy).
"""
import math, os, sys
from fractions import Fraction as Fr

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

CLAIM = "the formulas of the expansion around the instanton give the exact d1 in d = 0 (rationals, N = 0..6, every rotation gauge with the coset Jacobian) and, with the stored d = 1 integrals, the d1 of the exact O(N) oscillator series, its closed forms, the bare corrections of Giorgini et al., the free energy and MPR's d = 1 diagrams (Secs. IV, V)"
QUICK = True
INSTANTON = os.path.join(C.ROOT, "instanton")


def main():
    Z = C.load("zerodim", os.path.join(INSTANTON, "zerodim.py"))
    O = C.load("onedim", os.path.join(INSTANTON, "onedim.py"))
    F = C.load("formula", os.path.join(INSTANTON, "formula.py"))
    IN = C.load("inputs", os.path.join(INSTANTON, "inputs.py"))
    ok = True
    # ---- d = 0
    res0 = Z.compute()
    text, ok0, _ = Z.report(res0)
    nroutes = sum(len(r) for g in res0.values() for r in g.values())
    print("d = 0 (exact rationals):")
    for N, byg in res0.items():
        xb, xe = Z.exact(N)
        coset = [r for g in byg.values() for k, r in g.items() if "coset" in k]
        print("    N = %d: (3N^2-24)/16 = %s, (3N^2-4N-32)/16 = %s; %d gauges x routes all equal%s" % (
            N, xb, xe, sum(len(g) for g in byg.values()),
            "; without the coset Jacobian: %s" % ", ".join("%s, %s" % (r["beta"], r["eta_phi2"]) for r in coset) if coset else ""))
    print("    %d evaluations: %s" % (nroutes, "all exact" if ok0 else "MISMATCH"))
    ok &= ok0
    # ---- d = 1
    res1 = O.compute()
    text, chk, js = O.summary(res1)
    bad = [k for k, (v, t) in chk.items() if not v <= t]
    print("d = 1 (instanton/data/integrals-d1.json, four gauges; instanton/data/exact-d1.json):")
    for N, jN in js["N"].items():
        dv = jN["deviations"]
        print("    N = %s: d1 - exact series %.1e (all routes, gauges, counterterms), closed form - series %.1e (unc. %.0e), "
              "gauge/route spread %.1e;" % (N, dv["exact"], max(jN["closed_minus_exact"].values()),
                                            max(jN["exact_unc"].values()), dv["spread"]))
        print("           X - (3N^2-38N-84)/96 %.1e; bare w2, w4, w2p, X + Giorgini et al. %.1e, %.1e, %.1e, %.1e; "
              "A X + (21N^2+54N+20)/72 %.1e, diagonal FP - (N-1)/4 %.1e" % (
                  dv["X ct"], dv["w2 bare"], dv["w4 bare"], dv["w2p bare"], dv["X bare"], dv["AX bare"], dv["AX diag"]))
    for k, (v, s) in js["mpr_diagrams"].items():
        print("    MPR's d = 1 diagram %-5s %+.16f = %s (diff %.1e)" % (k, v, s, v - float(Fr(s))))
    print("    F2T - (1 - pi^2/4 - 7 zeta(3)/2) = %.1e" % (js["F2T_closed"][0] - js["F2T_closed"][1]))
    # N = 1: w2, w4 without counterterm, the Bender-Wu coefficient; the test-scheme shift of the closed forms
    P = O.integrals("delta-delta")
    b = O.evaluate(1, P, False)
    pi2 = math.pi ** 2
    extra = {"N = 1 bare w2 + 95/96 + 2/pi^2": (b["w"]["w2"] + 95 / 96 + 2 / pi2, 1e-14),
             "N = 1 bare w4 + 95/96 + 12/pi^2": (b["w"]["w4"] + 95 / 96 + 12 / pi2, 1e-14),
             "N = 1 A X + 95/72 (Bender-Wu)": (b["AX"] + 95 / 72, 1e-14)}
    for N in O.NS:
        cf = O.closed_forms(N)
        r = O.evaluate(N, P, True)["closed"]
        extra["N = %d test-scheme shift - 4(N+2)/243" % N] = (abs((r["beta_paper"] - r["beta_test"]) - 4 * (N + 2) / 243), 1e-14)
        extra["N = %d closed-form shift - 4(N+2)/243" % N] = (abs(float((cf["eta_phi2_paper"] - cf["eta_phi2_test"])) - 4 * (N + 2) / 243), 1e-15)
    for k, (v, t) in extra.items():
        print("    %-45s %.1e" % (k, abs(v)))
        if not abs(v) <= t:
            bad.append(k)
    if bad:
        print("outside tolerance: " + "; ".join(bad))
    ok &= not bad
    worst = lambda key: max(jN["deviations"][key] for jN in js["N"].values())
    C.verdict("L4", ok, "d = 0: N = 0..6 exact in %d evaluations (coset shift exact); d = 1: N = 1..4, %d comparisons, "
              "d1 - exact %.1e, closed forms - exact <= %.0e, Giorgini et al. <= %.0e, free energy %.0e, diagonal FP off by (N-1)/4"
              % (nroutes, len(chk) + len(extra), worst("exact"),
                 max(max(jN["closed_minus_exact"].values()) for jN in js["N"].values()),
                 max(worst(k) for k in ("w2 bare", "w4 bare", "w2p bare", "X bare")), worst("AX bare")))


if __name__ == "__main__":
    main()
