#!/usr/bin/env python3
# L27_d3gauges.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# Check L27: the recomputed d3 does not depend on the translation gauge: in the Gaussian translation gauges of width
# kappa, lambda = 1/kappa^2 = 0 (dd), 1/4, 1/2, 1 (gd), on the same samples, the differences are zero within their
# errors, value by value, jointly and in the precise directions; without the products of lower-order pieces they are
# not.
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
"""L27 -- d3 in four translation gauges: the differences vanish within their errors.

Claim (the collective coordinates and the results on d1 to d4): the Gaussian gauges of the translations of width kappa, lambda =
1/kappa^2 (lambda = 0 the delta gauge dd, 1 the gauge of the Gaussian gauge gd), are a one-parameter family in which every
gauge-dependent ingredient of d3 is a polynomial in lambda; in d = 3 the recomputed d3 of beta, eta_phi2 and eta at
N = 0..4 in lambda = 0, 1/4, 1/2 and 1, on the same samples, gives differences G(lambda) = d3(lambda) - d3(dd) that
vanish within their errors, every one of the 45, jointly and in the precise directions most sensitive to the
products of lower-order pieces; with those products left out of the offset of d3 they do not.
Inputs: instanton/data/d3-gauge-replay.txt.xz (the sampled MPFs of degree >= 2 in lambda replayed on H200 on the
production's samples in lambda = 1/4 and 1/2, per replica, with the production's dd and gd), d3-gauge-exact.txt.xz
(the one-point integrals and the components of d2 in those gauges), d3-pieces3.json (the one-point factors and the
deterministic part per piece in the four gauges), d3-manifest-*.json.xz, d3-gpu-table.txt.xz, d3-leaf-d3.json, d2
(d2-terms-d3.json.xz, d2-integrals-d3.txt.xz; generated/d2-d3.json); the instanton ledger's part d3 (its registers,
inputs/d3-units.json.xz, onept-h025.txt.xz) and the parts of kind w1 (the cores of the reduced units, their
reductions and one-point integrals); instanton/higher (gauges3.py, which does the computation, d3.py, d2.py,
compose3.py, tablecorr.py, engine.py), instanton/tools/ledger_w1.py; instanton/generated/d3-gauges.json (gauges3.py's
output, which the paper reads).
What runs (instanton/higher/gauges3.py):
  - the reduction checked: per replayed unit its 32 replicas reproduce the ledger's registers of the replayed run (the
    production, seed base 1001: mean and covariance of dd and gd), and on every replica of a unit of degree 2 the four
    gauges lie on a parabola in lambda;
  - per unit (MPF) the estimators of the four gauges, I_dd, I_gd from the ledger (sample-weighted means over every run
    that sampled the unit: the production and, on some units, the runs added for eta's gauge difference of d3,
    20261118-d3-seed70001 and 20261120-d3-seed93001, in dd and gd only), I_lambda = I_dd + the sample-weighted mean
    over the replayed replicas S of m_lambda - m_dd (units of degree <= 1: the line through dd and gd); their 4 x 4
    covariance from the per-replica values of the four gauges jointly (the gauges share their samples): for the
    production sum_r A_r Sigma A_r^T / W_r, A_r the weights of replica r in the four estimators, Sigma the covariance
    per sample, over S the joint one of the four gauges from the replicas of S and over the others that of dd, gd from
    all of them, positive semi-definite by construction; the runs merged since enter through I_dd, I_gd with their own
    covariance (gauges3.py's unit_estimators);
  - the units that the assembly of d3 takes from their reduced forms (the ledger's assembly.replace) from them, as d3
    is published, so that the test judges the published d3 and its gauge check: I_dd, I_gd and their covariance from
    the cores (ledger_w1), the cores that vanish by symmetry zero where the assembly takes them so; the reduced forms
    exist in dd and gd only (the cores were sampled, and the one-point integrals of the parts of kind w1 computed, in
    those two gauges), so that I_lambda (lambda = 1/4, 1/2) is the line through them, exact for a unit of degree <= 1
    in lambda, plus for a unit of degree >= 2 the departure from that line of the stored unit replayed, m_lambda - (1 -
    lambda) m_dd - lambda m_gd, with its covariance from the replicas S (independent of the cores); the correction of
    the table of such a unit is its interior and angular part on the extended table, as in the assembly; and the
    units that it takes from their exact values (assembly.exact) likewise, dd and gd exact, lambda = 1/4, 1/2 on
    their line plus the departure of the stored unit replayed, without a correction of the table, and those that it
    takes from the registers of a cured part (assembly.cured) likewise, dd and gd from them, with the correction of
    the table of the stored unit;
  - everything once more from the stored registers alone (every unit as sampled, without the reduced units), against
    d3 from the registers alone as the assembly records it (d3asm.registers_only): gauges3.py's registers_only;
  - d3 per gauge: the deterministic part and the one-point integrals (exact), the units, the correction of the table
    (dd and gd measured; lambda their line, an approximation), with the coefficients of the twelve third-order pieces
    in each gauge (d3.py's piece_coefficients with the one-point factors of the gauge) and the exact sensitivities; the
    offset, d3 at the third-order pieces = 0, the engine at the expansion point of each gauge's lower-order pieces
    (d3.py: expansion_point, compose3.products), those of lambda = 1/4, 1/2 from d2's components in those gauges,
    their w^(1), w^(2) checked against those of gd; the dd and gd values against data/d3-leaf-d3.json;
  - the 45 differences G(lambda) (lambda = 1/4, 1/2, 1; beta, eta_phi2, eta; N = 0..4) with their covariance: the
    joint chi^2 (pseudo-inverse: eigenvalues below 1e-9 of the largest dropped), every value against its error, and
    the precise directions (the N-polynomial coefficients a1, a2 of eta, a1 of beta - eta_phi2, a1, a2 of the vacuum-
    free combinations w4 - w2 and w2p - w2, eta at N = 0, and the eigen-directions 5, 7, 10 of the covariance of the
    fifteen gd - dd) at every lambda;
  - the control: the same without the products of lower-order pieces (the offset at w^(3) = 0, the same in every
    gauge), which must fail.  REBAR_L27_ASSEMBLY=linear: the verdict on that assembly instead (it must then FAIL).
PASS: the reduction as recorded (registers to 1e-12, parabola to 1e-9); the dd and gd values of d3 equal to those of
data/d3-leaf-d3.json within 1e-6 and the w^(1), w^(2) of the four gauges within 1e-9; chi^2 below its 95% point;
every one of the 45 values and of the 33 values of the directions within the Bonferroni bound of 1% two-sided (|z|
below 3.69 and 3.61); the control outside these bounds; the same from the registers alone, against d3 from the
registers alone; instanton/generated/d3-gauges.json equal to the computation (the same keys, lengths and strings):
every number within 1e-12 relative + 1e-11 absolute, but for what the tests take from the eigenvectors of the
covariance (EIGEN: the precise directions, their largest pull and the chi^2 of the pseudo-inverse), within 1e-8
relative + 1e-11.  Another libm and Python (glibc 2.43 against the machine that wrote it) moved 217 of its numbers:
the values of d3 by at most 8e-14 relative and 1.4e-12 absolute, the differences between the gauges by at most
1.1e-12 absolute, the eigen-directions (close eigenvalues amplify the last bits) by at most 7.3e-10 relative, the
chi^2 by 5.1e-11, and the quantities that vanish to round-off (the smallest eigenvalue, 1.5e-16, and the difference
from the published d3, 6e-11) by at most 4.5e-13 absolute, which a relative comparison cannot accept.  On the
machine that wrote it the file is identical (printed).  About a minute.
"""
import json
import math
import os
import sys
import time

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

sys.path.insert(0, C.HIGHER)
import gauges3 as G3  # noqa: E402

CLAIM = ("d3 in the Gaussian translation gauges lambda = 0, 1/4, 1/2, 1 on the same samples: the 45 differences vanish "
         "within their errors, jointly and in the precise directions, with a positive semi-definite covariance; "
         "without the products of lower-order pieces they do not (the collective coordinates and the results on d1 to d4)")
QUICK = False
Z45, Z33 = 3.69, 3.61                        # Bonferroni, 1% two-sided over 45 and 33 values
ACCEPT = (1e-12, 1e-11)                      # generated/d3-gauges.json: relative, absolute (docstring)
ACCEPT_EIGEN = (1e-8, 1e-11)                 # the same for what comes from the eigenvectors of the covariance
EIGEN = ("directions", "max_pull_directions", "chi2")   # the keys of those numbers, in every test


def passes(t):
    return t["chi2"] <= t["chi2_95"] and t["max_pull"] <= Z45 and t["max_pull_directions"] <= Z33


def numbers(a, b, path=""):
    """the largest relative difference of the numbers of b from those of a (same structure)"""
    if isinstance(b, dict):
        return max([numbers(a.get(k), v, path + "/" + k) for k, v in b.items()] or [0.0]) if isinstance(a, dict) \
            else float("inf")
    if isinstance(b, list):
        return max([numbers(x, y) for x, y in zip(a, b)] or [0.0]) if isinstance(a, list) and len(a) == len(b) \
            else float("inf")
    if isinstance(b, bool) or not isinstance(b, (int, float)):
        return 0.0 if a == b else float("inf")
    if not isinstance(a, (int, float)):
        return float("inf")
    return 0.0 if a == b else abs(a - b) / max(abs(a), abs(b))


def take_eigen(res):
    """takes the numbers EIGEN out of the tests of a result (and of those from the registers alone): the list"""
    return [[t.pop(k, None) for k in EIGEN] for r in (res, res.get("registers_only") or {})
            for name, t in sorted(r.get("tests", {}).items())]


def main():
    t0 = time.time()
    linear = os.environ.get("REBAR_L27_ASSEMBLY") == "linear"
    res = G3.compute_all()
    sys.stdout.write(G3.summary(res))
    r = res["reduction"]
    okr = r["registers_max_rel_dev"] <= 1e-12 and r["degree2_cubic_max"] <= 1e-9 and 0 not in r["replayed"]
    okp = res["d3_dd_gd_minus_published"] <= 1e-6 and res["w12_minus_gd"] <= 1e-9
    # the same from the stored registers alone, without the reduced units: it must pass too, its control fail
    R0 = res.get("registers_only")
    ok0 = R0 is None or (R0["d3_dd_gd_minus_published"] <= 1e-6 and passes(R0["tests"]["products"])
                         and not passes(R0["tests"]["linear"]))
    if R0 is not None:
        t0r = R0["tests"]["products"]
        print("from the stored registers alone: chi^2 %.1f for %d (95%% point %.1f), largest |pull| %.2f and %.2f, the "
              "control %s, dd and gd against the registers' d3 %.1e: %s" % (
                  t0r["chi2"], t0r["dof"], t0r["chi2_95"], t0r["max_pull"], t0r["max_pull_directions"],
                  "fails" if not passes(R0["tests"]["linear"]) else "DOES NOT FAIL", R0["d3_dd_gd_minus_published"],
                  "as before" if ok0 else "NOT AS BEFORE"))
    a, b = res["tests"]["products"], res["tests"]["linear"]
    verdict_on = b if linear else a
    okc = not passes(b)
    # what the paper reads (generated/d3-gauges.json, make -C instanton) must be this computation
    path = os.path.join(C.ROOT, "instanton", "generated", "d3-gauges.json")
    now = json.loads(json.dumps(res))
    stored = json.load(open(path)) if os.path.exists(path) else None
    dev = numbers(now, stored) if stored is not None else float("inf")
    okg, nn, nd, used, big = False, 0, 0, float("inf"), 0.0
    if stored is not None:
        e = C.json_close(take_eigen(now), take_eigen(stored), *ACCEPT_EIGEN)
        v = C.json_close(now, stored, *ACCEPT)
        okg, nn, nd, used, big = e[0] and v[0], e[1] + v[1], e[2] + v[2], max(e[3], v[3]), max(e[4], v[4])
    print("the reduction as recorded: %s; dd, gd and the w^(1), w^(2) as published: %s; the control (without the "
          "products) %s; instanton/generated/d3-gauges.json against this: %d of %d numbers differ, at most %.2g of the "
          "tolerance (%.0e relative + %.0e, the eigen-directions %.0e + %.0e), largest |difference| %.1e, largest "
          "relative difference %.1e%s; %.0f s" % (
              "yes" if okr else "NO", "yes" if okp else "NO", "fails, as it must" if okc else "DOES NOT FAIL", nd, nn,
              used, *ACCEPT, *ACCEPT_EIGEN, big, dev, "" if okg else " (DIFFERENT: make -C instanton)", time.time() - t0))
    ok = okr and okp and okc and ok0 and passes(verdict_on) and okg
    eta0 = [x for x in verdict_on["directions"] if x[0] == "eta N=0" and x[1] == "gd"][0]
    C.verdict("L27", ok, "%sd3 in four translation gauges on the same samples, %d units from their reduced forms%s: "
              "chi^2 %.1f for %d (95%% point %.1f), largest |pull| %.2f of 45 values and %.2f of 33 directions (eta, N "
              "= 0, gd - dd: %+.3f +- %.3f); without the products chi^2 %.1f for %d, largest pulls %.1f, %.1f; from "
              "the registers alone %s; reduction as recorded (registers %.0e, parabola %.0e); d3-gauges.json as "
              "computed (%s)" % (
                  "WITHOUT THE PRODUCTS (REBAR_L27_ASSEMBLY=linear): " if linear else "",
                  res["reduced_units"]["units"], (" and %d from their exact values" % res["exact_units"]["units"]
                                                  if "exact_units" in res else "") +
                  (" and %d from the cured parts" % res["cured_units"]["units"] if "cured_units" in res else ""),
                  verdict_on["chi2"], verdict_on["dof"], verdict_on["chi2_95"],
                  verdict_on["max_pull"], verdict_on["max_pull_directions"], eta0[2], eta0[3], b["chi2"], b["dof"],
                  b["max_pull"], b["max_pull_directions"],
                  "not computed" if R0 is None else "chi^2 %.1f for %d, largest pulls %.2f, %.2f" % (
                      R0["tests"]["products"]["chi2"], R0["tests"]["products"]["dof"],
                      R0["tests"]["products"]["max_pull"], R0["tests"]["products"]["max_pull_directions"]),
                  r["registers_max_rel_dev"], r["degree2_cubic_max"],
                  "identical" if nd == 0 and okg else "within %.0e + %.0e, the eigen-directions %.0e + %.0e" % (
                      ACCEPT + ACCEPT_EIGEN)))


if __name__ == "__main__":
    main()