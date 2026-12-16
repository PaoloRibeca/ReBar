#!/usr/bin/env python3
# L11_d2.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# Check L11: d2 in d = 3 follows from the stored integrals of the three-loop expansion and the stored GPU run of its
# multi-point integrals, which the lattice Monte Carlo confirms, the same in the two translation gauges.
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
"""L11 -- d2 in d = 3: the table of d2 from the stored integrals; the lattice Monte Carlo; the two translation gauges.

Claim (the second correction d2): with the regrouped O(t^2) pieces in d = 3 (MPR's
counterterm, delta rotation gauge) and their integrals (275 by deterministic quadrature in two translation gauges,
with the spread of three variants of the quadrature added to their errors; the 11 multi-point ones by the tropical
sampler on a GPU, 32 replicas, both gauges from the same samples, on the h = 0.025 table of the propagators, with
the measured correction to the continuum of data/d3-gpu-table.txt.xz, check L18), the engine gives d2 of beta,
eta_phi2 (paper and test schemes) and eta for N = 0..4; the stored GPU run holds the 11 integrals of the term list,
and its replicas give the values the run printed; the lattice Monte Carlo of the same integrals on the same table
agrees with the sampler, integral by integral and in d2; the change of d2 from the h = 0.025 to the h = 0.0125 table,
from the lattice values at the same points, agrees with that from the sampler's differences between the same tables
to less than a hundredth of the error of d2; the Gaussian and delta translation gauges agree: d2(dd) - d2(gd)
(0.0013 .. 0.0041, the same for the five functions) is within the error of the difference, from the replica scatter
of the gauge differences of the integrals and of their corrections (1.0 sigma at most); the same pipeline
gives the d1 of the table of d1 to d4; the perturbative input is consistent (its reconstruction is exact in d = 1, where the x
and x^2 terms of Gamma2 with MPR's counterterm vanish, as the d = 3 reconstruction assumes, the x^2 term of Gamma21 C
vanishes in d = 3, two more perturbative orders do not change d2); with the lattice values the reference
assembly is reproduced; generated/d2-d3.json is what instanton/higher/d2.py writes, to the round-off of the
machine.

Inputs: instanton/data/d2-terms-d3.json.xz, d2-integrals-d3.txt.xz, d2-multipoint-gpu-d3.txt.xz,
d3-gpu-table.txt.xz, d2-multipoint-d3.txt, d2-multipoint-runs-d3.txt, d2-d3-reference.json, integrals-d3.json;
series/generated/coefficients.json; instanton/generated/d1-d3.json, d2-d3.json; instanton/higher (d2.py,
multipoint_d2.py, tablecorr.py, compose.py, engine.py, pert.py), instanton/oscillator.py.
PASS: the GPU run: 11 integrals with the keys of the term list, 32 replicas each, no bad sample, the printed values
and errors reproduced to their digits; sampler - lattice (h = 0.025): chi^2 with p > 0.01 in each gauge, every
|pull| < 3, in d2 every |pull| < 2; the two changes of d2 between the tables within 0.01 of its error; |dd - gd|
within 2 sigma of the difference for every function and N; the reference assembly reproduced with
the lattice values to 1e-11 (a sum of terms up to 3e4 in size: 1e-11 is three units in the last place of the largest;
another libm moved it from 0 to 1.1e-12); |d1 - the table of d1 to d4's| <= 1e-8; pert.test() exact (with those x, x^2 terms exactly
0), |[Gamma21 C]_x^2| <= 1e-15, the change of d2 with P = 10 and two more RG orders <= 1e-10; the moments of the
quadrature run equal the stored constants to 1e-9; generated/d2-d3.json as written now, every number within 1e-12
relative + 1e-11 absolute (the same keys, lengths and strings): another libm and Python (glibc 2.43 against the machine
that wrote it) moved 184 of its numbers, the values by at most 1.4e-14 relative and the differences that cancel (dd -
gd, reference - this) by at most 1.5e-12 absolute; 1e-11 is below 1e-8 of the smallest error of d2 (4e-3); on the machine
that wrote it the file is identical (printed).
"""
import io
import json
import math
import os
import sys
import tempfile
import time
from contextlib import redirect_stdout

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

CLAIM = ("d2 in d = 3 from the stored integrals and GPU run with the correction of the table (N = 0..4, five functions); "
         "the lattice Monte Carlo agrees, and its change of the table; "
         "the two translation gauges agree within the error of their difference; d1 = that of generated/d1-d3.json; "
         "perturbative input consistent; reference assembly reproduced with the lattice values")
QUICK = True
GEN = os.path.join(C.ROOT, "instanton", "generated")
GEN_RTOL, GEN_ATOL = 1e-12, 1e-11    # generated/*.json against this: see the docstring


def pvalue(chi, n):
    """the chi^2 survival function (Wilson-Hilferty), as in L17"""
    z = ((chi / n) ** (1 / 3) - (1 - 2 / (9 * n))) / math.sqrt(2 / (9 * n))
    return 0.5 * math.erfc(z / math.sqrt(2))


def main():
    t0 = time.time()
    D2 = C.load("d2", os.path.join(C.HIGHER, "d2.py"))
    PT = sys.modules["pert"]
    E = sys.modules["engine"]
    res = D2.compute()
    print(D2.summary(res), end="")
    ref = res["reference_max_dev"]
    rows = [r for x in res["d2"].values() for r in x.values()]
    zmax = max(abs(r["gauge_diff"][0]) / min(r["gd"][1], r["dd"][1]) for r in rows)
    smax = max(abs(r["gauge_diff"][0]) / r["gauge_diff"][1] for r in rows)
    errs = [r[g][1] for r in rows for g in ("gd", "dd")]
    # the stored GPU run, and the lattice Monte Carlo
    mp = res["multipoint"].values()
    printed = sum(1 for b in mp for g in ("dd", "gd") if "%+.10e %.3e" % tuple(b[g]) == b["printed"][g])
    okg = (len(res["multipoint"]) == 11 and res["multipoint_check"]["keys"] and all(b["replicas"] == 32 for b in mp)
           and not any(b["nbad"] for b in mp) and printed == 22)
    print("the GPU run: %d integrals, keys of the term list %s, replicas %s, bad samples %d; the run's printed values "
          "and errors reproduced: %d of 22" % (len(res["multipoint"]), "yes" if res["multipoint_check"]["keys"] else "NO",
                                               sorted({b["replicas"] for b in mp}), sum(b["nbad"] for b in mp), printed))
    mc = res["multipoint_check"]
    pv = {g: pvalue(mc["chi2"][g], mc["dof"]) for g in ("dd", "gd")}
    pd2 = max(abs(r["pull_qmc_h025"][g]) for r in rows for g in ("gd", "dd"))
    tab = max(abs(r["gpu_table_d1"][g] - r["qmc_table_shift"][g]) / r[g][1] for r in rows for g in ("gd", "dd"))
    okq = min(pv.values()) > 0.01 and mc["max_pull"] < 3 and pd2 < 2
    print("sampler - lattice Monte Carlo (h = 0.025): chi^2 %.2f (p %.2f) dd, %.2f (p %.2f) gd for %d integrals, largest "
          "|pull| %.2f; in d2 largest |pull| %.2f; the change of d2 to the h = 0.0125 table, sampler - lattice: up to %.3f "
          "of its error" % (mc["chi2"]["dd"], pv["dd"], mc["chi2"]["gd"], pv["gd"], mc["dof"], mc["max_pull"], pd2, tab))
    print("gauges: |dd - gd| up to %.2f of the smaller error of the two, %.2f sigma of the difference" % (zmax, smax))
    # d1 against the two-loop assembly (generated/d1-d3.json)
    with open(os.path.join(GEN, "d1-d3.json")) as fh:
        d1j = json.load(fh)
    keymap = {"beta_paper": "beta", "eta_phi2_paper": "eta_phi2", "eta_paper": "eta", "beta_test": "beta_test",
              "eta_phi2_test": "eta_phi2_test"}
    d1dev = max(abs(res["d2"][str(N)][k]["d1"] - d1j["N"][str(N)]["d1"][v]) for N in range(5) for k, v in keymap.items())
    print("d1 of this pipeline - generated/d1-d3.json: %.1e" % d1dev)
    # the perturbative input
    with redirect_stdout(io.StringIO()):
        wt = PT.test()
    resid = 0.0
    for N in range(5):
        PT.d3_input(N)
        resid = max(resid, abs(PT.reconstruct.resid))
    shift = 0.0
    for N in range(5):
        w = res["N"][str(N)]["gd"]["w"]
        sym = res["constants"]
        a = D2.engine(N, w, sym, 8)
        G, G4, G2p, Cc, nk, rg = PT.d3_input(N, 10, {"beta": 6, "eta": 5, "eta_phi2": 5})
        E.set_P(10)
        A, I1, J1 = sym["A"], sym["I1"], sym["J1"]
        b0, r42, rp = (N + 4) / 2.0, 3 * I1 ** 2 / (N + 2), -J1 / (3 * I1)
        b = E.dn_all(3, nk, G, G4, Cc, E.Tr(A, b0, {0: 1.0, 1: w["w2"][1], 2: w["w2"][2]}, 2),
                     E.Tr(A, b0, {-1: r42, 0: r42 * w["w4"][1], 1: r42 * w["w4"][2]}, 1), G2p,
                     E.Tr(A, b0, {0: rp, 1: rp * w["w2p"][1], 2: rp * w["w2p"][2]}, 2), nmax=2)
        for k, v in b.items():
            shift = max(shift, abs(v[0][1] - a[k[1] + "_" + k[0]][1]))
    mom = max(abs(v) / abs(res["constants"][k]) for k, v in res["moments_check"].items())
    print("perturbative input: d = 1 reconstruction - exact series %s; d = 3 [Gamma21 C]_x^2 %.1e; d2 with P = 10 and "
          "two more orders of every RG function - d2: %.1e" % (wt, resid, shift))
    print("the quadrature run's I1, I2, I4, J1, H3 - the stored constants: %.1e relative" % mom)
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "d2-d3.json")
        C.load("inputs", os.path.join(C.ROOT, "instanton", "inputs.py")).write_json(out, res)
        p = os.path.join(GEN, "d2-d3.json")
        ident = os.path.exists(p) and open(out).read() == open(p).read()
        same, nn, nd, used, big = C.json_close(json.load(open(out)), json.load(open(p)), GEN_RTOL, GEN_ATOL) \
            if os.path.exists(p) else (False, 0, 0, float("inf"), 0.0)
    print("generated/d2-d3.json: %s" % (
        "identical" if ident else "%d of %d numbers differ, at most %.2g of the tolerance (%.0e relative + %.0e), "
        "largest |difference| %.1e%s" % (nd, nn, used, GEN_RTOL, GEN_ATOL, big,
                                         "" if same else ": DIFFERENT (make -C instanton)")))
    checks = {"gpu run": okg, "lattice": okq, "table": tab < 0.01, "reference": ref <= 1e-11, "gauges": smax <= 2,
              "d1": d1dev <= 1e-8, "pert d=1": wt == 0, "pert d=3": resid <= 1e-15, "orders": shift <= 1e-10,
              "moments": mom <= 1e-9, "generated": same}
    failed = [k for k, v in checks.items() if not v]
    C.verdict("L11", not failed, "d2(beta, N = 1) = %.4f (gd) %.4f (dd); errors %.0e .. %.0e; GPU run reproduced (%d of "
              "22 values); sampler - lattice chi^2 %.1f, %.1f / %d, d2 within %.2f sigma, change of the table to %.3f sigma; "
              "|dd - gd| within %.2f sigma (%.2f of the smaller error); d1 = generated/d1-d3.json's to %.0e; reference %.0e; %.0f s%s" % (
                  res["d2"]["1"]["beta_paper"]["gd"][0], res["d2"]["1"]["beta_paper"]["dd"][0], min(errs), max(errs),
                  printed, mc["chi2"]["dd"], mc["chi2"]["gd"], mc["dof"], pd2, tab, smax, zmax, d1dev, ref,
                  time.time() - t0, ("; failed: " + ", ".join(failed)) if failed else ""))


if __name__ == "__main__":
    main()
