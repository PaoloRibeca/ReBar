#!/usr/bin/env python3
# L7_assembly.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# Check L7: d1 in d = 3 follows from the stored integrals of the instanton.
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
"""L7 -- the d = 3 assembly: the d1 of the table of d1 to d4 and of the text follow from the stored integrals.

Claim (the evaluation in d = 3 and the results, the table of d1 to d4): with the 21 integrals of the table of the integrals of d1, the closed forms of d1 give d1(beta), d1(eta_phi2), d1(eta) and A X of the table of d1 to d4 for N = 0..4,
and the values at N = 1 of the text (paper and test scheme); the four combinations of a Gaussian or delta gauge for the
translations and for the rotations give the same d1 to 1e-11; the numerical errors of the d1, propagated exactly
(the map is affine), are below 1e-8; the two-loop perturbative input (beta3, eta2, eps1 from their closed forms) equals
the coefficients of the ten-loop paper; the reference assembly (instanton/data/d1-d3-reference.json) is reproduced.

Inputs: instanton/data/integrals-d3.json, instanton/data/d1-d3-reference.json, series/generated/coefficients.json;
instanton/formula.py, assemble.py; instanton/generated/d1-d3.json (as distributed: what paper.py writes the table of d1 to d4 and
the d1 of the text from; check L8 regenerates them).
What runs: assemble.compute() (all gauges, the exact gradients and the error budget) and the comparisons.
PASS: the d1 and A X of instanton/generated/d1-d3.json identical to this assembly; gauge spread of every d1 <= 1e-11; error budget (linear sum) of every
d1 < 1e-8; perturbative input equal to the ten-loop coefficients to 1e-15; every d1 equal to the reference assembly to
1e-12 (the same arithmetic on the same integrals).
"""
import json, os, sys

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

CLAIM = "the d1 of the table of d1 to d4 and of the text follow from the stored d = 3 integrals through the closed forms of d1: four gauge sets agree to 1e-11, error budget below 1e-8, two-loop input equal to the ten-loop coefficients, reference assembly reproduced (the evaluation in d = 3 and the results)"
QUICK = True
INSTANTON = os.path.join(C.ROOT, "instanton")
KEYS = ("beta", "eta_phi2", "eta", "beta_test", "eta_phi2_test")


def main():
    AS = C.load("assemble", os.path.join(INSTANTON, "assemble.py"))
    res = AS.compute()
    print("integrals: instanton/data/integrals-d3.json, reference gauge %s, %d gauge sets" % (res["default"], len(res["gauges"])))
    print("    N  d1(beta)        d1(eta_phi2)    d1(eta)         d1(beta) test   d1(eta_phi2) test  A X")
    for N, r in res["N"].items():
        print("    %s  %s  %+.9f" % (N, "  ".join("%+.9f   " % r["d1"][k] for k in KEYS), r["AX"]))
    spread = max(r["gauge_spread"][k] for r in res["N"].values() for k in KEYS)
    budget = max(r["err_lin"][k] for r in res["N"].values() for k in KEYS)
    top = res["N"]["1"]["budget"]["beta"]
    ref = max(abs(v) for r in res["N"].values() for v in r["reference_minus_this"].values())
    pert = res["perturbative_vs_coefficients"]
    shift = max(abs(r["independent_shift"][k]) for r in res["N"].values() for k in KEYS)
    print("gauge spread of the d1 (four gauge sets): %.1e (claim: <= 1e-11)" % spread)
    print("error budget of the d1 (linear sum): %.1e (claim: < 1e-8); largest terms at N = 1, beta: %s" % (
        budget, ", ".join("%s %.1e" % tuple(x) for x in top)))
    print("the SL of the gauge sets: %s" % ", ".join("%s %.15f +- %.1e" % (g, *res["integrals"]["SL"]["gauges"][g])
                                                     for g in res["gauges"]))
    print("two-loop input (beta1, beta2, beta3, eta2, eps1) - coefficients.json, N = 0..4: %.1e" % pert)
    print("reference assembly (d1-d3-reference.json) - this: %.1e" % ref)
    print("with the independently recomputed integrals the d1 change by at most %.1e" % shift)
    # what the paper reads: the table of d1 to d4 and the d1 of the text are written from instanton/generated/d1-d3.json (check
    # L8 regenerates them from it byte for byte), which must be this assembly
    path = os.path.join(INSTANTON, "generated", "d1-d3.json")
    stored = json.load(open(path))["N"] if os.path.exists(path) else {}
    same = sorted(stored) == sorted(res["N"]) and all(
        stored[N]["AX"] == r["AX"] and all(stored[N]["d1"][k] == r["d1"][k] for k in KEYS) for N, r in res["N"].items())
    print("the d1 and A X that the paper reads (instanton/generated/d1-d3.json): %s" % ("identical" if same else "DIFFERENT"))
    checks = {"what the paper reads": same, "gauge spread": spread <= 1e-11, "error budget": budget < 1e-8, "two-loop input": pert <= 1e-15,
              "reference assembly": ref <= 1e-12}
    failed = [k for k, v in checks.items() if not v]
    C.verdict("L7", not failed, "the d1 the paper reads %s; d1(beta, N = 1) = %.9f; gauge spread %.1e; error budget %.1e; two-loop input %.1e; "
              "reference assembly %.1e%s" % ("identical" if same else "DIFFERENT", res["N"]["1"]["d1"]["beta"], spread, budget,
                                            pert, ref, ("; failed: " + ", ".join(failed)) if failed else ""))


if __name__ == "__main__":
    main()
