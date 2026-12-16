#!/usr/bin/env python3
# L12_d3.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# Check L12: d3 in d = 3 follows from the stored Monte Carlo runs of the tropical sampler on the GPUs and the
# deterministic part, and the two translation gauges agree within the errors.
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
"""L12 -- d3 in d = 3: the totals from the stored GPU runs; the gauge check dd - gd within the errors.

Claim (the third correction d3): d3 of beta, eta_phi2 and eta (paper scheme), N = 0..4, is the
sum of its part at the third-order pieces = 0 (the engine with the w^(1), w^(2) of d2 and the products of their
pieces that w^(3) contains, higher/compose3.py; in each gauge), the deterministic part of the four-loop
pieces (constants, one-point integrals, line-free two-point integrals) and the 4292 integrals sampled on the GPUs
(404 multi-point, 3888 low-point; 32 replicas each), whose stored runs give, with the coefficients of their
manifests and the measured correction of each integral from the h = 0.025 table of the propagators to the continuum
(data/d3-gpu-table.txt.xz, check L18), the totals of the paper with their errors; the delta and Gaussian translation
gauges, computed from the same samples, agree: d3(dd) - d3(gd) is zero within the replica errors of the
differences, for every function and N, although the parts move by hundreds between the gauges; the runs cover every
integral with complete replicas; the lists the GPUs ran are those of the manifests; the reference merge is
reproduced (on the h = 0.025 table, without the correction, with the offset of the lattice values of the
multi-point integrals of d2, which it used, and without the products of lower-order pieces, which it left out);
generated/d3-d3.json is what instanton/higher/d3.py writes, to the round-off of the machine.

Inputs: instanton/data/d3-gpu-multipoint.txt.xz, d3-gpu-low.txt.xz (the runs' states), d3-gpu-table.txt.xz,
d3-manifest-*.json.xz, d3-det.json, d3-pieces3.json, d3-d3-reference.json; instanton/generated/d2-d3.json,
d3-d3.json; instanton/tropical/lists/*.txt; instanton/higher (d3.py, compose3.py, tablecorr.py, engine.py, pert.py).
PASS: every integral with >= 2 complete replicas; the lists = the manifests; the reference sums and gauge
differences reproduced to 1e-9, its offsets (printed to 1e-3) to 6e-4 and its totals to 2e-3; |dd - gd| <= 2
sigma for every function and N; the offset changes by <= 1e-9 with two more perturbative orders;
generated/d3-d3.json as written now, every number within 1e-12 relative + 1e-11 absolute (the same keys, lengths and
strings): another libm and Python (glibc 2.43 against the machine that wrote it) moved 195 of its numbers by at most
1.4e-12 absolute (1e-15 relative on the values, up to 5e-8 relative on the differences that cancel); 1e-11 is below
1e-10 of the errors of d3; on the machine that wrote it the file is identical (printed).
"""
import json
import lzma
import os
import sys
import tempfile
import time

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

CLAIM = ("d3 in d = 3 from the stored GPU runs (4292 integrals, 32 replicas) with the correction of the table and the "
         "deterministic part; dd - gd "
         "zero within 2 sigma for beta, eta_phi2, eta, N = 0..4; reference merge reproduced")
QUICK = True
GEN = os.path.join(C.ROOT, "instanton", "generated")
DATA = os.path.join(C.ROOT, "instanton", "data")
GEN_RTOL, GEN_ATOL = 1e-12, 1e-11    # generated/*.json against this: see the docstring


def lists_match():
    bad = 0
    for name, key, lst in (("multipoint", "integrals", "prod.txt"), ("low", "specs", "low.txt")):
        with lzma.open(os.path.join(DATA, "d3-manifest-%s.json.xz" % name), "rt") as fh:
            M = {x["id"]: x["spec"] for x in json.load(fh)[key]}
        L = {}
        for line in open(os.path.join(C.TROPICAL, "lists", lst)):
            if not line.startswith("#") and line.strip():
                p = line.split()
                L[int(p[0])] = p[4]
        bad += (set(M) != set(L)) + sum(1 for i in M if L.get(i) != M[i])
        print("  %-10s manifest %4d integrals, tropical/lists/%-8s %4d: %s" % (name, len(M), lst, len(L),
                                                                            "the same" if not bad else "DIFFERENT"))
    return bad == 0


def main():
    t0 = time.time()
    D3 = C.load("d3", os.path.join(C.HIGHER, "d3.py"))
    res = D3.compute()
    print(D3.summary(res), end="")
    st = res["stats"]
    okc = all(not s["missing"] and s["fewer_than_2_replicas"] == 0 for s in st.values())
    print("coverage: %s" % "; ".join("%s %d/%d integrals, replicas %s" % (n, s["with_data"], s["integrals"],
                                                                           " ".join("%d:%d" % x for x in s["replicas"]))
                                      for n, s in sorted(st.items())))
    okl = lists_match()
    w = res["research_max_dev"]
    z = [(f, N, g["value"] / g["error"]) for N in range(5) for f, g in res["N"][str(N)]["gauge_check"].items()]
    zmax = max(abs(x[2]) for x in z)
    trunc = max(abs(v) for N in range(5) for v in res["N"][str(N)]["offset_more_orders"].values())
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "d3-d3.json")
        C.load("inputs", os.path.join(C.ROOT, "instanton", "inputs.py")).write_json(out, res)
        p = os.path.join(GEN, "d3-d3.json")
        ident = os.path.exists(p) and open(out).read() == open(p).read()
        same, nn, nd, used, big = C.json_close(json.load(open(out)), json.load(open(p)), GEN_RTOL, GEN_ATOL) \
            if os.path.exists(p) else (False, 0, 0, float("inf"), 0.0)
    print("generated/d3-d3.json: %s" % (
        "identical" if ident else "%d of %d numbers differ, at most %.2g of the tolerance (%.0e relative + %.0e), "
        "largest |difference| %.1e%s" % (nd, nn, used, GEN_RTOL, GEN_ATOL, big,
                                         "" if same else ": DIFFERENT (make -C instanton)")))
    checks = {"coverage": okc, "lists": okl, "reference sums": w["sums"] <= 1e-9, "reference offsets": w["offset"] <= 6e-4,
              "reference totals": w["total"] <= 2e-3, "gauge check": zmax <= 2, "orders": trunc <= 1e-9, "generated": same}
    failed = [k for k, v in checks.items() if not v]
    r1 = res["N"]["1"]["dd"]["d3"]
    C.verdict("L12", not failed, "d3(N = 1, dd) beta %.1f(%.1f) eta_phi2 %.1f(%.1f) eta %.0f(%.0f); dd - gd within "
              "%.1f sigma (15 values); reference sums %.0e, totals %.0e; %.0f s%s" % (
                  r1["beta"]["value"], r1["beta"]["error"], r1["eta_phi2"]["value"], r1["eta_phi2"]["error"],
                  r1["eta"]["value"], r1["eta"]["error"], zmax, w["sums"], w["total"], time.time() - t0,
                  ("; failed: " + ", ".join(failed)) if failed else ""))


if __name__ == "__main__":
    main()
