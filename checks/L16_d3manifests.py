#!/usr/bin/env python3
# L16_d3manifests.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# Check L16: the manifests of the GPU runs of d3 (the integrals and their coefficients) and its deterministic part are
# rebuilt from the regrouped term list of the repository.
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
"""L16 -- the manifests of the GPU runs of d3 and its deterministic part, rebuilt from the term list.

Claim (the third correction d3): the 404 multi-point and 3888 low-point integrals of
the GPU runs, their coefficients in d3 of beta, eta_phi2 and eta for N = 0..4 (per translation gauge for the
low-point ones, which carry one-point factors), and the deterministic part of d3 (the constants of the pieces, the
integrals of one-point factors and the line-free two-point integrals) follow from the regrouped O(t^3) term list
that instanton/higher/generate.py writes (the list whose unreduced form checks L9, L10 and L14 certify), through the
tools of instanton/tropical/tools and the quadrature of instanton/higher/eval_d3.

Inputs: instanton/higher (generate.py and the generator, classify3.py, cost3.py, multipoint.py, eval_d3.cpp),
instanton/tropical/tools (manifest.py, lowlist.py, lowdet.py, priors/); instanton/data/d3-manifest-multipoint.json.xz,
d3-manifest-low.json.xz, d3-det.json; instanton/tropical/lists/prod.txt, low.txt.
What runs: generate.py regroup (cached in checks/build/cache, about 3 minutes the first time); manifest.py; lowlist.py
with eval_d3 on its six radial moments; eval_d3 on the one-point factors and on the radial moments of the line-free
specs, on the three radial grids; lowdet.py.  All into a temporary directory.
PASS: the multi-point manifest (ids, keys, specs, coefficients of the pieces and in d3) and the low-point one (ids,
specs, the integrals using each spec and their one-point factors, the coefficients per gauge) within 1e-12 relative
of the stored ones (relative to 1e-4 of the largest coefficient of its kind for those that vanish or nearly do: the
round-off of their sums depends on the order of the term list); the values of d3-det.json within 1e-12 relative,
their errors (the spread of three radial grids, 1e-8 of the values: a difference in which the last bits of the
grids' values, sums of parts up to 1e3 in size, are amplified) within 1e-3 of themselves + 1e-12 max(1, |value|):
glibc 2.43 moved the values by at most 1.1e-14 and the errors by at most 2.3e-5 of themselves (7e-13 of the values);
the lists of the runs have the same ids, classes and specs.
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

CLAIM = ("the manifests of the GPU runs of d3 (404 + 3888 integrals, their coefficients) and its deterministic part "
         "rebuilt from the regrouped term list")
QUICK = True
DATA = os.path.join(C.ROOT, "instanton", "data")
TOOLS = os.path.join(C.TROPICAL, "tools")


def rel(a, b, G=0.0):
    """|a - b| relative to |b|, or to 1e-4 of the largest coefficient G of its kind in the manifest where b vanishes
    or nearly does: a coefficient is a sum of floating-point terms, whose round-off (1e-16 of the terms) depends on
    the order of the term list, so that one that cancels exactly in one order is 1e-16 G in another."""
    d = max(abs(b), 1e-4 * G)
    return abs(a - b) / d if d > 0 else abs(a - b)


def lists(path):
    return [tuple(l.split()[i] for i in (0, 1, 4)) for l in open(path) if l.strip() and not l.startswith("#")]


def main():
    t0 = time.time()
    exe = C.eval_d3()
    if not exe:
        C.verdict("L16", False, "cannot build eval_d3")
    terms = C.higher_terms("regroup")
    print("regrouped term list: %s (%.0f s)" % (C.rel(terms), time.time() - t0))
    with tempfile.TemporaryDirectory() as out:
        env = dict(C.ENV, REBAR_TERMS=terms, REBAR_TROPICAL_OUT=out)

        def tool(name, *args):
            st, so, se = C.run([sys.executable, "-B", os.path.join(TOOLS, name)] + list(args), env=env)
            if st:
                C.verdict("L16", False, "%s failed: %s" % (name, se[-1000:]))
            return so

        def ev(job, res, grid):
            st, so, se = C.run([exe, os.path.join(out, "cpu", job), os.path.join(out, "cpu", res), "-g", str(grid),
                                "-t", C.THREADS])
            if st:
                C.verdict("L16", False, "eval_d3 %s failed: %s" % (job, se[-500:]))
        t1 = time.time()
        tool("manifest.py", "2")
        tool("lowlist.py", "job")
        ev("msym-job.txt", "msym-g0.txt", 0)
        tool("lowlist.py")
        for g in range(3):
            ev("onept-job.txt", "onept-grid%d.txt" % g, g)
        tool("lowdet.py", "job")
        for g in range(3):
            ev("moments-job.txt", "moments-grid%d.txt" % g, g)
        tool("lowdet.py")
        print("manifest.py, lowlist.py, lowdet.py and eval_d3: %.0f s" % (time.time() - t1))
        m = json.load(open(os.path.join(out, "manifest", "manifest.json")))
        lo = json.load(open(os.path.join(out, "manifest", "low.json")))
        det = json.load(open(os.path.join(out, "det.json")))
        lprod, llow = lists(os.path.join(out, "lists", "prod.txt")), lists(os.path.join(out, "lists", "low.txt"))
    with lzma.open(os.path.join(DATA, "d3-manifest-multipoint.json.xz"), "rt") as fh:
        M = json.load(fh)
    with lzma.open(os.path.join(DATA, "d3-manifest-low.json.xz"), "rt") as fh:
        L = json.load(fh)
    S = json.load(open(os.path.join(DATA, "d3-det.json")))
    # the multi-point manifest
    wm, okm, nsame = 0.0, len(m["integrals"]) == len(M["integrals"]), 0
    Gp = max(abs(y) for b in M["integrals"] for v in b["pieces"].values() for y in v)
    Gf = {f: max(abs(y) for b in M["integrals"] for y in b["coef"][f]) for f in M["integrals"][0]["coef"]}
    for a, b in zip(m["integrals"], M["integrals"]):
        okm = okm and all(a[k] == b[k] for k in ("id", "spec", "key_gen3", "sub")) and set(a["pieces"]) == set(b["pieces"])
        for p in b["pieces"]:
            wm = max([wm] + [rel(x, y, Gp) for x, y in zip(a["pieces"].get(p, []), b["pieces"][p])])
        for f in b["coef"]:
            wm = max([wm] + [rel(x, y, Gf[f]) for x, y in zip(a["coef"][f], b["coef"][f])])
        nsame += a["samples"] == b["samples"]
    print("multi-point manifest: %d integrals (stored %d); ids, keys, specs %s; largest relative difference of the "
          "coefficients %.1e; prior samples identical for %d" % (len(m["integrals"]), len(M["integrals"]),
                                                                 "identical" if okm else "DIFFERENT", wm, nsame))
    # the low-point manifest
    wl, okl = 0.0, len(lo["specs"]) == len(L["specs"])
    Gl = {g: {f: max(abs(y) for b in L["specs"] for y in b["coef"][g][f]) for f in L["specs"][0]["coef"][g]}
          for g in L["specs"][0]["coef"]}
    for a, b in zip(lo["specs"], L["specs"]):
        okl = okl and a["id"] == b["id"] and a["spec"] == b["spec"] and len(a["uses"]) == len(b["uses"]) and \
            all(u["key_gen3"] == v["key_gen3"] and u["onept"] == v["onept"] for u, v in zip(a["uses"], b["uses"]))
        for g in b["coef"]:
            for f in b["coef"][g]:
                wl = max([wl] + [rel(x, y, Gl[g][f]) for x, y in zip(a["coef"][g][f], b["coef"][g][f])])
    print("low-point manifest: %d specs (stored %d); ids, specs, their integrals and one-point factors %s; largest "
          "relative difference of the coefficients per gauge %.1e" % (len(lo["specs"]), len(L["specs"]),
                                                                       "identical" if okl else "DIFFERENT", wl))
    # the deterministic part
    wd = max(rel(x, y) for f in S for g in S[f] for x, y in zip(det[f][g]["value"], S[f][g]["value"]))
    we = max(abs(x - y) / (1e-3 * abs(y) + 1e-12 * max(1.0, abs(v))) for f in S for g in S[f]
             for x, y, v in zip(det[f][g]["error"], S[f][g]["error"], S[f][g]["value"]))
    wer = max(abs(x - y) / abs(y) for f in S for g in S[f] for x, y in zip(det[f][g]["error"], S[f][g]["error"]) if y)
    print("d3-det.json: largest relative difference of the values %.1e, of their errors %.1e (%.2g of their "
          "tolerance)" % (wd, wer, we))
    for f in ("beta", "eta_phi2", "eta"):
        print("    %-9s dd %s" % (f, " ".join("%+.6f" % x for x in det[f]["dd"]["value"])))
    # the lists of the runs
    okp = lprod == lists(os.path.join(C.TROPICAL, "lists", "prod.txt"))
    okq = llow == lists(os.path.join(C.TROPICAL, "lists", "low.txt"))
    print("lists of the runs (ids, classes, specs): prod.txt %s, low.txt %s" % (
        "identical" if okp else "DIFFERENT", "identical" if okq else "DIFFERENT"))
    ok = okm and okl and okp and okq and wm <= 1e-12 and wl <= 1e-12 and wd <= 1e-12 and we <= 1
    C.verdict("L16", ok, "%d + %d integrals and their coefficients (%.0e), det (%.0e, errors %.0e), lists identical; "
              "%.0f s" % (len(m["integrals"]), len(lo["specs"]), max(wm, wl), wd, wer, time.time() - t0))


if __name__ == "__main__":
    main()
