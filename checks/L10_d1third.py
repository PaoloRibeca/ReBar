#!/usr/bin/env python3
# L10_d1third.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# Check L10: the expansion around the instanton to O(t^3) reproduces the exact series in d = 1 end to end: every new
# piece, four gauges, and d1, d2, d3 of the five functions.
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
"""L10 -- d = 1: the O(t^3) expansion against the exact series, from the d = 1 integrals of its term lists.

Claim (the corrections d2 and d3: "in d = 1 the whole chain reproduces the exact series"): in
one dimension (Poeschl-Teller kernels in closed form), the pieces of the O(t^3) term lists, evaluated with the
6855 distinct d = 1 integrals of the lists in four gauges (translations delta or Gaussian, rotations delta or
Gaussian: the delta rotation gauge list of generate.py delta, topogen.py's, in the first two, gen3rg.py's in the last two), composed into
w^(1), w^(2), w^(3) of the free energy, W2, W4 and dW2/dp^2, equal the relative corrections of the exact 250-order
series of the oscillator to about 1e-16 (the long-double floor of the integrals), the same in every gauge although
the pieces move by O(1 - 100) between gauges; through the engine they give d1, d2, d3 of beta, eta_phi2 (paper and
test schemes) and eta (paper scheme) of the exact series (instanton/data/exact-d1.json) to about 2e-15.

Inputs: instanton/data/d3-pieces-d1.json.xz (the pieces as combinations of integrals, export3.py),
d3-specs-d1.txt.xz (the integrals), d3-integrals-d1.txt.xz (their values, eval2_d1), d3-targets-d1.json (the
w's of the exact series: factorial-series fits of 250 exact orders), exact-d1.json; instanton/higher (d1.py,
compose3.py, engine.py, eval2_d1.cpp), instanton/oscillator.py (the exact perturbative input).
What runs:
  (a) d1.compute(): the composed w's minus the targets at orders 1, 2, 3 and the engine's d1..d3 minus the exact
      ones; quick: the unreduced lists in the gauges delta-delta and delta-gaussian1 (one of each list); with
      REBAR_L10_FULL=1 the four gauges and both forms (3 minutes);
  (b) eval2_d1 (built into checks/build) recomputes a sample of the stored integrals (ten of each number of
      points 1..4 and one of 5 and 6, with few lines; their values must be the stored strings);
  (c) with REBAR_L10_FULL=1, the term lists are regenerated (generate.py, about 6 minutes the first time) and
      export3.py's pieces3.json and specs.txt must equal the stored ones.
PASS: (a) |w - target| <= 2e-16 at every order and gauge, the spread of w^(3) over gauges and forms <= 2e-16,
|d - exact| < 2.5e-15 (2e-15 to one significant digit, as the paper states) for d1..d3 of every function, in
both modes; (b) identical; (c) identical.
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

CLAIM = ("d = 1: the O(t^3) term lists with their 6855 d = 1 integrals give the w^(1..3) of the exact series to "
         "1e-16 in four gauges and d1..d3 of the five functions to 2e-15")
QUICK = True
DATA = os.path.join(C.ROOT, "instanton", "data")


def sample_specs(n_per=10):
    """a sample of the stored integrals: the first n_per of each number of points (6 points: 1) whose cost
    estimate is small, by the spec's point count"""
    out, count = [], {}
    with lzma.open(os.path.join(DATA, "d3-specs-d1.txt.xz"), "rt") as fh:
        for line in fh:
            p = line.split()
            n = int(p[1])
            k = count.get(n, 0)
            lim = 1 if n >= 5 else n_per
            # small cores: at most 6 lines
            ne = int(p[2 + n])
            if k < lim and ne <= (6 if n < 5 else 5):
                out.append(line)
                count[n] = k + 1
    return out


def main():
    t0 = time.time()
    full = os.environ.get("REBAR_L10_FULL") == "1"
    D1 = C.load("d1", os.path.join(C.HIGHER, "d1.py"))
    gauges, forms = ("0123", ("unreduced", "reduced")) if full else ("02", ("unreduced",))
    res, T = D1.compute(gauges=gauges, forms=forms)
    ws = float(D1.worst(res, "dw"))
    w3 = float(D1.worst(res, "dw", 3))
    dd = {j: float(D1.worst(res, "dd", j)) for j in (1, 2, 3)}
    spread = 0.0
    for N in (1, 2, 3, 4):
        for f in ("f", "w2", "w4", "w2p"):
            have = [r["w"][f][3] for (form, g, n), r in res.items() if n == N and r["w"][f][3] is not None]
            spread = max(spread, float(max(have) - min(have)))
    missing = sum(1 for r in res.values() for f in r["w"] if r["w"][f][3] is None)
    print("(a) gauges %s, forms %s: %d gauge/form/N combinations, %d w^(3) missing" % (
        ",".join(D1.GAUGES[int(g)] for g in gauges), ", ".join(forms), len(res), missing))
    print("    largest |w - target|, orders 1..3: %.1e (order 3: %.1e); spread of w^(3) over gauges and forms %.1e" % (
        ws, w3, spread))
    for k in D1.KEYS:
        print("    %-15s |d1 - exact| %.1e  |d2 - exact| %.1e  |d3 - exact| %.1e" % (
            k, *(float(D1.worst(res, "dd", j, [k])) for j in (1, 2, 3))))
    pcs = res[("unreduced", 0, 3)]["pieces"]
    pcs2 = res[("unreduced", 2, 3)]["pieces"]
    print("    N = 3, delta-delta | delta-gaussian1: T5 %.3f | %.3f, S5 %.1f | %.1f, X3 %.7f | %.7f" % (
        pcs["T5"], pcs2["T5"], pcs["S5"], pcs2["S5"], pcs["X3"], pcs2["X3"]))
    print("    d3(eta) = %s" % "  ".join("N=%d %+.13f" % (N, res[("unreduced", 0, N)]["engine"]["eta_paper"][2])
                                         for N in (1, 2, 3, 4)))
    oka = missing == 0 and ws <= 2e-16 and spread <= 2e-16 and max(dd.values()) < 2.5e-15
    # (b)
    exe = C.eval_d1()
    okb = exe is not None
    nb = 0
    if exe:
        lines = sample_specs()
        stored = {}
        with lzma.open(os.path.join(DATA, "d3-integrals-d1.txt.xz"), "rt") as fh:
            for line in fh:
                if not line.startswith("#"):
                    p = line.split()
                    stored[int(p[0])] = p[1:5]
        with tempfile.TemporaryDirectory() as tmp:
            sp, out = os.path.join(tmp, "specs.txt"), os.path.join(tmp, "out.txt")
            with open(sp, "w") as fh:
                fh.writelines(lines)
            t1 = time.time()
            st, so, se = C.run([exe, sp, out, "--gauges", "0,2"])
            got = {}
            if not st:
                for line in open(out):
                    if not line.startswith("#"):
                        p = line.split()
                        got[int(p[0])] = p[1:5]
        bad = []
        for i, v in got.items():
            for g in (0, 2):
                if stored[i][g] != "nan" and v[g] != stored[i][g]:
                    bad.append((i, g, v[g], stored[i][g]))
        nb = len(got)
        okb = not st and nb == len(lines) and not bad
        print("(b) eval2_d1 on %d stored integrals (points %s), gauges delta-delta and delta-gaussian1 (%.0f s): %s" % (
            nb, ",".join(sorted(set(l.split()[1] for l in lines))), time.time() - t1,
            "identical to the stored values" if okb else "%d DIFFER %s" % (len(bad), bad[:3])))
    # (c)
    okc = True
    if full:
        d = C.higher_terms("export")
        for name, stored in (("pieces3.json", "d3-pieces-d1.json.xz"), ("specs.txt", "d3-specs-d1.txt.xz")):
            with lzma.open(os.path.join(DATA, stored), "rt") as fh, open(os.path.join(d, name)) as gh:
                same = fh.read() == gh.read()
            okc = okc and same
            print("(c) regenerated %s: %s instanton/data/%s" % (name, "identical to" if same else "DIFFERENT from", stored))
    else:
        print("(c) the regeneration of the term lists: with REBAR_L10_FULL=1")
    ok = oka and okb and okc
    C.verdict("L10", ok, "%s: |w - target| <= %.1e, spread of w^(3) %.1e, |d1..d3 - exact| <= %.1e; %d integrals "
              "recomputed identical%s; %.0f s" % ("4 gauges x 2 forms" if full else "2 gauges", ws, spread,
                                                  max(dd.values()), nb, "; term lists regenerated identical" if full
                                                  else "", time.time() - t0))


if __name__ == "__main__":
    main()
