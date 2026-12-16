#!/usr/bin/env python3
# L23_d1fourth.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# Check L23: in d = 1 the expansion to relative O(t^4), with its integrals evaluated exactly, reproduces d_4 of the
# O(N) anharmonic oscillator in four gauges.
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
"""L23 -- d = 1 at relative O(t^4): the expansion reproduces d_4 of the oscillator in four gauges.

Claim (the exact checks): at relative order t^4 the integrals of up to eight points are
evaluated exactly, in each gauge, by a sum of the closed-form integrand over the orderings of the points as subsets,
and the expansion reproduces d_4 of the oscillator in all four gauges, to 1.3e-17 for beta, 1.1e-17 for eta_phi2 and
8.4e-17 for eta, for N = 1 to 4.
Inputs: instanton/data/d4-pieces-d1/ (the twelve pieces of the term lists at relative order t^4: the list of the
delta rotation gauge for the gauges delta-delta and gaussian-delta, that of the Gaussian rotation gauge for
delta-gaussian1 and gaussian2-gaussian2; unreduced and reduced forms; every term a coefficient and its integrals),
d4-specs-d1.txt.xz (the 150034 integrals), d4-integrals-d1.txt.xz (their values in the four gauges, computed by
evalsub_d1 on a cluster on 2026-11-03: 22355 CPU s), d4-targets-d1.json (w^(4) of the exact series), the data of
check L10 for the orders t^1 to t^3, exact-d1.json; instanton/higher (d1fourth.py, d1.py, compose4.py, engine.py,
evalsub_d1.cpp), instanton/oscillator.py.  The term lists are stored, not generated here: their graphs are those of
checks L21 and L22, split into their point-connected components.
What is done:
  (a) d1fourth.py composes the stored integrals into w^(1..4) of the free energy, W2, W4 and dW2/dp^2 and, through
      the engine at four orders, into d_1..d_4 of beta, eta_phi2 (both schemes) and eta, for N = 1..4, in the four
      gauges and both forms, the vacuum part X4 from its own diagrams in every gauge; compared with the targets of
      the exact series and with exact-d1.json (about 13 minutes, 300 MB);
  (b) evalsub_d1 (built into checks/build) recomputes the 18 reference integrals of the cluster package (cores of
      seven and eight points, (x-y)^2 weights, subtracted vacuum integrals) and a sample of the stored ones (the
      first 40 of each number of points up to five), in the four gauges.
PASS: (a) |d_4 - exact| / |exact| <= 1e-12 for every function, N, gauge and form (found: at most 8.4e-17), every
w^(k) within 1e-12 of its target, no integral missing; (b) every recomputed value within 1e-15 of the stored one.
"""
import json
import lzma
import os
import sys
import tempfile

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

CLAIM = "d = 1 at relative O(t^4): the expansion reproduces d_4 of the oscillator in four gauges (the exact checks)"
QUICK = False
DATA = os.path.join(C.ROOT, "instanton", "data")
TOL_D, TOL_I = 1e-12, 1e-15
KEYS = {"beta": ("beta_paper", "beta_test"), "eta_phi2": ("eta_phi2_paper", "eta_phi2_test"), "eta": ("eta_paper",)}


def evalsub():
    """instanton/higher's evalsub_d1 built into checks/build"""
    out, src = os.path.join(C.BUILD, "evalsub_d1"), os.path.join(C.HIGHER, "evalsub_d1.cpp")
    if os.access(out, os.X_OK) and os.path.getmtime(out) >= os.path.getmtime(src):
        return out
    os.makedirs(C.BUILD, exist_ok=True)
    cmd = [os.environ.get("CXX", "g++"), "-O2", "-std=gnu++17", "-fopenmp", "-o", out, src, "-lquadmath"]
    st, so, se = C.run(cmd)
    if st:
        print("cannot build evalsub_d1: %s\n%s" % (" ".join(cmd), se[-800:]))
        return None
    return out


def values(path):
    """{id: [four values or None]} of an evalsub_d1 output, plain or .xz"""
    out = {}
    with (lzma.open(path, "rt") if path.endswith(".xz") else open(path)) as fh:
        for line in fh:
            if line.startswith("#") or not line.strip():
                continue
            p = line.split()
            out[int(p[0])] = [None if x == "nan" else float(x) for x in p[1:5]]
    return out


def main():
    tmp = tempfile.mkdtemp(prefix="L23-")
    # (a) the assembly
    jout = os.path.join(tmp, "d1fourth.json")
    st, so, se = C.python(os.path.join(C.HIGHER, "d1fourth.py"), "--json", jout)
    if st or not os.path.exists(jout):
        C.verdict("L23", False, "d1fourth.py failed: %s" % (se or so)[-600:].strip())
    with open(jout) as fh:
        J = json.load(fh)
    worst = {k: 0.0 for k in KEYS}
    wt, cases, missing = 0.0, 0, 0
    for form, G in J.items():
        for gauge, byN in G.items():
            for N, e in byN.items():
                if e.get("d4_relative") is None or e.get("x4_from") != "diagrams":
                    missing += 1
                    continue
                cases += 1
                for f, ks in KEYS.items():
                    worst[f] = max(worst[f], max(abs(e["d4_relative"][k]) for k in ks))
                for q, w in e["w_minus_target"].items():
                    wt = max(wt, max(abs(x) for x in w))
    oka = cases == 32 and not missing and all(v <= TOL_D for v in worst.values()) and wt <= TOL_D
    print("(a) %d cases (two forms, four gauges, N = 1..4), X4 from its diagrams in every gauge: |d4 - exact|/|exact| "
          "at most %.1e (beta), %.1e (eta_phi2), %.1e (eta); w^(1..4) within %.1e of their targets%s" % (
              cases, worst["beta"], worst["eta_phi2"], worst["eta"], wt,
              "" if not missing else "; %d cases with integrals MISSING" % missing))
    sys.stdout.flush()
    # (b) a sample of the integrals recomputed
    exe = evalsub()
    if not exe:
        C.verdict("L23", False, "evalsub_d1 could not be built")
    stored = values(os.path.join(DATA, "d4-integrals-d1.txt.xz"))
    ref = values(os.path.join(DATA, "d4-integrals-ref-d1.txt.xz"))
    specs, taken = [], {}
    with lzma.open(os.path.join(DATA, "d4-specs-ref-d1.txt.xz"), "rt") as fh:
        specs += [l for l in fh if l.strip()]
    nref = len(specs)
    with lzma.open(os.path.join(DATA, "d4-specs-d1.txt.xz"), "rt") as fh:
        for l in fh:
            p = l.split()
            n = int(p[1])
            if n <= 5 and taken.get(n, 0) < 40 and int(p[0]) not in ref:
                taken[n] = taken.get(n, 0) + 1
                specs.append(l)
    sp, out = os.path.join(tmp, "sample.specs"), os.path.join(tmp, "sample.out")
    with open(sp, "w") as fh:
        fh.writelines(specs)
    st, so, se = C.run([exe, sp, out], env=dict(os.environ, OMP_NUM_THREADS=C.THREADS))
    if st or not os.path.exists(out):
        C.verdict("L23", False, "evalsub_d1 failed: %s" % (se or so)[-600:].strip())
    new = values(out)
    worst_i, n, bad = 0.0, 0, 0
    for i, v in new.items():
        for g in range(4):
            for old in (stored.get(i, [None] * 4)[g], ref.get(i, [None] * 4)[g]):
                if old is None or v[g] is None:
                    continue
                n += 1
                d = abs(v[g] - old) / max(abs(old), 1e-30)
                worst_i = max(worst_i, d)
                bad += d > TOL_I
    okb = len(new) == len(specs) and n > 0 and not bad
    print("(b) evalsub_d1 on %d integrals (the %d reference ones and %s of the stored ones), four gauges: %d values "
          "compared with the stored ones, largest relative difference %.1e" % (
              len(new), nref, ", ".join("%d of %d points" % (c, k) for k, c in sorted(taken.items())), n, worst_i))
    C.verdict("L23", oka and okb, "d4 of the oscillator from the expansion at relative O(t^4) in four gauges and two "
              "forms, N = 1..4: relative deviation at most %.1e (beta), %.1e (eta_phi2), %.1e (eta); %d of the 150034 "
              "integrals recomputed to %.1e" % (worst["beta"], worst["eta_phi2"], worst["eta"], len(new), worst_i))


if __name__ == "__main__":
    main()
