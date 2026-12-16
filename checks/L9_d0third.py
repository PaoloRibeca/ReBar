#!/usr/bin/env python3
# L9_d0third.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# Check L9: the expansion around the instanton to O(t^3) is exact in d = 0, where it must equal the Laplace expansion
# of an ordinary integral.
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
"""L9 -- d = 0: the generated O(t^3) expansion equals the Laplace expansion, and gives the exact d1, d2, d3.

Claim (the corrections d2 and d3: "the expansion is exact in d = 0"): in zero dimensions the
pieces of the term lists of instanton/higher/generate.py (delta: those of instanton/topological/topogen.py, from the
bare topologies and the rules file; rotgauss: those of gen3.py in the Gaussian rotation gauge; every vertex,
counterterm and Jacobian term to O(t^3)),
composed into the relative corrections w^(1), w^(2), w^(3) of the free energy, W2 and W4 (compose3.py), equal
the direct Laplace expansion of the O(N) integral with a source around its saddle (d0direct3.py) as exact
rationals: N = 1..6, no counterterm, MPR's and a generic one (c1..c4 = 1/3, -2/5, 3/7, -5/11), the delta rotation
gauge and the Gaussian one (s_r = 1, 4, 1/3, with the Jacobian of the coset), unreduced and reduced; through the
engine they give exactly the d1, d2, d3 of beta and eta_phi2 of the exact transseries of the d = 0 model
(zerodim3.py); these agree with the large-order behaviour of the stored 100-order exact series
(instanton/data/exact-d0-K100.json); and each deliberate alteration of the expansion is detected.

Inputs: instanton/topological/topogen.py with graphs/bin/topologies; instanton/higher (gen.py, gen3.py, poly.py, reduce.py, compose3.py, d0direct3.py, series.py, engine.py,
zerodim3.py; generate.py writes the term lists, cached in checks/build/cache/higher-*), instanton/exact
(asymptotics.py, d0.py), instanton/data/exact-d0-K100.json.
What runs:
  (a) the d = 0 values of the generated pieces (L = -1/2, L_T = s_r, G0 = 1, Phi = 1, every x-dependent weight
      0) for the delta list (both forms) and the Gaussian rotation gauge list, against d0direct3.direct();
  (b) the bare and MPR w's of (a) against zerodim3.compute() (exact moments); the generated w's in the exact
      bare transseries of the model, through engine.dn_all(nmax = 3), against zerodim3's d1, d2, d3;
  (c) Richardson extrapolation (order 12, k = 88..100) of the ratios r_k of the stored series, N = 1..4: d1 from
      k (r_k - 1), d2 from k^2 (r_k - 1 - d1/k) and d3 from k^3 (r_k - 1 - d1/k - d2/k^2) with the exact lower
      corrections of (b), against the exact ones (tolerances 1e-6, 1e-6, 1e-4: the extrapolation's precision);
  (d) negative controls on the Gaussian list, N = 2, 3, 5: dropping the q^5, q^6 Jacobian terms, the order-5, 6
      rotation-gauge terms, the c3 vertices, the subtraction of the perturbative vacuum at t^3, K4TT, or setting
      <Y1 Y1 Y2 Y2> to zero, must each break (a); the unaltered list must pass.
PASS: (a) every case exact; (b) exact; (c) within the tolerances; (d) every alteration fails, the unaltered passes.
The term lists take about 2.5 minutes on one core the first time (cached afterwards); the check then about 40 s.
"""
import decimal
import json
import os
import sys
import time
from fractions import Fraction as Fr

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

CLAIM = ("d = 0: the O(t^3) expansion equals the Laplace expansion exactly (N = 1..6, three counterterms, delta and "
         "Gaussian rotation gauges, both forms), gives the exact d1..d3 through the engine, agrees with 100 exact "
         "orders, and each alteration of it is detected")
QUICK = True
sys.path.insert(0, C.HIGHER)
ZERO_FACTORS = {"LapPhi", "x2", "xdPhi", "ddPhi", "dPhi", "xPhi", "xxdPhi", "gradPhi2"}
D0 = {"A": Fr(1, 4), "I2": Fr(1), "I1": Fr(1), "d": Fr(0), "J1": Fr(0), "H3": Fr(0)}
D0.update({"I%d" % k: Fr(1) for k in range(3, 20)})
CTS = lambda N: ((0, 0, 0, 0), (-(N + 2), 2 * (N + 2), 0, 0), (Fr(1, 3), Fr(-2, 5), Fr(3, 7), Fr(-5, 11)))


def value_d0(key, subG0, sr):
    desc, edges, r2, chains = key
    if chains or r2:
        return Fr(0)
    for d in desc:
        for f in d:
            if f in ZERO_FACTORS:
                return Fr(0)
    v = Fr(1)
    for i, j, t in edges:
        v *= {"L": Fr(-1, 2), "LT": sr, "G0": Fr(1)}[t]
    if subG0:
        v -= 1
    return v


def pieces_d0(G3, Poly, terms, sr):
    out = {}
    for q, byo in terms.items():
        for o, ts in byo.items():
            tot = Poly(0)
            for t in ts:
                v = value_d0(t.key, t.subG0, sr)
                if v != 0:
                    tot = tot + t.coeff * v
            if q == "X":
                tot = tot + G3.constants().get(o, Poly(0))
            out[G3.PIECES[(q, o)]] = tot.subs(dict(D0, sr=sr))
    return out


def agree(C3, DD, pcs, N, cts, k4tt=None):
    ref = DD.direct(N, *cts)
    vals = {"N": Fr(N), "c1": Fr(cts[0]), "c2": Fr(cts[1]), "c3": Fr(cts[2]), "c4": Fr(cts[3])}
    q = {k: p.subs(vals).const() for k, p in pcs.items()}
    if k4tt is not None:
        q["K4TT"] = q["K4TT"] * k4tt(N)
    w = C3.compose(N, q, Fr(1))
    return w, all(w[f][1:4] == ref[g][1:4] for f, g in (("f", "F"), ("w2", "w2"), ("w4", "w4")))


def main():
    t0 = time.time()
    G3 = C.load("gen3", os.path.join(C.HIGHER, "gen3.py"))
    C3 = C.load("compose3", os.path.join(C.HIGHER, "compose3.py"))
    DD = C.load("d0direct3", os.path.join(C.HIGHER, "d0direct3.py"))
    R = C.load("reduce", os.path.join(C.HIGHER, "reduce.py"))
    E = C.load("engine", os.path.join(C.HIGHER, "engine.py"))
    Z = C.load("zerodim3", os.path.join(C.HIGHER, "zerodim3.py"))
    TIO = C.load("termio", os.path.join(C.HIGHER, "termio.py"))
    Poly = sys.modules["poly"].Poly
    d = C.higher_terms("delta")
    C.higher_terms("rotgauss")
    print("term lists: %s (%.0f s)" % (C.rel(d), time.time() - t0))
    load = lambda f: TIO.load_terms(os.path.join(d, f))["terms"]
    lists = {"delta, unreduced": (load("terms3.json"), (Fr(0),)),
             "delta, reduced": (load("terms3-red.json"), (Fr(0),)),
             "Gaussian rotations": (load("terms3-rotgauss.json"), (Fr(0), Fr(1), Fr(4), Fr(1, 3)))}
    # (a)
    ok, wgen, cases = True, {}, 0
    for name, (terms, srs) in lists.items():
        bad = 0
        for sr in srs:
            pcs = pieces_d0(G3, Poly, terms, sr)
            for N in range(1, 7):
                if N == 1 and sr != 0:
                    continue
                for cts in CTS(N):
                    w, good = agree(C3, DD, pcs, N, cts)
                    cases += 1
                    bad += not good
                    if name == "delta, unreduced" and cts[2] == 0 and cts[0] in (0, -(N + 2)):
                        wgen[(N, "bare" if cts[0] == 0 else "mpr")] = w
        print("(a) %-20s s_r %-14s: %s" % (name, ",".join(map(str, srs)), "all exact" if not bad else "%d MISMATCHES" % bad))
        ok = ok and not bad
    print("    %d cases (N = 1..6, three counterterms; f3, w2^(3), w4^(3) with the lower orders)" % cases)
    # (b)
    okb, ex = True, {}
    for N in range(1, 7):
        zr = Z.compute(N)
        ex[N] = zr["bare"]
        for lab in ("bare", "mpr"):
            w = wgen[(N, lab)]
            okb = okb and w["w2"][1:4] == zr[lab]["w2"] and w["w4"][1:4] == zr[lab]["w4"] and w["f"][1:4] == zr[lab]["X"]
        E.set_P(10)
        W2, W4, lnZ = Z.bare(N)
        w = wgen[(N, "bare")]
        jm2, jm4 = W2.tr.jmin(), W4.tr.jmin()
        dW2 = E.Tr(W2.tr.A, W2.tr.beta0, {jm2 + i: W2.tr.c[jm2] * w["w2"][i] for i in range(4)}, jm2 + 3)
        dW4 = E.Tr(W4.tr.A, W4.tr.beta0, {jm4 + i: W4.tr.c[jm4] * w["w4"][i] for i in range(4)}, jm4 + 3)
        g2 = E.TS.ps_inv(W2.p)
        g4 = E.TS.ps_scal(E.TS.ps_mul(W4.p, E.TS.ps_pow(g2, 4)), -1)
        res = E.dn_all(0, Fr(N + 8, 6), g2, g4, [1], dW2, dW4, nmax=3)
        db, de = res[("test", "beta")][0], res[("test", "eta_phi2")][0]
        okb = okb and list(db) == list(zr["bare"]["beta"]) and list(de) == list(zr["bare"]["eta_phi2"])
        print("(b) N=%d  d1..d3 beta %-34s eta_phi2 %s" % (N, " ".join(map(str, db)), " ".join(map(str, de))))
    print("    generated w's = the exact moments' (bare and MPR), d1..d3 through the engine = the exact transseries': %s"
          % ("exact" if okb else "MISMATCH"))
    # (c)
    AS = C.load("asymptotics", os.path.join(C.ROOT, "instanton", "exact", "asymptotics.py"))
    D0M = C.load("d0", os.path.join(C.ROOT, "instanton", "exact", "d0.py"))
    with open(os.path.join(C.ROOT, "instanton", "data", "exact-d0-K100.json")) as fh:
        stored = json.load(fh)
    decimal.getcontext().prec = D0M.PREC
    worst = [0.0, 0.0, 0.0]
    for N in (1, 2, 3, 4):
        for f in ("beta", "eta_phi2"):
            rd = D0M.ratios(N, f, [decimal.Decimal(x) for x in stored["series"][str(N)][f]])
            e1, e2, e3 = (decimal.Decimal(x.numerator) / decimal.Decimal(x.denominator) for x in ex[N][f])
            ds = [AS.richardson({k: k * (r - 1) for k, r in rd.items()}, 88, 12),
                  AS.richardson({k: k * k * (r - 1 - e1 / k) for k, r in rd.items()}, 88, 12),
                  AS.richardson({k: k ** 3 * (r - 1 - e1 / k - e2 / k / k) for k, r in rd.items()}, 88, 12)]
            for j, x in enumerate((e1, e2, e3)):
                worst[j] = max(worst[j], abs(float(ds[j] - x)))
            print("(c) N=%d %-9s Richardson d1 %+.10f d2 %+.10f d3 %+.8f   exact %+.10f %+.10f %+.8f" % (
                N, f, ds[0], ds[1], ds[2], e1, e2, e3))
    okc = worst[0] < 1e-6 and worst[1] < 1e-6 and worst[2] < 1e-4
    print("    largest differences d1 %.1e, d2 %.1e, d3 %.1e (tolerances 1e-6, 1e-6, 1e-4)  %s" % (
        *worst, "OK" if okc else "MISMATCH"))
    # (d)
    terms = lists["Gaussian rotations"][0]

    def run(tl, k4tt=None):
        good = True
        for sr in (Fr(0), Fr(1)):
            pc = pieces_d0(G3, Poly, tl, sr)
            for N in (2, 3, 5):
                for cts in CTS(N):
                    good = good and agree(C3, DD, pc, N, cts, k4tt)[1]
        return good

    def drop(pred):
        return {q: {o: [t for t in ts if not pred(q, o, t)] for o, ts in byo.items()} for q, byo in terms.items()}

    org = lambda t, test: any(test(x) for o in t.origin for x in o)
    controls = (("the q^5, q^6 Jacobian terms dropped", drop(lambda q, o, t: org(t, lambda x: "J6_q6" in x or "J5_q5" in x)), None),
                ("the order-5, 6 rotation-gauge terms dropped", drop(lambda q, o, t: org(t, lambda x: x[:2] in ("R5", "R6"))), None),
                ("the c3 vertices L5, C3a, C3b dropped", drop(lambda q, o, t: org(t, lambda x: x in ("L5", "C3a", "C3b"))), None),
                ("the perturbative vacuum (subG0) at t^3 dropped", drop(lambda q, o, t: q == "X" and o == 6 and t.subG0), None),
                ("K4TT dropped", drop(lambda q, o, t: q == "KTTTT"), None),
                ("<Y1 Y1 Y2 Y2> = 0 (K4TT rescaled by 3/(N+1))", terms, lambda N: Fr(3, N + 1)))
    okd = run(terms)
    print("(d) unaltered: %s" % ("passes" if okd else "FAILS"))
    for name, tl, k4 in controls:
        r = run(tl, k4)
        okd = okd and not r
        print("    %-48s %s" % (name, "fails, as it must" if not r else "PASSES (BAD)"))
    ok = ok and okb and okc and okd
    C.verdict("L9", ok, "%d d = 0 cases exact (f3, w2^(3), w4^(3)); d1..d3 of beta, eta_phi2 exact through the engine, "
              "N = 1..6; 100 exact orders agree (d1 %.0e, d2 %.0e, d3 %.0e); 6 negative controls fail; %.0f s" % (
                  cases, worst[0], worst[1], worst[2], time.time() - t0))


if __name__ == "__main__":
    main()
