#!/usr/bin/env python3
# L26_d1assembly.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# Check L26: the assembly of d3 and d4 in d = 3 (the offsets at the third- and fourth-order pieces = 0, with the
# products of lower-order pieces, plus the sensitivities times the sums with the linear weights of the manifests),
# run on the pieces of the d = 1 expansion, gives the exact d3 and d4 of the oscillator in the four d = 1 gauges.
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
"""L26 -- the d = 3 assembly of d3 and d4 is the composition that d = 1 validates.

Claim (the expansion around the instanton and the exact checks: d3 and d4 from the connected pieces): the relative corrections w^(3),
w^(4) are composed from the connected pieces of the expansion, products of pieces of lower order included
(instanton/higher/compose3.py, compose4.py, which checks L10 and L23 validate in d = 1); in d = 3, where every
integral of order t^3 (t^4) carries the part of d3 (d4) linear in the pieces of that order, d3 is the engine at the
third-order pieces = 0 (higher/d3.py: expansion_point, compose3.products) plus the sensitivities times the sums of the
integrals, whose coefficients are the linear weights of the manifests (higher/cost3.py: omega), and d4 likewise
(higher/sens4.py: expansion_point, compose4.products; the linear weights of d4,
instanton/ledger/d4/inputs/weights4.json).  The same assembly on the pieces of the d = 1 expansion must give the exact
d3 and d4 of the oscillator; leaving out the products of lower-order pieces 
them) must miss them.
Inputs: instanton/higher (compose3.py, compose4.py, cost3.py, d3.py, sens4.py, d1.py, d1fourth.py, engine.py),
instanton/oscillator.py; the d = 1 pieces and integrals of checks L10 and L23 (instanton/data/d3-pieces-d1.json.xz,
d3-integrals-d1.txt.xz, d4-pieces-d1/, d4-integrals-d1.txt.xz), exact-d1.json; ledger/d4/inputs/weights4.json.
What runs:
  (a) piece by piece: the linear weights of the manifests of d3 (cost3.omega) against compose3.linear, with the
      instanton constants of d = 3 and of d = 1 (exact rationals); the weights dw of d4 against
      compose4.linear (d = 3), and its coefficients W = g4 dw;
  (b) d = 1, bare, the four gauges (delta-delta, gaussian-delta, delta-gaussian1, gaussian2-gaussian2), the unreduced
      term lists, N = 1..4, exact rationals: d3 = engine(d3.py's expansion point) + the exact sensitivities times the
      sums omega . P3 of the third-order pieces P3; d4 = engine at four orders (sens4.py's expansion point, the full
      w^(3) included) + g4 . (compose4.linear . P4); against data/exact-d1.json; the negative controls: the same
      without the products (the offset at w^(3) = 0, resp. at w^(3) linear and w^(4) = 0), which must miss.
      REBAR_L26_ASSEMBLY=linear: the verdict on the assembly without the products instead (it must then FAIL).
      The expansion points (d3.py's and sens4.py's expansion_point), the gradients in the w^(3), w^(4)
      (higher/engine.py's affine, which d3.py and tools/ledger-assemble.py call with the engines of d = 3) and the
      sum d_n = offset + gradient . sums (engine.assemble, which d3.py calls) are the production code, here with the
      engines of d = 1 passed in.
PASS: (a) every weight equal to its derivative from compose3 / compose4 within 1e-12 (relative); (b) |d3 - exact|
and |d4 - exact| <= 1e-12 (relative) for beta, eta_phi2 (both schemes) and eta, every gauge and N = 1..4 (found:
8.1e-16 and 8.4e-17), and every negative control off by more than 1e-3 (relative) somewhere at every N >= 2 and
for beta at N = 1.  About 12 minutes.
"""
import os
import sys
import time
from decimal import Decimal as D
from fractions import Fraction as Fr

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

sys.path.insert(0, C.HIGHER)
sys.path.insert(0, os.path.dirname(C.HIGHER))
import compose3 as C3  # noqa: E402
import compose4 as C4  # noqa: E402
import cost3  # noqa: E402
import d1 as D1  # noqa: E402
import d1fourth as D14  # noqa: E402
import engine as E  # noqa: E402
import d3 as D3  # noqa: E402
import inputs as IN  # noqa: E402
import sens4 as S4  # noqa: E402

CLAIM = ("the assembly of d3 and d4 in d = 3 (offsets at the third- and fourth-order pieces = 0, with the products of "
         "lower-order pieces, plus the sensitivities times the linear sums) gives on the d = 1 pieces the exact d3 and "
         "d4 of the oscillator in four gauges, and fails without the products (the expansion around the instanton and the exact checks)")
QUICK = False
TOL, MISS = 1e-12, 1e-3
KEYS = ("beta_paper", "eta_phi2_paper", "eta_paper", "beta_test", "eta_phi2_test")
WS = ("w2", "w4", "w2p")
FORM = "unreduced"


def weights_check():
    """(a): the largest relative difference of the linear weights from compose3 / compose4"""
    w3, w1, w4, wW = 0.0, 0.0, 0.0, 0.0
    I1, J1 = cost3.I1, cost3.J1
    I1d, J1d = Fr(D1.I1), Fr(D1.J1)
    W4 = IN.load_json(os.path.join(C.ROOT, "instanton", "ledger", "d4", "inputs", "weights4.json"))
    rel = lambda a, b: abs(a - b) / max(abs(a), abs(b)) if a != b else 0.0
    for N in range(5):
        lin = C3.linear(N, Fr(I1), Fr(J1), Fr(0))
        om = cost3.omega(N)
        lin1 = C3.linear(N, I1d, J1d, Fr(0))
        om1 = cost3.omega(N, I1d, J1d)
        for w in WS:
            for p in C3.THIRD:
                w3 = max(w3, rel(float(lin[w][p]), float(om[w].get(p, 0))))
                w1 = max(w1, rel(float(lin1[w][p]), float(om1[w].get(p, 0))))
        lin4 = C4.linear(N, I1, J1)
        for w in WS:
            for p in C4.FOURTH:
                w4 = max(w4, rel(lin4[w][p], W4["dw"][str(N)][w].get(p, 0.0)))
        for f in ("beta", "eta_phi2", "eta"):
            for p in C4.FOURTH:
                v = sum(W4["g4"][str(N)][f][w] * W4["dw"][str(N)][w].get(p, 0.0) for w in WS)
                wW = max(wW, rel(v, W4["W"][str(N)][f][p]) if max(abs(v), abs(W4["W"][str(N)][f][p])) > 1e-300 else 0.0)
    return w3, w1, w4, wW


def engine3(N, w):
    """d1.py's engine (its Decimals of 50 digits as Fractions)"""
    return {k: [Fr(x) for x in v] for k, v in D1.engine(N, {f: w[f] for f in WS}).items()}


def engine4(N, w):
    e = D14.engine4(N, {f: [Fr(x) for x in w[f]] for f in WS}, 14)
    return {k: [Fr(x) for x in v] for k, v in e.items()}


def main():
    t0 = time.time()
    linear = os.environ.get("REBAR_L26_ASSEMBLY") == "linear"
    w3, w1, w4, wW = weights_check()
    oka = max(w3, w1, w4, wW) <= TOL
    print("(a) the linear weights of the manifests of d3 (cost3.omega) against compose3.linear: d = 3 %.1e, d = 1 "
          "%.1e; those of d4 (weights4.json dw) against compose4.linear %.1e, its coefficients W = g4 dw "
          "%.1e" % (w3, w1, w4, wW))
    sys.stdout.flush()
    P3 = D1.read_pieces()
    vals3 = D1.read_values()
    vals4 = D14.read_values(IN.data_path("d4-integrals-d1.txt.xz"))
    ex = IN.exact_d1()["N"]
    I1, J1 = Fr(D1.I1), Fr(D1.J1)
    worst = {"d3": 0.0, "d4": 0.0, "d3_lin": {}, "d4_lin": {}, "d4_w4lin": {}}
    cases, missing = 0, []
    loaded, NP = None, None
    for g in range(4):
        sname = D14.SET_OF[g]
        if loaded != sname:
            NP, loaded = D14.load_new(sname, FORM), sname
        for N in (1, 2, 3, 4):
            q = D1.pieces(P3, vals3, g, N, FORM)
            q.update(D14.new_pieces(NP, vals4, g, N))
            if any(v is None for v in q.values()):
                missing.append("%s N=%d %s" % (D1.GAUGES[g], N, [k for k, v in q.items() if v is None]))
                continue
            cases += 1
            qf = {k: Fr(v) for k, v in q.items()}
            # third order: the engine at d3.py's expansion point, its sensitivities, the sums with cost3's weights
            # (engine.affine and engine.assemble: the code of d3.py and ledger-assemble.py, with the engines of d = 1)
            pt = D3.expansion_point(N, qf, I1, J1)
            e0, ga = E.affine(lambda x, N=N: engine3(N, x), pt, 3)
            sens = {w: {k: ga[w][k][2] for k in KEYS} for w in WS}
            om = cost3.omega(N, I1, J1)
            L3 = {w: sum(Fr(om[w].get(p, 0)) * qf[p] for p in C3.THIRD) for w in WS}
            pz = {k: list(v) for k, v in pt.items()}
            for w in WS:
                pz[w][3] = Fr(0)
            ez = engine3(N, pz)
            # fourth order: the engine at sens4.py's expansion point, g4, the sums with compose4's weights
            p4 = S4.expansion_point(N, qf, I1, J1)
            f0, gb = E.affine(lambda x, N=N: engine4(N, x), p4, 4)
            g4 = {w: {k: gb[w][k][3] for k in KEYS} for w in WS}
            lin4 = C4.linear(N, I1, J1, Fr(0))
            L4 = {w: sum(lin4[w][p] * qf[p] for p in C4.FOURTH) for w in WS}
            # the controls: w^(4) linear at the full w^(3); the pipeline before the products (w^(3), w^(4) linear)
            pl = {k: list(v) for k, v in p4.items()}
            for w in WS:
                pl[w][4] = Fr(0)
            fl = engine4(N, pl)
            pp = {k: list(v) for k, v in pl.items()}
            for w in WS:
                pp[w][3] = L3[w]
            fp = engine4(N, pp)
            for k in KEYS:
                x3 = Fr(D(ex[str(N)][k]["d3"]["value"]))
                x4 = Fr(D(ex[str(N)][k]["d4"]["value"]))
                d3 = E.assemble(e0[k][2], {w: sens[w][k] for w in WS}, L3)
                d3l = ez[k][2] + sum(sens[w][k] * L3[w] for w in WS)
                d4 = E.assemble(f0[k][3], {w: g4[w][k] for w in WS}, L4)
                d4w = fl[k][3] + sum(g4[w][k] * L4[w] for w in WS)
                d4p = fp[k][3] + sum(g4[w][k] * L4[w] for w in WS)
                r = lambda a, b: float(abs(a - b) / abs(b))
                worst["d3"] = max(worst["d3"], r(d3l if linear else d3, x3))
                worst["d4"] = max(worst["d4"], r(d4p if linear else d4, x4))
                for name, v, x in (("d3_lin", d3l, x3), ("d4_lin", d4p, x4), ("d4_w4lin", d4w, x4)):
                    worst[name][(N, k)] = max(worst[name].get((N, k), 0.0), r(v, x))
                if k in ("beta_paper", "eta_phi2_paper", "eta_paper"):
                    print("  %-19s N=%d %-15s d3 %+.10f (exact %+.10f; %.1e) | without the products %+.6f | d4 "
                          "%+.8f (exact %+.8f; %.1e) | w^(4) linear %+.4f | both linear %+.4f" % (
                              D1.GAUGES[g], N, k, float(d3), float(x3), r(d3, x3), float(d3l), float(d4), float(x4),
                              r(d4, x4), float(d4w), float(d4p)))
            sys.stdout.flush()
    # the controls must miss: somewhere at every N >= 2, and for beta at N = 1
    ctl = {}
    for name in ("d3_lin", "d4_lin", "d4_w4lin"):
        t = worst[name]
        ctl[name] = all(max(v for (n, k), v in t.items() if n == N) > MISS for N in (2, 3, 4)) and \
            t[(1, "beta_paper")] > MISS
        print("(b) control %-9s: largest relative miss per N %s: %s" % (
            name, " ".join("N=%d %.1e" % (N, max(v for (n, k), v in t.items() if n == N)) for N in (1, 2, 3, 4)),
            "misses, as it must" if ctl[name] else "DOES NOT MISS"))
    okb = cases == 16 and not missing and worst["d3"] <= TOL and worst["d4"] <= TOL and all(ctl.values())
    print("(b) %d cases (four gauges, N = 1..4, %s form)%s: |d3 - exact|/|exact| at most %.1e, |d4 - exact|/|exact| at "
          "most %.1e%s; %.0f s" % (cases, FORM, "" if not missing else "; MISSING " + "; ".join(missing), worst["d3"],
                                   worst["d4"], " (THE ASSEMBLY WITHOUT THE PRODUCTS, REBAR_L26_ASSEMBLY=linear)"
                                   if linear else "", time.time() - t0))
    C.verdict("L26", oka and okb, "the linear weights of the d3 manifests and of d4 equal compose3's and "
              "compose4's derivatives to %.1e; the d = 3 assembly%s on the d = 1 pieces, four gauges, N = 1..4: d3 to "
              "%.1e, d4 to %.1e of the exact values; without the products it misses by up to %.0f%% (d3) and %.0f%% "
              "(d4)" % (max(w3, w1, w4, wW), " WITHOUT THE PRODUCTS" if linear else "", worst["d3"], worst["d4"],
                        100 * max(worst["d3_lin"].values()), 100 * max(worst["d4_lin"].values())))


if __name__ == "__main__":
    main()
