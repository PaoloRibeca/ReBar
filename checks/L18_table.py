#!/usr/bin/env python3
# L18_table.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# Check L18: the correction of the table of the propagators, measured on the GPUs for every integral of d2 and d3,
# follows from the stored values of the integrals, with the measured orders of convergence, and changes d2 and d3 by
# what the paper states, far below the errors of d3.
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
"""L18 -- the correction of the table of the propagators: its totals, the orders, the bound of the order.

Claim (the integrals of d2 and d3, "The table of the propagators"): every integral of the GPU
runs (the 11 multi-point integrals of d2, the 404 + 3888 of the manifests of d3) was sampled again in 8 replicas on
the tables of steps h, h/2, h/4 and of step h with twice the angular nodes; the error of the table is alpha h + alpha' h^4
(alpha' h^4 the cubic interpolation's, alpha h that of the continuation of the kernels beyond the edge of the table from a
node that moves with the step), and the correction to the continuum applied is C = 14/15 D1 + 32/15 D2 + 16/15 Da
(higher/tablecorr.py, for every integral); the runs' correction, Richardson at order 4, C4 = D1 + 16/15 (D2 + Da), is
stored per integral and gauge in instanton/data/d3-gpu-table.txt.xz; summed with the gradient of d2 and the
coefficients of the manifests, these values give the totals of the merge of the runs (stored in the same file: d2
and d3 per function, N, gauge and gauge difference, values and errors, at orders 4 and 2); the table run's own
estimates of the integrals on the h = 0.025 table agree with those of the runs, from other samples; the order p of
D2/D1 = 2^-p is about 4 for the integrals without factors (x_i - x_j)^2 and about 2 for those with them, and the
angular difference is below 1e-2 of D1 in every class; d2 and d3 (instanton/generated) contain exactly the correction
applied; it moves d2 by less than its error and d3 by less than 0.03 of its error, and Richardson at order 4 would
move d3 by less than 3e-3 (beta, eta_phi2) and 0.5 (eta).  For d4 the correction was measured in the same way on
every multi-point factor (MPF), 8 replicas on each of the four tables with the same samples
(instanton/ledger/d4/tablecorr-d4.txt.xz); the order of the error is about 4 for the MPFs without factors (x_i -
x_j)^2 or weights x^2 and for those with them, the angular difference is below 1e-3 of D1, 13 small classes depart
from order 4 (data/d4-tab-run.json), and the correction moves d4 by less than 1 for beta and eta_phi2 and 60 for
eta, with an error below 1% and 15% of the statistical one, and Richardson at order 4 would move it by less than 0.1
and 10.

Inputs: instanton/data/d3-gpu-table.txt.xz, d3-manifest-*.json.xz, d3-gpu-multipoint.txt.xz, d3-gpu-low.txt.xz,
d2-multipoint-gpu-d3.txt.xz, d4-tab-run.json, d4-d3.json; instanton/ledger/d4/tablecorr-d4.txt.xz; instanton/generated/d2-d3.json, d3-d3.json; instanton/higher (tablecorr.py, d2.py,
d3.py).
PASS (d4, below): 63143 MPFs with 8 replicas; D2/D1, its error, the number of MPFs and Da/D1 of the four groups (with
or without r2/x2, two gauges) equal to those of data/d4-tab-run.json to 1e-6; the classes whose order is not 4
(D2/D1 more than 3 errors from 1/16 and p outside 3.5-4.5) are the recorded ones; p in 3.9-4.2; the sizes above,
from data/d4-d3.json (which check L19 shows to be the assembly from the ledger).
PASS: 4303 integrals, those of the runs, 8 replicas each; |C4 - D1 - 16/15 (D2 + Da)| within the rounding of the
stored values, and the correction that tablecorr.read() applies equal to 14/15 D1 + 32/15 D2 + 16/15 Da (1e-12
relative) for every integral and gauge, and to C4 where D2/D1 = 1/16 exactly (the identity of the two for an error of
order h^4 alone); the 150 totals of the merge reproduced with C4 (values to 1e-4 of their errors; at order 4 the
errors to 1%, from those of C4(dd), C4(gd) and C4(dd) - C4(gd)); the table run against the runs: d2 chi^2 with p >
0.01 in each gauge, d3 median |pull| 0.6-0.8 and |mean pull| < 0.05 for each list; p in 3.9-4.1 (without (x_i -
x_j)^2) and 1.5-2.5 (with them) in both gauges, |Da/D1| < 1e-2 in every class; the corrections in
generated/d2-d3.json and d3-d3.json equal to those recomputed here (1e-12, 1e-9), and so the changes that Richardson
at order 4 would make; |change of d2| < its error, |change of d3| < 0.03 of its error, |change at order 4| < 3e-3
(beta, eta_phi2) and 0.5 (eta).
"""
import json
import lzma
import math
import os
import statistics
import sys
import time

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

CLAIM = ("the correction of the table of the propagators: the stored values of the 4303 integrals give the totals of "
         "the merge, the orders (4, and 2 with (x_i - x_j)^2), d2 and d3 contain it, and it is far below the errors of d3; "
         "for d4, the orders and the classes of the paired run of its MPFs and the size of the correction")
QUICK = True
GEN = os.path.join(C.ROOT, "instanton", "generated")
DATA = os.path.join(C.ROOT, "instanton", "data")
FUNCS = ("beta", "eta_phi2", "eta")
D2KEYS = ("beta_paper", "eta_phi2_paper", "eta_paper")


def pvalue(chi, n):
    """the chi^2 survival function (Wilson-Hilferty), as in L11 and L17"""
    z = ((chi / n) ** (1 / 3) - (1 - 2 / (9 * n))) / math.sqrt(2 / (9 * n))
    return 0.5 * math.erfc(z / math.sqrt(2))


def lin(TC, T, terms, corr):
    """sum over (id, a_dd, a_gd) of a_dd C(dd) + a_gd C(gd) with corr(x, g) the correction: value and replica error
    (that of the stored C4, the runs' correction, whose totals the merge stored)"""
    v = e2 = 0.0
    for i, a, b in terms:
        x = T[i]
        v += a * corr(x, "dd") + b * corr(x, "gd")
        e2 += TC.var(x, a, b, stored=True)
    return v, math.sqrt(e2)


def main():
    t0 = time.time()
    TC = C.load("tablecorr", os.path.join(C.HIGHER, "tablecorr.py"))
    D2 = C.load("d2", os.path.join(C.HIGHER, "d2.py"))
    D3 = C.load("d3", os.path.join(C.HIGHER, "d3.py"))
    tab = TC.read()
    T = tab["integrals"]
    man = {}
    for name, key in (("multipoint", "integrals"), ("low", "specs")):
        with lzma.open(os.path.join(DATA, "d3-manifest-%s.json.xz" % name), "rt") as fh:
            man[name] = {x["id"]: x for x in json.load(fh)[key]}
    # coverage
    lists = {"d2": set(D2.BLACK.values()), "multipoint": set(man["multipoint"]), "low": set(man["low"])}
    okc = (all({i for i, x in T.items() if x["list"] == n} == ids for n, ids in lists.items()) and
           len(T) == sum(len(v) for v in lists.values()) and all(x["R"] == 8 for x in T.values()))
    print("integrals: %s; replicas %s: %s" % (", ".join("%s %d" % (n, len(v)) for n, v in lists.items()),
                                              sorted({x["R"] for x in T.values()}), "as the runs" if okc else "DIFFERENT"))
    # C4 = D1 + 16/15 (D2 + Da), within the rounding of the stored values (10 significant digits); the correction
    # applied, C = 14/15 D1 + 32/15 D2 + 16/15 Da, computed here from the stored D1, D2, Da; and the two equal for an
    # error of order h^4 alone (D2 = D1/16: then C - C4 = (16 D2 - D1)/15 = 0), on made-up values
    worst = applied = 0.0
    for x in T.values():
        for g in TC.GAUGES:
            y = x[g]
            d = abs(y["C4"][0] - y["D1"][0] - 16 / 15 * (y["D2"][0] + y["Da"][0]))
            tol = 2e-9 * (abs(y["C4"][0]) + abs(y["D1"][0]) + abs(y["D2"][0]) + abs(y["Da"][0])) + 1e-14 * abs(y["I"][0])
            worst = max(worst, d / tol)
            c = 14 / 15 * y["D1"][0] + 32 / 15 * y["D2"][0] + 16 / 15 * y["Da"][0]
            applied = max(applied, abs(y["C"][0] - c) / max(abs(y["D1"][0]) + abs(y["D2"][0]) + abs(y["Da"][0]),
                                                              1e-300))
    ident = max(abs(TC.comb(TC.TWO_TERM, d1, d1 / 16, da) - TC.comb(TC.ORDER4, d1, d1 / 16, da))
                for d1, da in ((1.0, 0.0), (-3.5e-6, 2e-8), (7e-4, -1e-6)))
    okf = worst <= 1 and applied <= 1e-12 and ident <= 1e-15
    print("C4 = D1 + 16/15 (D2 + Da): largest deviation %.2f of the rounding of the stored values; the correction "
          "applied = 14/15 D1 + 32/15 D2 + 16/15 Da to %.1e (relative); equal to C4 for D2 = D1/16 to %.1e" % (
              worst, applied, ident))
    # the totals of the merge (the runs' correction, C4)
    d2 = C.load("inputs", os.path.join(C.ROOT, "instanton", "inputs.py")).load_json(os.path.join(GEN, "d2-d3.json"))
    corr = {"4": TC.c4, "2": TC.c2, "applied": lambda x, g: x[g]["C"][0]}
    dv = de = 0.0
    n = 0
    mine = {}
    for P, cf in corr.items():
        for key in D2KEYS:
            for N in range(5):
                cb = {g: {D2.BLACK[int(t)]: c for t, c in d2["N"][str(N)][g]["d"][key]["d2_B"].items()}
                      for g in TC.GAUGES}
                for g in TC.GAUGES:
                    terms = [(i, c, 0.0) if g == "dd" else (i, 0.0, c) for i, c in cb[g].items()]
                    mine[P, "d2", key, N, g] = lin(TC, T, terms, cf)
                mine[P, "d2", key, N, "dd-gd"] = lin(TC, T, [(i, cb["dd"][i], -cb["gd"][i]) for i in cb["dd"]], cf)
        for f in FUNCS:
            for N in range(5):
                parts = {}
                for g in TC.GAUGES:
                    for name in ("multipoint", "low"):
                        terms = []
                        for i, x in man[name].items():
                            c = x["coef"][f][N] if name == "multipoint" else x["coef"][g][f][N]
                            terms.append((i, c, 0.0) if g == "dd" else (i, 0.0, c))
                        parts[g, name] = lin(TC, T, terms, cf)
                    mine[P, "d3", f, N, g] = (parts[g, "multipoint"], parts[g, "low"])
                terms = [(i, x["coef"][f][N], -x["coef"][f][N]) for i, x in man["multipoint"].items()]
                terms += [(i, x["coef"]["dd"][f][N], -x["coef"]["gd"][f][N]) for i, x in man["low"].items()]
                mine[P, "d3", f, N, "dd-gd"] = lin(TC, T, terms, cf)
    for k, ref in tab["totals"].items():
        got = mine[k]
        pairs = list(zip(got, ref)) if k[1] == "d3" and k[4] != "dd-gd" else [(got, ref)]
        for (v, e), (rv, re_) in pairs:
            # the errors at order 2 are not stored per integral: only its values are compared
            dv, de, n = max(dv, abs(v - rv) / re_), max(de, abs(e / re_ - 1) if k[0] == "4" else 0.0), n + 1
    okt = len(tab["totals"]) == 150 and dv <= 1e-4 and de <= 1e-2
    print("the totals of the merge (orders 4 and 2; d2 and d3 per function, N, gauge and dd - gd): %d values, largest "
          "|difference| %.1e of their errors; the errors at order 4 to %.1e relative" % (n, dv, de))
    # the table run against the runs (the same integrals on the same table, other samples)
    gpu = D2.read_gpu()
    chi = {g: sum(((T[q][g]["I"][0] - gpu[q][g][0]) / math.hypot(T[q][g]["I"][1], gpu[q][g][1])) ** 2
                  for q in D2.BLACK.values()) for g in TC.GAUGES}
    pv2 = min(pvalue(c, 11) for c in chi.values())
    stats = {}
    for name, key in (("multipoint", "integrals"), ("low", "specs")):
        cls, _, _ = D3.load_runs(name)
        r = D3.combine(cls, {i: x["spec"] for i, x in man[name].items()})
        z = [(T[i][g]["I"][0] - r[i][g][0]) / math.hypot(T[i][g]["I"][1], r[i][g][1]) for i in r for g in TC.GAUGES]
        stats[name] = (statistics.median(abs(x) for x in z), sum(z) / len(z), sum(1 for x in z if abs(x) > 3) / len(z),
                       len(z))
    okr = pv2 > 0.01 and all(0.6 <= s[0] <= 0.8 and abs(s[1]) < 0.05 for s in stats.values())
    print("the table run's integrals on the h = 0.025 table - the runs': d2 chi^2 %.1f (dd), %.1f (gd) for 11 (p >= %.2f); "
          "%s" % (chi["dd"], chi["gd"], pv2, "; ".join("%s median |pull| %.3f (normal 0.674), mean %+.3f, beyond 3 sigma "
                                                       "%.1f%% of %d" % (k, s[0], s[1], 100 * s[2], s[3])
                                                       for k, s in stats.items())))
    # the orders and the angular part
    o = TC.orders(tab, TC.r2)
    p = {k: TC.order(v[0]) for k, v in o.items()}
    ang = max(abs(v) for v in TC.angular(tab, lambda x: x["class"]).values())
    oko = (all(3.9 < p["other", g] < 4.1 for g in TC.GAUGES) and all(1.5 < p["r2", g] < 2.5 for g in TC.GAUGES)
           and ang < 1e-2)
    print("orders (least squares of D2 against D1): without (x_i - x_j)^2 %.3f (dd) %.3f (gd), with them %.3f %.3f; "
          "largest |Da/D1| of a class %.4f" % (p["other", "dd"], p["other", "gd"], p["r2", "dd"], p["r2", "gd"], ang))
    # d2 and d3 contain exactly this correction
    d3 = json.load(open(os.path.join(GEN, "d3-d3.json")))
    g2 = g3 = 0.0
    rows2, rows3 = [], []
    for N in range(5):
        for key in D2KEYS + ("beta_test", "eta_phi2_test"):
            r = d2["d2"][str(N)][key]
            for g in TC.GAUGES:
                cb = {D2.BLACK[int(t)]: c for t, c in d2["N"][str(N)][g]["d"][key]["d2_B"].items()}
                v = sum(c * T[i][g]["C"][0] for i, c in cb.items())
                v4 = sum(c * (TC.c4(T[i], g) - T[i][g]["C"][0]) for i, c in cb.items())
                g2 = max(g2, abs(r["table"][g][0] - v), abs(r[g][0] - r["h025"][g][0] - v),
                         abs(r["table"]["order4"][g] - v4))
                rows2.append(abs(v) / r[g][1])
        for f in FUNCS:
            for g in TC.GAUGES:
                t = d3["N"][str(N)][g]["d3"][f]["table"]
                m, lo = mine["applied", "d3", f, N, g]
                g3 = max(g3, abs(t["parts"]["multipoint"][0] - m[0]), abs(t["parts"]["low"][0] - lo[0]),
                         abs(t["sums_rounded"][0] - m[0] - lo[0]))
                e = d3["N"][str(N)][g]["d3"][f]
                rows3.append((f, abs(t["total"]) / e["error_total"], abs(t["order4"])))
            gc = d3["N"][str(N)]["gauge_check"][f]["table"][0]
            g3 = max(g3, abs(gc - mine["applied", "d3", f, N, "dd-gd"][0]))
    okg = g2 <= 1e-12 and g3 <= 1e-9
    print("generated/d2-d3.json, d3-d3.json - the corrections recomputed here: %.1e, %.1e" % (g2, g3))
    f2 = max(rows2)
    f3 = max(x[1] for x in rows3)
    b2 = max(x[2] for x in rows3 if x[0] != "eta")
    b2e = max(x[2] for x in rows3 if x[0] == "eta")
    oks = f2 < 1 and f3 < 0.03 and b2 < 3e-3 and b2e < 0.5
    print("the change of d2 up to %.2f of its error; of d3 up to %.3f of its error; Richardson at order 4 would change "
          "d3 by up to %.1e (beta, eta_phi2) and %.1e (eta)" % (f2, f3, b2, b2e))
    # ------------------------------------------------------------------- the correction of the table for d4
    # per MPF of d4, from the paired run on the four tables kept in the instanton ledger (check L19 verifies the
    # file and that data/d4-d3.json is the assembly that applies it)
    tab4 = TC.read(os.path.join(C.ROOT, "instanton", "ledger", "d4", "tablecorr-d4.txt.xz"))
    run4 = json.load(open(os.path.join(DATA, "d4-tab-run.json")))
    T4 = tab4["integrals"]
    grp4 = lambda x: "r2/x2" if ("r2" in x["class"] or "x2" in x["class"]) else "other"
    o4, a4 = TC.orders(tab4, grp4), TC.angular(tab4, grp4)
    dev4 = 0.0
    okn4 = len(T4) == run4["units"] and all(x["R"] == run4["replicas"] for x in T4.values()) and len(o4) == 4
    for (name, g), (r, e, n) in o4.items():
        rec = run4["groups"]["%s|%s" % (name, g)]
        okn4 = okn4 and n == rec["n"]
        dev4 = max(dev4, abs(r / rec["ratio"] - 1), abs(e / rec["err"] - 1), abs(a4[name, g] - rec["angular"]))
    p4 = {k: TC.order(v[0]) for k, v in o4.items()}
    flagged = set()
    for (c, g), (r, e, n) in TC.orders(tab4, lambda x: x["class"]).items():
        q = TC.order(r)
        if q is None or (abs(r - 1.0 / 16) > 3 * e and not 3.5 <= q <= 4.5):
            flagged.add(c)
    ang4 = max(abs(v) for v in a4.values())
    d4 = json.load(open(os.path.join(DATA, "d4-d3.json")))["d4"]
    E4 = lambda fs: [e for f in fs for g in TC.GAUGES for e in d4[f][g]]
    size = lambda fs: (max(abs(e["table"]) for e in E4(fs)), max(e["table_err"] / e["stat"] for e in E4(fs)),
                       max(abs(e["order4"]) for e in E4(fs)))
    sb, se = size(("beta", "eta_phi2")), size(("eta",))
    ok4 = (okn4 and dev4 < 1e-6 and sorted(flagged) == run4["flagged_classes"] and
           all(3.9 < q < 4.2 for q in p4.values()) and ang4 < 1e-3 and
           sb[0] < 1 and sb[1] < 0.01 and sb[2] < 0.1 and se[0] < 60 and se[1] < 0.15 and se[2] < 10)
    print("d4: %d MPFs, %d replicas each; D2/D1, its error and Da/D1 per group and gauge against data/d4-tab-run.json: "
          "%.1e; orders %s; %d classes not of order 4 (the recorded ones: %s); |Da/D1| <= %.1e" % (
              len(T4), run4["replicas"], dev4, ", ".join("%s %s %.3f" % (k[0], k[1], p4[k]) for k in sorted(p4)),
              len(flagged), "yes" if sorted(flagged) == run4["flagged_classes"] else "NO", ang4))
    print("d4 (data/d4-d3.json): the correction changes it by up to %.2f (beta, eta_phi2) and %.0f (eta), with an error "
          "of up to %.2f%% and %.1f%% of the statistical error; Richardson at order 4 would change it by up to %.1e "
          "and %.1f" % (sb[0], se[0], 100 * sb[1], 100 * se[1], sb[2], se[2]))
    checks = {"coverage": okc, "C": okf, "totals": okt, "table run": okr, "orders": oko, "generated": okg,
              "sizes": oks, "d4": ok4}
    failed = [k for k, v in checks.items() if not v]
    C.verdict("L18", not failed, "%d integrals; %d totals of the merge to %.0e of their errors; p = %.2f, %.2f (without "
              "(x_i - x_j)^2), %.2f, %.2f (with); |Da/D1| <= %.4f; table run vs runs: d2 p >= %.2f, d3 median |pull| "
              "%.2f, %.2f; d2, d3 contain it (%.0e, %.0e); change of d2 <= %.2f sigma, of d3 <= %.3f sigma, order 4 <= "
              "%.0e, %.0e; d4: %d MPFs, orders %.2f to %.2f, %d classes not of order 4, change <= %.2f (beta, eta_phi2), "
              "%.0f (eta), error <= %.2f%%, %.1f%% of the statistical one; %.0f s%s" % (
                  len(T), n, dv, p["other", "dd"], p["other", "gd"], p["r2", "dd"], p["r2", "gd"], ang, pv2,
                  stats["multipoint"][0], stats["low"][0], g2, g3, f2, f3, b2, b2e, len(T4), min(p4.values()),
                  max(p4.values()), len(flagged), sb[0], se[0], 100 * sb[1], 100 * se[1], time.time() - t0,
                  ("; failed: " + ", ".join(failed)) if failed else ""))


if __name__ == "__main__":
    main()
