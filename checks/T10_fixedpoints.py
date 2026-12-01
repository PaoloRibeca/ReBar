#!/usr/bin/env python3
# T10_fixedpoints.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# Check T10: the resummation of U(n) x U(2) and O(n) x O(2) (groups/fixedpoints.py) passes its controls, gives the
# stored numbers, and supports the statements of the paper as worded.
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
"""T10 -- the resummation of the other models: controls, the stored run, the statements of the paper.

Claim (paper, Sec. "The cubic, O(n) x O(m) and U(n) x U(m) models", paragraph "Resummation of the other models", the
summary, and Fig. fig:groupsfp): resummed with the procedure of the cubic model at any point of the plane, with the
singularity of each family (groups/fixedpoints.py), (1) the series give at vbar = 0 the O(N) fixed points of the cubic
analysis to round-off and the paper's O(N) values of Table tab:exponents within their errors, U(2) x U(2) and O(4) x
O(2) the same resummed beta functions, O(2) x O(3) and O(3) x O(2) the same series, and the engine the stored cubic
fixed point; (0) the stored run holds every series of the figure, each started by the rule of the text (the point
selected at the closest lower order; where there is none, the published six-loop point, else the centre of the
window); the shares are converged in the starts and stable against the window: the stored table of the tests (the
count with finer scans, and with the window enlarged by half) gives the changes the text quotes, and one entry of it is
recomputed; the same fixed points of U(2) x U(2) and of O(4) x O(2), counted in their own couplings and windows, have
shares that differ by at most the number of pairs the caption quotes; the control of the grid (the shares on the 625
pairs of the half-integer grid, stored for the series of GRID25 at every order, one entry recomputed) gives the numbers
of the text; at every order whose zeros fall into separate groups in the window, no pair has stable zeros in two
groups, so that no share counts two fixed points; (2) where the series are Borel summable the
fixed points (U(6) x U(2), U(8) x U(2), O(7) x O(2), O(8) x
O(2)) are stable in the order: selected at every order, inside the region, both eigenvalues positive, each position
within the errors of the next order's, on at least the quoted share of the parameters, well inside the region (rho
>= 0.1); the fifth point there, U(8) x U(3), close to its edge (rho < 0.1) and selected only at the orders the text
gives; eta and nu are stored at every selected order and nowhere else (the Supplemental Material); (3) n^+(2, 3)
from the pseudo-epsilon series by Calabrese and Parruccini's recipe, stable from the quoted order, with the statistical error
included; (4) the fixed point of Pelissetto and Vicari 2013 (U(2) x U(2)) is reproduced at six loops within their
errors, lies outside the region, is selected at every order up to the quoted one and at none above, the orders that the
paragraph and the summary say it is not confirmed at, and its share falls at every order from six to ten loops; its
minimal-subtraction position (their Eq. MSFP) lies near the edge of the region u + v >= 0, u + v/2 >= 0, inside it by
less than its error (Basile, Pelissetto and Vicari 2005, Eq. brr, N = 2); (5) the chiral fixed points of O(2) x O(2)
and O(3) x O(2) lie outside the region, are selected at ten loops, on a smaller share than at six; the fixed point of
O(2) x O(2) with vbar < 0 lies outside the region and its share grows at every order; (6) every macro of
papers/ten-loop/generated/groupsfp.tex is the number of the stored run (formatted here independently of
groups/paper.py), and the paper uses the macros of its paragraph.

Inputs: groups/generated/fixedpoints.json, cubic-resummation.json, unum-pseudoeps.json, <model>-sums.json;
groups/fixedpoints.py, paper.py, resummation.py, rg.py, unum.py; series/resum.py; papers/ten-loop/generated/
groupsfp.tex, exponents.tex; papers/ten-loop/sections/results.tex, summary.tex.
What runs (about 2 minutes on one core): the controls of (1) live (vbar = 0 at six loops for O(3) from U(3/4) x
U(2) and O(n = 3/2) x O(2); U(2) x U(2) against O(4) x O(2) at 12 points and 3 pairs (b, alpha); O(2) x O(3) against
O(3) x O(2), every coefficient; the cubic point at its stored parameters); the six-loop fixed point of U(2) x U(2) (the
whole scan and selection) and its share at six loops, live, against the stored ones; the share of O(2) x O(2), chiral,
at six loops with the finer scan of the tests, and that of O(8) x O(2) at ten loops on the 625 pairs; U(8) x U(2) and
O(8) x O(2) at ten loops at their stored parameters, and eta and nu of O(2) x O(2) chiral at ten; the estimates of
n^+(2, 3) from the stored series.
REBAR_T10_FULL=1 also repeats the whole run (about 6.8 CPU-hours, REBAR_JOBS processes) and compares it with the
stored file byte for byte.
PASS: every live number within 1e-9 of the stored one (the cubic point, and U(2) x U(2) against O(4) x O(2), relative:
1e-8) and every statement as worded.
"""
import json, math, multiprocessing, os, re, sys, tempfile

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

CLAIM = "the resummation of U(n) x U(m) and O(n) x O(m) passes its controls, gives the stored numbers of every series of the figure and supports the paper's statements (shares converged in the starts and stable against the window, fixed points stable in the order inside the summable region, shares falling outside it, one growing; n^+(2, 3)) (groups/)"
QUICK = False
ROBUST = ("u6u2", "u8u2", "o7o2ch", "o8o2ch")


def fmt(r):
    return C.groups_module("resummation").RL.fmt_err(r["value"], r["err"])


def words(xs):
    xs = ["%d" % round(x) for x in xs]
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]


def main():
    FP = C.groups_module("fixedpoints")
    GR = C.groups_module("resummation")
    gen = os.path.join(C.GROUPS, "generated")
    res = json.load(open(os.path.join(gen, "fixedpoints.json")))
    S = res["series"]
    if C.JOBS > 1:
        GR.POOL = multiprocessing.Pool(C.JOBS)
    ok, parts = True, []

    def part(name, good, line):
        nonlocal ok
        ok &= good
        parts.append(good)
        print("%-58s %s" % (name, ("OK  " if good else "FAIL") + "  " + line))

    # (1) controls, live
    cub = json.load(open(os.path.join(gen, "cubic-resummation.json")))
    for name, x, N in (("unum2", 0.75, 3), ("onm", 1.5, 3)):
        M = FP.Model(name, x, gen)
        g = GR.cut(M.series(), 6)
        beta = [g["beta_u"][k][0] for k in range(8)]
        sel = GR.select(GR.scan(GR._zero_row, (beta, M.A(1.0, 0.0), 1.38)))
        d = abs(sel["value"][0] - cub["on"][str(N)]["6"]["ustar"]["value"])
        part("(1) vbar = 0, %s at %s = O(%d), six loops" % (name, x, N), d < 1e-9, "ubar* %.10f, |dev| %.1e" % (
            sel["value"][0], d))
    st = res["controls"]["axis"]
    worst = max(r["dev"] for a in st.values() for r in a["orders"].values())
    part("(1) vbar = 0, stored: every case and order", worst < 1e-9, "largest |ubar* - stored cubic O(N)| %.1e" % worst)
    mac = C._macros(os.path.join(C.PAPER, "generated"))
    for case, N, w in (("unum2/0.5", 2, "two"), ("unum2/0.75", 3, "three")):
        r = st[case]["orders"]["10"]
        pu, pn = GR.quoted(mac["rsUstarDN%s" % w]), GR.quoted(mac["rsNuDN%s" % w])
        du, dn = abs(r["ustar"] - pu[0]), abs(r["nu"]["value"] - pn[0])
        part("(1) vbar = 0 at ten loops against Table tab:exponents, O(%d)" % N,
             du <= pu[1] + r["err"] and dn <= pn[1] + r["nu"]["err"],
             "ubar* %.5f vs %s, nu %s vs %s" % (r["ustar"], pu[2], fmt(r["nu"]), pn[2]))
    MU, MO = FP.Model("unum2", 2, gen), FP.Model("onm", 4, gen)
    fu, fo = MU.series(), MO.series()
    dev = 0.0
    FU, FO = FP.Field(MU, GR.cut(fu, 10), 10), FP.Field(MO, GR.cut(fo, 10), 10)
    for (u, v) in ((-3.4, 5.3), (-0.8, 1.3), (3.5, -3.9), (1.0, 0.2)):
        uo, vo = u + v / 2, -9.0 * v / 16
        dev = max(dev, abs(MU.A(u, v) / MO.A(uo, vo) - 1))
        for (b, al) in ((2.0, 1.0), (6.0, 4.0), (10.0, 8.0)):
            bu, bv = FU.eval(u, v, b, al)
            bo, bw = FO.eval(uo, vo, b, al)
            for x, y in ((bu[-1] + bv[-1] / 2, bo[-1]), (-9.0 * bv[-1] / 16, bw[-1])):
                dev = max(dev, abs(x - y) / max(abs(y), 1e-3))
    part("(1) U(2) x U(2) = O(4) x O(2), ten loops, live", dev < 1e-8, "largest relative deviation %.1e" % dev)
    M = FP.Model("cubic", 3, gen)
    f = GR.cut(M.series(), 10)
    c3 = cub["cubic"]["3"]["10"]
    F = FP.Field(M, f, 10)
    u, v = c3["ustar"]["value"], c3["vstar"]["value"]
    z = F.fp(c3["ustar"]["b"], c3["ustar"]["alpha"], F.K, (u, v))
    o2 = F.omega(u, v, c3["omega2"]["b"], c3["omega2"]["alpha"])[-1][1]
    nu = 1 / FP.resum_at(M, f["inu"], u, v, c3["nu"]["b"], c3["nu"]["alpha"], 10)[-1]
    d = max(abs(z[0] - u), abs(z[1] - v), abs(o2 - c3["omega2"]["value"]), abs(nu - c3["nu"]["value"]))
    part("(1) the engine at the stored cubic point (N = 3, ten loops)", d < 1e-8, "largest deviation %.1e" % d)
    A3, A2 = FP.Model("onm3", 2, gen), FP.Model("onm", 3, gen)
    s3, s2 = A3.series(), A2.series()
    d = max(max(abs(x - y) for r3, r2 in zip(s3[k], s2[k]) for x, y in zip(r3, r2)) /
            (max(abs(x) for row in s2[k] for x in row) or 1.0) for k in ("beta_u", "beta_v", "eta", "etat", "nu"))
    d = max(d, abs(A3.rho(-0.8, -3.1) - A2.rho(-0.8, -3.1)))
    part("(1) O(2) x O(3) = O(3) x O(2), every coefficient, live", d < 1e-12 and res["controls"]["o23"]["dev"] < 1e-12,
         "largest relative deviation %.1e (stored %.1e)" % (d, res["controls"]["o23"]["dev"]))
    # (0) every series of the figure, started by the rule of the text; a share of O(n) x O(3), live
    PP = C.groups_module("paper")
    need = sorted(set(k for spec in PP.FP_PANELS.values() for k in [s[0] for s in spec["series"]]) | {FP.PLANE})
    missing = [k for k in need if k not in S]
    bad = []
    for key, s in S.items():
        model, n, side, pub, win, lmax = FP.SERIES[key]
        x0, last = list(FP.start_of(key)), None
        good = s["start"] == x0 and s["window"] == list(win) and sorted(s["orders"], key=int) == \
            [str(L) for L in FP.LS if L <= lmax]
        for L in sorted(s["orders"], key=int):
            r = s["orders"][L]
            good &= r["x0"] == x0 and ("zeros" in r) == (key == FP.PLANE)
            if r["selected"]:
                x0 = [r["ustar"]["value"], r["vstar"]["value"]]
        if not good:
            bad.append(key)
    part("(0) the stored run: every series of the figure, the start of the text", not missing and not bad,
         "%d series, %d in the figure%s" % (len(S), len(need), (": " + ", ".join(missing + bad)) if missing or bad
                                            else "; started from the published point (%d) or the centre of the window"
                                            % sum(1 for s in S.values() if s["published"])))
    m = res["method"]
    tests = [(key, L, r) for key in m["tests"] for L, r in sorted(S[key]["orders"].items(), key=lambda t: int(t[0]))]
    good = all("tests" in r and sorted(r["tests"]["k"], key=int) == [str(k) for k in [m["scan"]] + m["scan_tests"]]
               and r["tests"]["k"][str(m["scan"])] == r["count"] for key, L, r in tests)
    dk = max(abs(c - r["count"]) for key, L, r in tests for c in r["tests"]["k"].values())
    dw = max(abs(r["tests"]["window15"]["count"] - r["count"]) for key, L, r in tests)
    two = [(key, L) for key, L, r in tests if len(r["tests"]["window15"]["clusters"]) > 1]
    part("(0) the share against the starts and the window: the stored table", good,
         "%d orders of %d series: scans %s change a share by at most %d pairs, the window enlarged by half by at most "
         "%d%s" % (len(tests), len(m["tests"]), "/".join("%d" % k for k in [m["scan"]] + m["scan_tests"]), dk, dw,
                   "; two groups of zeros in %s" % two if two else "; one group of zeros in every enlarged window"))
    same = [(a, b, L, S[a]["orders"][L]["count"], S[b]["orders"][L]["count"]) for a, b in PP.FP_SAME
            for L in sorted(S[b]["orders"], key=int) if L in S[a]["orders"]]
    sdev = max(abs(x - y) for a, b, L, x, y in same)
    part("(0) U(2) x U(2) = O(4) x O(2): the same fixed points, their shares in both", sdev <= 2,
         "; ".join("%s/%s %s" % (a, b, ", ".join("%d/%d" % (x, y) for a2, b2, L, x, y in same if (a2, b2) == (a, b)))
                   for a, b in PP.FP_SAME) + "; largest difference %d pairs" % sdev)
    # the control of the grid (625 pairs) and the test of the groups
    g = res["grid25"]
    good = g["pairs"] == 625 and sorted(g["series"]) == sorted(FP.GRID25) and all(
        sorted(g["series"][k], key=int) == sorted(S[k]["orders"], key=int) and
        all(r["count169"] == S[k]["orders"][L]["count"] and abs(r["share"] - r["count"] / 625.0) < 1e-15
            for L, r in g["series"][k].items()) for k in FP.GRID25)
    gdev = max(abs(100 * r["share"] - 100 * r["share169"]) for k in FP.GRID25 if k != "u2u2pv"
               for r in g["series"][k].values())
    part("(0) the control of the grid: the shares on the 625 pairs, stored", good, "; ".join(
        "%s %s" % (k, ", ".join("%d/%d" % (r["count"], r["count169"]) for L, r in sorted(g["series"][k].items(),
                                                                                          key=lambda t: int(t[0]))))
        for k in FP.GRID25) + " (625/169)")
    o8 = S["o8o2ch"]
    M8 = FP.Model(o8["model"], o8["n"], gen)
    x0, prev = FP._starts(o8, "10")
    s10 = FP.share(M8, M8.series(), 10, x0, tuple(o8["window"]), prev, step=1)
    part("(0) O(8) x O(2), ten loops, on the 625 pairs: the share, live",
         s10["count"] == g["series"]["o8o2ch"]["10"]["count"],
         "%d of 625 (stored %d)" % (s10["count"], g["series"]["o8o2ch"]["10"]["count"]))
    ap = res["apart"]
    many = sorted((k, L) for k, s in S.items() for L, r in s["orders"].items() if len(r["clusters"]) > 1)
    have = sorted((k, L) for k, rows in ap.items() for L in rows)
    good = many == have and all(ap[k][L]["count"] == S[k]["orders"][L]["count"] and
                                ap[k][L]["clusters"] == S[k]["orders"][L]["clusters"] for k, L in have)
    npairs = sum(len(ap[k][L]["pairs_in_two"]) for k, L in have)
    part("(0) zeros apart in a window never at the same pair: no share counts two fixed points", good and npairs == 0,
         "%d orders with separate groups of zeros (%s), %d pairs with zeros in two groups" % (
             len(have), ", ".join("%s %s %s" % (k, L, ap[k][L]["clusters"]) for k, L in have), npairs))
    o2 = S["o2o2ch"]
    M3 = FP.Model(o2["model"], o2["n"], gen)
    s6 = FP.share(M3, M3.series(), 6, tuple(o2["orders"]["6"]["x0"]), tuple(o2["window"]), None, m["scan_tests"][0])
    part("(0) O(2) x O(2) chiral, six loops, scan %dx%d: the share, live" % (m["scan_tests"][0], m["scan_tests"][0]),
         s6["count"] == o2["orders"]["6"]["tests"]["k"][str(m["scan_tests"][0])],
         "%d of 169 (stored %d)" % (s6["count"], o2["orders"]["6"]["tests"]["k"][str(m["scan_tests"][0])]))
    # (2) inside the summable region: stable in the order
    for key in ROBUST:
        o = S[key]["orders"]
        Ls = sorted(o, key=int)
        good = all(o[L]["selected"] and o[L]["region"] == "B" and o[L]["omega2"]["value"] > 0 for L in Ls)
        good &= all(abs(o[a][k]["value"] - o[b][k]["value"]) <= o[a][k]["err"] + o[b][k]["err"]
                    for a, b in zip(Ls, Ls[1:]) for k in ("ustar", "vstar"))
        part("(2) %s: stable in the order, L = %s-%s" % (key, Ls[0], Ls[-1]), good,
             "(%s, %s), rho %s, shares %s %%" % (fmt(o[Ls[-1]]["ustar"]), fmt(o[Ls[-1]]["vstar"]),
                                                 fmt(o[Ls[-1]]["rho"]), words(100 * o[L]["share"] for L in Ls)))
    # the fifth point inside the region, U(8) x U(3): close to its edge (rho < 0.1 where selected), selected only at
    # the orders the text gives; the four of ROBUST well inside (rho >= 0.1 at every selected order)
    o83 = S["u8u3"]["orders"]
    sel83 = [int(L) for L in sorted(o83, key=int) if o83[L]["selected"]]
    good = bool(sel83) and all(0 <= o83[str(L)]["rho"]["value"] < 0.1 and o83[str(L)]["region"] == "B" for L in sel83)
    good &= min(r["rho"]["value"] for k in ROBUST for r in S[k]["orders"].values() if r["selected"]) >= 0.1
    part("(2) U(8) x U(3): inside the region, close to its edge, the four well inside", good,
         "selected at L = %s, rho %s; the four at rho >= %.3f" % (
             ", ".join(map(str, sel83)), ", ".join(fmt(o83[str(L)]["rho"]) for L in sel83),
             min(r["rho"]["value"] for k in ROBUST for r in S[k]["orders"].values() if r["selected"])))
    M8 = FP.Model("unum2", 8, gen)
    f8 = GR.cut(M8.series(), 10)
    r8 = S["u8u2"]["orders"]["10"]
    F8 = FP.Field(M8, f8, 10)
    z = F8.fp(r8["ustar"]["b"], r8["ustar"]["alpha"], F8.K, (r8["ustar"]["value"], r8["vstar"]["value"]))
    d = max(abs(z[0] - r8["ustar"]["value"]), abs(z[1] - r8["vstar"]["value"]))
    nu8 = 1 / FP.resum_at(M8, f8["inu"], z[0], z[1], r8["nu"]["b"], r8["nu"]["alpha"], 10)[-1]
    part("(2) U(8) x U(2), ten loops, at its stored parameters", d < 1e-9 and abs(nu8 - r8["nu"]["value"]) < 1e-6,
         "fixed point %.1e, nu %.6f vs %.6f (direct)" % (d, nu8, r8["nu"]["value"]))
    M8 = FP.Model("onm", 8, gen)
    f8 = GR.cut(M8.series(), 10)
    r8 = S["o8o2ch"]["orders"]["10"]
    F8 = FP.Field(M8, f8, 10)
    z = F8.fp(r8["ustar"]["b"], r8["ustar"]["alpha"], F8.K, (r8["ustar"]["value"], r8["vstar"]["value"]))
    d = max(abs(z[0] - r8["ustar"]["value"]), abs(z[1] - r8["vstar"]["value"]))
    nu8 = 1 / FP.resum_at(M8, f8["inu"], z[0], z[1], r8["nu"]["b"], r8["nu"]["alpha"], 10)[-1]
    part("(2) O(8) x O(2), ten loops, at its stored parameters", d < 1e-9 and abs(nu8 - r8["nu"]["value"]) < 1e-6,
         "fixed point %.1e, nu %.6f vs %.6f (direct)" % (d, nu8, r8["nu"]["value"]))
    # eta and nu at every selected order (the Supplemental Material); one of them recomputed at its stored parameters
    sel = [(k, L, r) for k, s in S.items() for L, r in s["orders"].items() if r["selected"]]
    good = all(all(q in r and r[q]["err"] > 0 and math.isfinite(r[q]["value"]) for q in ("eta", "nu"))
               for k, L, r in sel)
    good &= not any("eta" in r or "nu" in r for s in S.values() for r in s["orders"].values() if not r["selected"])
    part("(2) eta and nu at every selected order, none elsewhere", good, "%d selected orders" % len(sel))
    r2 = S["o2o2ch"]["orders"]["10"]
    M2 = FP.Model("onm", 2, gen)
    f2 = GR.cut(M2.series(), 10)
    u2, v2 = r2["ustar"]["value"], r2["vstar"]["value"]
    nu2 = 1 / FP.resum_at(M2, f2["inu"], u2, v2, r2["nu"]["b"], r2["nu"]["alpha"], 10)[-1]
    eta2 = FP.resum_at(M2, f2["eta"], u2, v2, r2["eta"]["b"], r2["eta"]["alpha"], 10)[-1]
    part("(2) O(2) x O(2) chiral, ten loops: eta and nu at their stored parameters",
         abs(nu2 - r2["nu"]["value"]) < 1e-9 and abs(eta2 - r2["eta"]["value"]) < 1e-12,
         "eta %.6f vs %.6f, nu %.6f vs %.6f" % (eta2, r2["eta"]["value"], nu2, r2["nu"]["value"]))
    # (3) n^+(2, 3)
    n = res["nplus"]
    pe = json.load(open(os.path.join(gen, "unum-pseudoeps.json")))
    c = [x[0] for x in pe["models"]["unum2"]["tau"]]
    est = {str(K): FP.cp04(c, K) for K in range(4, len(c))}
    d = max(abs(est[K][i] - n["orders"][K][i]) for K in est for i in (0, 1))
    first = min(int(K) for K in est if all(abs(est[k][0] - n["value"]) <= n["err"] for k in est if int(k) >= int(K)))
    good = d < 1e-12 and n["err"] is not None and abs(n["err"] - math.hypot(n["err_recipe"], n["err_stat"])) < 1e-12
    good &= 0.5 <= n["err_stat"] / n["err_recipe"] <= 2
    sd = n["draws"]["sd_coefficients"]
    good &= all(abs(a - b[1]) <= 1e-12 * max(abs(b[1]), 1e-300) for a, b in zip(sd, pe["models"]["unum2"]["tau"]))
    lit = FP.LITERATURE["CP04"]["nplus2"]
    k5 = est["5"]
    good &= abs(k5[0] - lit[0]) <= lit[1]
    part("(3) n^+(2, 3) from the stored series", good, "%s (recipe %.4f, statistical %.4f), stable from tau^%d; K = 5 "
         "%.3f against CP04's %s; draws' s.d. of c_k = unum-pseudoeps.json" % (
             FP.RL_fmt({"value": n["value"], "err": n["err"]}), n["err_recipe"], n["err_stat"], first, k5[0], lit[2]))
    # (4) the fixed point of Pelissetto and Vicari
    pv = S["u2u2pv"]["orders"]
    M2 = FP.Model("unum2", 2, gen)
    f2 = M2.series()
    t = FP.analyse(M2, f2, 6, tuple(S["u2u2pv"]["start"]), False)
    s6 = FP.share(M2, f2, 6, tuple(S["u2u2pv"]["start"]), tuple(S["u2u2pv"]["window"]))
    d = max(abs(t["ustar"]["value"] - pv["6"]["ustar"]["value"]), abs(t["vstar"]["value"] - pv["6"]["vstar"]["value"]))
    good = d < 1e-9 and s6["count"] == pv["6"]["count"]
    part("(4) PV13's point: six-loop selection and share, live", good,
         "(%s, %s), |dev| %.1e; share %d of 169" % (fmt(t["ustar"]), fmt(t["vstar"]), d, s6["count"]))
    (lu, lv) = FP.LITERATURE["PV13"]["mzm"]
    r6 = pv["6"]
    Ls = sorted(pv, key=int)
    last_sel = max(int(L) for L in Ls if pv[L]["selected"])
    good = abs(r6["ustar"]["value"] - lu[0]) <= lu[1] + r6["ustar"]["err"] and \
        abs(r6["vstar"]["value"] - lv[0]) <= lv[1] + r6["vstar"]["err"]
    good &= all(pv[L]["region"] == "L" for L in Ls if pv[L]["selected"]) and M2.region(lu[0], lv[0]) == "L"
    good &= all(pv[L]["selected"] for L in Ls if int(L) <= last_sel) and last_sel < 10
    good &= all(pv[a]["share"] > pv[b]["share"] for a, b in zip(Ls, Ls[1:]))
    # the orders above the last selected one, "do not confirm at ... loops" in the paragraph and in the summary
    said = [(open(os.path.join(C.PAPER, "sections", f)).read(), s) for f, s in (
        ("results.tex", "do not confirm \\fpnamePV\\ at \\grpFpPVUnselected\\ loops"),
        ("summary.tex", "do not confirm at \\grpFpPVUnselected\\ loops"))]
    good &= all(s in re.sub(r"\s+", " ", t) for t, s in said)
    part("(4) PV13's point: reproduced, outside the region, selected to the quoted order, none above, shares falling",
         good, "against (%s, %s); selected at L = 6-%d, none at %s; shares %s %% (%d pairs at ten loops)" % (
             lu[2], lv[2], last_sel, ", ".join(L for L in Ls if int(L) > last_sel),
             words(100 * pv[L]["share"] for L in Ls), pv["10"]["count"]))
    mu, mv = FP.LITERATURE["PV13"]["ms"]
    edge = math.hypot(mu[1], mv[1] / 2)
    part("(4) PV13's minimal-subtraction point near the edge of u + v >= 0, u + v/2 >= 0", mu[0] + mv[0] >= 0 and
         0 <= mu[0] + mv[0] / 2 <= edge, "(%s, %s): u + v = %.2f, u + v/2 = %.2f +- %.2f (inside by less than its "
         "error)" % (mu[2], mv[2], mu[0] + mv[0], mu[0] + mv[0] / 2, edge))
    # (5) the chiral points and the counter-example
    for key in ("o2o2ch", "o3o2ch"):
        o = S[key]["orders"]
        good = o["10"]["selected"] and all(o[L]["region"] == "L" for L in o if o[L]["selected"])
        good &= 0 < o["10"]["share"] < o["6"]["share"]
        part("(5) %s: outside, selected at ten loops, smaller share" % key, good,
             "ten loops (%s, %s); shares %s %%" % (fmt(o["10"]["ustar"]), fmt(o["10"]["vstar"]),
                                                    words(100 * o[L]["share"] for L in sorted(o, key=int))))
    o = S["o2o2col"]["orders"]
    Ls = sorted(o, key=int)
    good = all(o[L]["region"] == "L" for L in Ls if o[L]["selected"]) and \
        all(o[a]["share"] < o[b]["share"] for a, b in zip(Ls, Ls[1:]))
    part("(5) O(2) x O(2), vbar < 0: outside, growing share", good, "shares %s %%" % words(
        100 * o[L]["share"] for L in Ls))
    # (6) the macros against the stored run, formatted here
    exp = {}
    for key, P in (("u6u2", "Usix"), ("u8u2", "Ueight"), ("o7o2ch", "Oseven"), ("o8o2ch", "Oeight")):
        r = S[key]["orders"][max(S[key]["orders"], key=int)]
        for k, X in (("ustar", "Ustar"), ("vstar", "Vstar"), ("omega1", "OmegaOne"), ("omega2", "OmegaTwo"),
                     ("eta", "Eta"), ("nu", "Nu"), ("rho", "Rho")):
            exp["grpFp%s%s" % (P, X)] = fmt(r[k])
    exp["grpFpRobustShare"] = "%d" % math.floor(min(100 * r["share"] for k in ROBUST for r in S[k]["orders"].values()))
    w83 = [["six", "seven", "eight", "nine", "ten"][L - 6] for L in sel83]
    exp["grpFpUeightThreeSelected"] = w83[0] if len(w83) == 1 else ", ".join(w83[:-1]) + " and " + w83[-1]
    exp["grpFpPVUstarSix"], exp["grpFpPVVstarSix"] = fmt(pv["6"]["ustar"]), fmt(pv["6"]["vstar"])
    exp["grpFpPVShares"] = words(100 * pv[L]["share"] for L in sorted(pv, key=int))
    names = ["Zero", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine", "Ten", "Eleven"]
    exp["grpFpPVLastSelected"] = names[last_sel].lower()
    later = [names[int(L)].lower() for L in sorted(pv, key=int) if int(L) > last_sel]
    exp["grpFpPVUnselected"] = later[0] if len(later) == 1 else ", ".join(later[:-1]) + " and " + later[-1]
    c10 = pv["10"]["count"]
    exp["grpFpPVTenZeros"] = "none at ten loops" if c10 == 0 else "at ten loops %s, opaque, larger and outlined" % (
        "a single one" if c10 == 1 else names[c10].lower() if c10 <= 3 else "%d" % c10)
    exp["grpFpPVTenPairs"] = names[pv["10"]["count"]].lower() if pv["10"]["count"] < len(names) else \
        "%d" % pv["10"]["count"]
    exp["grpFpScan"], exp["grpFpScanFine"] = "%d" % m["scan"], "%d" % max(m["scan_tests"])
    exp["grpFpStartsDev"], exp["grpFpWindowDev"] = "%d" % dk, "%d" % dw
    fine = "$%d\\times%d$" % (max(m["scan_tests"]), max(m["scan_tests"]))
    exp["grpFpTestsClause"] = ("the shares do not change when the grid is refined to %s, nor when the window is "
                               "enlarged by half" % fine) if dk == dw == 0 else (
        "the shares change by at most %d of the pairs when the grid is refined to %s, and not at all when the window "
        "is enlarged by half" % (dk, fine)) if dw == 0 else (
        "the shares do not change when the grid is refined to %s, and change by at most %d of the pairs when the "
        "window is enlarged by half" % (fine, dw)) if dk == 0 else (
        "the shares change by at most %d of the pairs when the grid is refined to %s, and by at most %d when the "
        "window "
        "is enlarged by half" % (dk, fine, dw))
    exp["grpFpTestsSeries"] = names[len(m["tests"])].lower()
    exp["grpFpSameModelDev"] = names[sdev].lower() if sdev < len(names) else "%d" % sdev
    gpv = g["series"]["u2u2pv"]
    exp["grpFpGridPairs"] = "625"
    fine = ["%.1f" % x if x < 1 else "%d" % round(x) for x in (100 * gpv[L]["share"] for L in sorted(gpv, key=int))]
    exp["grpFpGridPVShares"] = ", ".join(fine[:-1]) + " and " + fine[-1]
    exp["grpFpGridDev"] = "%d" % math.ceil(gdev - 1e-9)
    exp["grpFpGridOthers"] = "the chiral points of " + " and ".join(
        {"o2o2ch": "$O(2)\\times O(2)$", "o8o2ch": "$O(8)\\times O(2)$"}[k] for k in FP.GRID25 if k != "u2u2pv")
    exp["grpFpApartPairs"] = "%d" % npairs
    for key, Cc in (("o2o2ch", "OtwoCh"), ("o3o2ch", "OthreeCh"), ("o2o2col", "OtwoCol")):
        exp["grpFp%sShareSix" % Cc] = "%d" % round(100 * S[key]["orders"]["6"]["share"])
        exp["grpFp%sShareTen" % Cc] = "%d" % round(100 * S[key]["orders"]["10"]["share"])
    exp["grpFpOtwoColShares"] = words(100 * o[L]["share"] for L in Ls)
    exp["grpFpNplus"] = FP.RL_fmt({"value": n["value"], "err": n["err"]})
    exp["grpFpNplusStat"] = "%.3f" % n["err_stat"]
    exp["grpFpNplusFrom"] = "%d" % first
    exp["grpFpPairs"] = "169"
    p10 = lambda x: "10^{%d}" % math.ceil(math.log10(max(x, 1e-300)))
    ctl = res["controls"]
    exp["grpFpAxisDev"] = p10(worst)
    exp["grpFpUtwoOfourDev"] = p10(max(ctl["u2o4"]["dev"], ctl["u2o4"]["dA"]))
    exp["grpFpCubicDev"] = p10(ctl["cubic"]["dev"])
    for k, x in (("grpLitPVMzmU", lu), ("grpLitPVMzmV", lv), ("grpLitPVMsU", mu), ("grpLitPVMsV", mv),
                 ("grpLitCPNplus", lit)):
        exp[k] = x[2]
    gm = {}
    with open(os.path.join(C.PAPER, "generated", "groupsfp.tex")) as fh:
        for m in re.finditer(r"\\newcommand\*\{\\(\w+)\}\{(.*)\}% ", fh.read()):
            gm[m.group(1)] = m.group(2)
    bad = [k for k, v in exp.items() if gm.get(k) != v]
    part("(6) the macros of groupsfp.tex against the stored run", not bad, "%d macros compared%s" % (
        len(exp), (": DIFFERENT " + ", ".join(bad)) if bad else ""))
    text = open(os.path.join(C.PAPER, "sections", "results.tex")).read()
    used = sorted(set(re.findall(r"\\(grpFp[A-Za-z]+|grpLitPV(?:Mzm|Ms)[A-Za-z]+|grpLitPRV[A-Za-z]+|grpLitCPNplus)",
                                 text)))
    missing = [k for k in used if k not in gm]
    part("(6) the paragraph uses only defined macros of groupsfp.tex", not missing and len(used) > 10,
         "%d used%s" % (len(used), (", undefined: " + ", ".join(missing)) if missing else ""))
    if GR.POOL is not None:
        GR.POOL.close()
        GR.POOL.join()
        GR.POOL = None
    full = ""
    if os.environ.get("REBAR_T10_FULL") == "1":
        d = tempfile.mkdtemp(prefix="rebar-T10-")
        out = os.path.join(d, "fixedpoints.json")
        st, so, se = C.python(os.path.join(C.GROUPS, "fixedpoints.py"), "run", "--json", out, "--jobs", str(C.JOBS))
        same = not st and open(out, "rb").read() == open(os.path.join(gen, "fixedpoints.json"), "rb").read()
        os.remove(out)
        os.rmdir(d)
        print("(full) the whole run repeated: %s" % ("byte-identical to the stored file" if same else "DIFFERENT"))
        ok &= same
        full = "; full run repeated byte for byte"
    C.verdict("T10", ok, "%d of %d parts as claimed: controls live and stored, every series of the figure by the rule "
              "of the text, fixed points inside the region stable in the order, n^+(2, 3), PV13's point and the chiral "
              "points not confirmed, the counter-example growing, the macros%s" % (sum(parts), len(parts), full))


if __name__ == "__main__":
    main()
