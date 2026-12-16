#!/usr/bin/env python3
# letter.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# Writes papers/letter/generated/: values.tex, the numbers of the text of the Letter; tableone.tex and tabletwo.tex,
# the rows of its two tables; ratiosfig.tex, its second figure.  Every number comes from the files that the
# table of d1 to d4 is computed from (instanton/paper.py), so that the two cannot differ.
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
"""letter.py -- the generated files of papers/letter.

usage: letter.py [--out DIR]     (default DIR: ../papers/letter/generated)

Inputs: generated/refit-d3.json (refit.py: the known ratios, d1 to d4 and, key 'ordered', the long continuation with
its tests, N = 0..3 used; under 'd1' the same on the exact d = 1 series, whose tests the text states),
generated/d1-d3.json (the action A of the instanton) and series/largeorder.py (the leading amplitudes).  The cells
of the table of d1 to d4 and the numbers of integrals are computed here as instanton/paper.py writes them, from
the same inputs
(generated/d2-d3.json, data/d3-leaf-d3.json, data/d4-d3.json, data/d34-leaf-runs.json).
Conventions: an error in parentheses is rounded to one digit; a spread of the continuations is their half range,
rounded up; 'within' bounds are rounded up and 'more than' bounds down, so that the statements of the text hold.
"""
import json
import math
import os
import re
import sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "higher"))
import continuation as CO  # noqa: E402
import fits as F  # noqa: E402
import inputs as IN  # noqa: E402
import largeorderfig as LF  # noqa: E402
import refit as RF  # noqa: E402

LOGEN = os.path.join(os.path.dirname(HERE), "papers", "large-order", "generated")
FUNCS = (("beta", r"\beta"), ("eta_phi2", r"\eta_{\phi^2}"), ("eta", r"\eta"))
NS = (0, 1, 2, 3)
NAMES = ("Nzero", "None", "Ntwo", "Nthree")
NPT = 120
# Fig. 2, panels (b) to (d): the first order drawn (eta from 6, so that its first ratios do not set the scale); the
# continuations, their bands and the functions drawn without a star at the maximum are those of continuation.py
KMINFIG = {"beta": 4, "eta_phi2": 4, "eta": 6}
K_FAR = 30                  # the order at which the continuations with and without the corrections are compared
FAR_WITH = range(1, 8)      # there, with the corrections: from one to seven further inverse powers (the text says so)
FAR_WITHOUT = (2, 3, 4)     # and without them: two, three or four inverse powers, the limit alone imposed


# ----------------------------------------------------------------------------- formats
def fixed(x, n, plus=False):
    s = "%.*f" % (n, x)
    if float(s) == 0:
        s = s.lstrip("-")
    return ("+" if plus and not s.startswith("-") else "") + s


def with_err(v, e, plus=False):
    """v(e) with the error rounded to one digit"""
    dec = -int(math.floor(math.log10(e)))
    d = int(math.floor(e * 10 ** dec + 0.5))
    if d == 10:
        dec, d = dec - 1, 1
    return "%s(%d)" % (fixed(v, max(dec, 0), plus), d)


def with_err_up(v, e):
    """v(e) with the error rounded up to one digit, as the large-order paper prints it"""
    dec = -int(math.floor(math.log10(e)))
    d = int(math.ceil(e * 10 ** dec - 1e-9))
    if d == 10:
        dec, d = dec - 1, 1
    return "%s(%d)" % (fixed(v, max(dec, 0)), d)


def bound(x):
    """x rounded up to one significant digit, m\\times10^{e}"""
    ex = int(math.floor(math.log10(x)))
    m = int(math.ceil(x / 10.0 ** ex - 1e-9))
    if m == 10:
        m, ex = 1, ex + 1
    return ("10^{%d}" % ex) if m == 1 else "%d\\times10^{%d}" % (m, ex)


def spread(lo, hi, dec=3):
    """the middle of a range with its half width, rounded up, in parentheses"""
    return "%s(%d)" % (fixed((lo + hi) / 2, dec), int(math.ceil((hi - lo) / 2 * 10 ** dec - 1e-9)))


def thousands(n):
    s = str(int(n))
    return s if len(s) < 5 else thousands(s[:-3]) + r"\," + s[-3:]


def digits(x, n):
    """x truncated to n decimals, with dots"""
    s = str(x)
    i = s.index(".")
    return s[:i + 1 + n] + r"\ldots"


# ----------------------------------------------------------------------------- inputs
def macros(path):
    out = {}
    for m in re.finditer(r"\\newcommand\*?\{\\([A-Za-z]+)\}\{([^{}]*)\}", open(path).read()):
        out[m.group(1)] = m.group(2)
    return out


def table_cells(lines):
    """{(function, N): [d1, d2, d3, d4] as printed in the main scheme of the large-order paper's table}"""
    out, main = {}, True
    for line in lines:
        if "Test scheme" in line:
            main = False
        m = re.match(r"^(\d) && (.*)\\\\", line)
        if m and main:
            cells = [c.strip().strip("$") for c in m.group(2).replace("&&", "&").split("&")]
            for i, (f, _) in enumerate(FUNCS):
                out[(f, int(m.group(1)))] = cells[4 * i:4 * i + 4]
    return out


def large_order():
    """the cells of the large-order paper's table and its macros: read from its generated files, or, where the paper
    is not part of the tree, the cells and the three numbers of integrals of d4 that the Letter quotes, computed with
    the functions and from the inputs of instanton/paper.py"""
    if os.path.isfile(os.path.join(LOGEN, "d123table.tex")):
        return table_cells(open(os.path.join(LOGEN, "d123table.tex"))), macros(os.path.join(LOGEN, "values.tex"))
    import paper as PA
    hd2 = IN.load_json(os.path.join(IN.GENERATED, "d2-d3.json"))
    nd3, d4 = IN.load_json(IN.data_path("d3-leaf-d3.json")), IN.load_json(IN.data_path("d4-d3.json"))
    P4 = IN.load_json(IN.data_path("d34-leaf-runs.json"))["parts"]["d4"]["integrals"]
    return (table_cells(PA.d123table(hd2, nd3, d4).splitlines(True)),
            {"leafFourInt": "%d" % P4["all"], "leafFourUnits": "%d" % P4["units"], "leafFourOnept": "%d" % P4["onept"]})


def cell_value(c, scale=1):
    """(value, error, decimals) of a cell 'v(e)' or 'v', multiplied by scale (a power of ten)"""
    m = re.match(r"^(-?)([\d.]+)(?:\((\d+)\))?$", c)
    dec = len(m.group(2).split(".")[1]) if "." in m.group(2) else 0
    v = float(m.group(1) + m.group(2)) * scale
    e = (int(m.group(3)) * 10.0 ** (-dec) if m.group(3) else 0.0) * scale
    return v, e, dec - int(round(math.log10(scale)))


def scaled_cell(c, scale):
    """the cell of d4 printed without its scaling factor: '-18(3)' and 10 give '-180(30)'"""
    v, e, dec = cell_value(c, scale)
    assert dec <= 0, c
    return "%d(%d)" % (int(round(v)), int(round(e)))


# ----------------------------------------------------------------------------- the numbers
def terms(r, errs):
    """the four terms of the expansion at the last known order, in powers of 1/k and in ratios of Gamma functions,
    with their sums and the errors of the last term and of the sum from those of d2, d3, d4"""
    B, k, ds = r["b"], r["kmax"], r["d"]
    known = r["ratios"][str(k)]
    tp = [d / k ** (j + 1) for j, d in enumerate(ds)]
    ep = [e / k ** (j + 1) for j, e in enumerate(errs)]
    Ds = RF.fixed("fac", ds, B)
    P, p = [], 1.0
    for j in range(4):
        p *= (k + B - j)
        P.append(p)
    tf = [D / q for D, q in zip(Ds, P)]
    # derivatives of D_j with respect to d_i: D2 = d2 + b d1, D3 = d3 + (2b-1) d2 + ..., D4 = d4 + 3(b-1) d3 + (3b^2-6b+2) d2 + ...
    dD = {(2, 2): 1, (3, 3): 1, (3, 2): 2 * B - 1, (4, 4): 1, (4, 3): 3 * (B - 1), (4, 2): 3 * B * B - 6 * B + 2}
    e4 = math.sqrt(sum((dD.get((4, i), 0) * errs[i - 1] / P[3]) ** 2 for i in (2, 3, 4)))
    es = math.sqrt(sum((sum(dD.get((j, i), 0) / P[j - 1] for j in (2, 3, 4)) * errs[i - 1]) ** 2 for i in (2, 3, 4)))
    return dict(k=k, known=known, tp=tp, ep=ep, sp=1 + sum(tp), esp=math.sqrt(sum(e * e for e in ep)), tf=tf, etf4=e4,
                sf=1 + sum(tf), esf=es)


def values(R, D1, cells, lo, R1):
    T = {}
    for f, _ in FUNCS:
        for N in NS:
            errs = [cell_value(c, s)[1] for c, s in zip(cells[(f, N)], (1, 1, 1, 100 if f == "eta" else 10))]
            T[(f, N)] = terms(R["%s N=%d" % (f, N)], errs)
    b = [T[("beta", N)] for N in NS]
    M = []

    def put(name, value, comment):
        M.append((name, value, comment))

    within = max(max(abs(t["known"] / t["sp"] - 1), abs(t["known"] / t["sf"] - 1)) for t in b)
    # the first correction alone, in inverse powers, in units of the leading estimate
    first = min(abs(1 + t["tp"][0] - t["known"]) for t in b)
    put("ltWithinPct", "%d" % math.ceil(100 * within), "beta, N = 0..3, both forms: |known/(four corrections) - 1| is at most this, per cent")
    put("ltFirstMissPct", "%d" % (10 * math.floor(10 * first)), "1 + d1/k - known, beta, k = 11, N = 0..3, per cent of the leading estimate: at least this")
    mx = {N: F.maximum(CO.central(R["beta N=%d" % N], "beta"), R["beta N=%d" % N]["kmax"], 3000) for N in NS}
    put("ltMaxKLow", "%d" % min(round(mx[N][0]) for N in NS), "the orders of the maxima of the continued ratios of beta")
    put("ltMaxKHigh", "%d" % max(round(mx[N][0]) for N in NS), "")
    put("ltAction", digits(D1["constants"]["A"], 10), "the action of the instanton")
    put("ltCountFourInt", thousands(lo["leafFourInt"]), "the integrals of d4, and what they reduce to")
    put("ltCountFourRadial", thousands(lo["leafFourOnept"]), "")
    put("ltCountFourSampled", thousands(lo["leafFourUnits"]), "")
    put("ltDOneKLow", fixed(min(t["tp"][0] for t in b), 2), "d1/k of beta at k = 11, N = 0..3")
    put("ltDOneKHigh", fixed(max(t["tp"][0] for t in b), 2), "")
    t = T[("beta", 1)]
    put("ltTermThree", with_err(t["tp"][2], t["ep"][2], True), "")
    put("ltTermFour", with_err(t["tp"][3], t["ep"][3], True), "")
    put("ltKnownBetaNone", fixed(t["known"], 3), "the known ratio")
    lead = [100 * abs(x["known"] - 1) for x in b]
    put("ltLeadLow", "%.1f" % min(lead), "beta, N = 0..3: the leading estimate alone misses the coefficient by this, per cent, at least (N = 0)")
    assert lead[0] == min(lead)
    # the third and the fourth term, and the sum of the first two against the known ratio
    put("ltTermThreeNthree", fixed(b[3]["tp"][2], 2, True), "beta, N = 3, k = 11: the third and the fourth term")
    put("ltTermFourNthree", fixed(b[3]["tp"][3], 2, True), "")
    two = [100 * abs(x["known"] - 1 - x["tp"][0] - x["tp"][1]) for x in b]
    put("ltTwoMissMax", "%d" % math.ceil(max(two) - 1e-9), "beta, k = 11, N = 0..3: the first two corrections alone miss the known ratio by up to this, per cent of the leading estimate (N = 3)")
    assert two[3] == max(two)
    high = max(max(abs(T[(f, N)]["tp"][2]), abs(T[(f, N)]["tp"][3])) for f in ("eta_phi2", "eta") for N in NS)
    put("ltHighTermMax", fixed(high, 2), "eta_phi2 and eta, k = 10, N = 0..3: the third and the fourth term reach this in size")
    # the ratios of beta stop decreasing between k = 7 and k = 10
    for N in NS:
        rr = {int(k): v for k, v in R["beta N=%d" % N]["ratios"].items()}
        assert all(rr[k + 1] < rr[k] for k in range(4, 7)) and 7 <= min(rr, key=rr.get) <= 10, N
    for f, nm in (("eta_phi2", "Etaphi"), ("eta", "Eta")):
        # in units of the leading estimate, as the large-order paper quotes it (its Table of the known ratios)
        dif = [100 * (T[(f, N)]["known"] - T[(f, N)]["sp"]) for N in NS]
        assert min(dif) > 0, (f, dif)
        put("lt%sLow" % nm, "%d" % round(min(dif)),
            "%s, k = 10, N = 0..3: known - (four corrections, powers of 1/k), per cent of the leading estimate, least and largest" % f)
        put("lt%sHigh" % nm, "%d" % round(max(dif)), "")
    for N, nm in zip(NS, NAMES):
        put("ltMaxR" + nm, fixed(mx[N][1], 2), "beta, N = %d: the maximum of the continuation, and its order" % N)
        put("ltMaxK" + nm, "%d" % round(mx[N][0]), "")
    # the continuation of beta (refit.py's 'ordered'): its prediction of the next order, with the half-width of its
    # band there as the uncertainty
    O = {N: R["beta N=%d" % N]["ordered"] for N in NS}
    assert len({O[N]["m"] for N in NS}) == 1 and O[1]["m"] == 6
    nxt = {N: O[N]["next"][str(O[N]["m"])] for N in NS}
    unc = {N: CO.halfwidth(R["beta N=%d" % N], "beta")(R["beta N=%d" % N]["kmax"] + 1) for N in NS}
    assert all(abs(CO.central(R["beta N=%d" % N], "beta")(R["beta N=%d" % N]["kmax"] + 1) - nxt[N]) < 1e-9 for N in NS)
    for N, nm in zip(NS, NAMES):
        put("ltRTwelve" + nm, with_err_up(nxt[N], unc[N]),
            "beta, N = %d: the continuation at k = 12, with the half-width of its band" % N)
    put("ltCoefTwelveNone", with_err_up(nxt[1] * O[1]["estimate"], unc[1] * abs(O[1]["estimate"])),
        "beta, N = 1: the predicted coefficient of order 12")
    put("ltLongM", "%d" % O[1]["m"], "the fitted terms of the continuation that gives the prediction (beta, N = 0..3)")
    assert all(O[N]["m"] == O[1]["m"] for N in NS)
    assert all(R["eta_phi2 N=%d" % N]["ordered"]["m"] for N in NS) and all(R["eta N=%d" % N]["ordered"]["m"] is None for N in NS)
    me = ["%d" % R["eta_phi2 N=%d" % N]["ordered"]["m"] for N in NS]
    put("ltEtaphiM", ", ".join(me[:-1]) + " and " + me[-1], "the same for eta_phi2, N = 0..3")
    rel = [unc[N] / abs(nxt[N]) for N in NS]
    def sci(x):
        """x to one significant digit, as m\\times10^{e} (for math mode)"""
        e = math.floor(math.log10(x))
        m = int(round(x / 10 ** e))
        if m == 10:
            m, e = 1, e + 1
        return "%d\\times10^{%d}" % (m, e)
    put("ltPredRelLow", sci(min(rel)), "beta, N = 0..3: the relative uncertainty of the prediction, least and largest, one digit")
    put("ltPredRelHigh", sci(max(rel)), "")
    # the bands of Fig. 2 (CO.halfwidth()): their largest width, per cent of the ratio
    wd = [CO.widest(R["beta N=%d" % N], "beta")[0] for N in NS]
    we = [CO.widest(R["eta_phi2 N=%d" % N], "eta_phi2")[0] for N in NS]
    wt = [CO.widest(R["eta N=%d" % N], "eta")[0] for N in NS]
    put("ltWidePct", "%d" % math.ceil(100 * max(wd) - 1e-9), "beta, N = 0..3: the band of Fig. 2 is nowhere wider than this, per cent of the ratio (from the last known order but BACK on)")
    put("ltWideEtaphiPct", "%d" % math.ceil(100 * max(we) - 1e-9), "the same for eta_phi2, N = 0..3")
    put("ltWideEtaLow", "%d" % round(100 * min(wt)), "eta, N = 0..3: the largest width of the band, per cent, least and most over N")
    put("ltWideEtaHigh", "%d" % round(100 * max(wt)), "")
    # the picture of the first two corrections (Results): they cancel at k0 = |d2|/d1, and their sum is largest at 2 k0
    RB = {N: R["beta N=%d" % N] for N in NS}
    put("ltRSevenPct", fixed(100 * (RB[1]["ratios"]["7"] - 1), 1), "beta, N = 1: r_7 - 1, per cent (six loops)")
    put("ltREight", fixed(RB[1]["ratios"]["8"], 3), "beta, N = 1: r_8")
    assert all(RB[N]["d"][0] > 0 > RB[N]["d"][1] for N in NS)
    put("ltDTwoKLow", fixed(max(t["tp"][1] for t in b), 2), "d2/k^2 of beta at k = 11, N = 0..3: the smallest and the largest in size")
    put("ltDTwoKHigh", fixed(min(t["tp"][1] for t in b), 2), "")
    for N, nm in zip(NS, NAMES):
        put("ltKZero" + nm, fixed(abs(RB[N]["d"][1]) / RB[N]["d"][0], 1), "beta, N = %d: k0 = |d2|/d1" % N)
    put("ltDOneKNzero", fixed(b[0]["tp"][0], 2, True), "beta, N = 0, k = 11: d1/k and d2/k^2")
    put("ltDTwoKNzero", fixed(b[0]["tp"][1], 2, True), "")
    def top(ds, k0):
        """the maximum over k >= k0 of the four corrections alone"""
        return max(1 + sum(d / (k0 + 0.01 * i) ** (j + 1) for j, d in enumerate(ds)) for i in range(40000))
    mf = [top(RB[N]["d"], RB[N]["kmax"]) for N in NS]
    put("ltMaxFourLow", fixed(min(mf), 2), "beta, N = 0..3: the maximum of 1 + sum d_j/k^j beyond the known orders, least and largest")
    put("ltMaxFourHigh", fixed(max(mf), 2), "")
    # continuations in inverse powers through the last known ratios, with the limit imposed: with the four corrections
    # and FAR_WITH further powers, and without them with FAR_WITHOUT powers, beta, N = 1, at the next order and at K_FAR
    r1 = RB[1]
    rs1, km1, B1 = {int(k): v for k, v in r1["ratios"].items()}, r1["kmax"], r1["b"]
    far = {}
    for tag, ds in (("with", r1["d"]), ("without", [])):
        cs = [RF.fit(rs1, list(range(km1 - q + 1, km1 + 1)), "pow", ds, q, B1) for q in (FAR_WITH if tag == "with" else FAR_WITHOUT)]
        far[tag] = {k: [F.evaluate(k, "pow", c, B1) for c in cs] for k in (km1 + 1, K_FAR)}
    nw, ww = far["without"], far["with"]
    assert max(nw[km1 + 1]) - min(nw[km1 + 1]) < 0.01 and abs(min(nw[km1 + 1]) - min(ww[km1 + 1])) < 0.01
    put("ltFarK", "%d" % K_FAR, "the order of the comparison of the continuations with and without the corrections")
    assert nw[K_FAR][0] < nw[K_FAR][1] < nw[K_FAR][2] and len(nw[K_FAR]) == 3
    put("ltNoCorrLow", fixed(nw[K_FAR][0], 2), "beta, N = 1, k = K_FAR, without the corrections (limit imposed, two, three and four inverse powers)")
    put("ltNoCorrMid", fixed(nw[K_FAR][1], 2), "")
    put("ltNoCorrHigh", fixed(nw[K_FAR][2], 2), "")
    assert list(FAR_WITH)[O[1]["m"] - 1] == O[1]["m"] and abs(ww[km1 + 1][O[1]["m"] - 1] - nxt[1]) < 1e-9
    put("ltWithCorrFar", fixed(ww[K_FAR][O[1]["m"] - 1], 3), "the same order with the four corrections: the continuation of the text (ltLongM fitted terms)")
    put("ltWithCorrPct", fixed(math.ceil(1000 * (max(ww[K_FAR]) / min(ww[K_FAR]) - 1) - 1e-9) / 10.0, 1),
        "with the four corrections and from one to seven further powers: they agree within this, per cent")
    # eta_phi2: where its first two corrections cancel, and the maxima of the continuation with three fitted terms
    RE = {N: R["eta_phi2 N=%d" % N] for N in NS}
    assert all(RE[N]["d"][0] > 0 > RE[N]["d"][1] for N in NS)
    for N, nm in zip(NS, NAMES):
        put("ltKZeroEtaphi" + nm, "%d" % round(abs(RE[N]["d"][1]) / RE[N]["d"][0]), "eta_phi2, N = %d: k0 = |d2|/d1" % N)
    for N, nm, dec in ((0, "Nzero", 3), (3, "Nthree", 2)):
        m3 = F.maximum(CO.central(RE[N], "eta_phi2"), RE[N]["kmax"], 3000)
        put("ltMaxREtaphi" + nm, fixed(m3[1], dec), "eta_phi2, N = %d: the maximum of the continuation, and its order" % N)
        put("ltMaxKEtaphi" + nm, "%d" % round(m3[0]), "")
    assert all(RE[N]["ratios"]["10"] < 1 for N in (0, 1, 2)) and RE[3]["ratios"]["10"] > 1
    # eta: at N = 0, 1 the first two corrections have one sign; the predictions rise with the number of fitted terms
    RH = {N: R["eta N=%d" % N] for N in NS}
    assert all(RH[N]["d"][0] < 0 and RH[N]["d"][1] < 0 for N in (0, 1))
    assert all(RH[N]["ordered"]["next"][str(q + 1)] > RH[N]["ordered"]["next"][str(q)] for N in NS for q in range(3, 8))
    # the continuation with two fitted terms overshoots every withheld ratio of beta and eta_phi2
    assert all(v > 0 for f in ("beta", "eta_phi2") for N in NS for s in "123" for v in R["%s N=%d" % (f, N)]["ordered"]["withheld"][s]["2"])
    ex1 = [c["ordered"]["exact"] for c in R1.values()]
    assert all(e[m]["below"] for e in ex1 for m in ("5", "6")) and all(e["2"]["above_to"] >= 25 for e in ex1)
    return M, T


def amplitudes():
    """a and the amplitudes c of beta, eta_phi2 and eta for N = 0..3, from the leading estimate of series/largeorder.py
    (as instanton/paper.py does for the table of the large-order paper)"""
    if IN.SERIES not in sys.path:
        sys.path.insert(0, IN.SERIES)
    import largeorder as LO
    out = {}
    for N in NS:
        a, cs = None, []
        for f, bf in (("beta", 3 + N / 2.0), ("eta_phi2", 3 + N / 2.0), ("eta", 2 + N / 2.0)):
            est = {k: LO.asymptotic(k, f, N) for k in (10, 11, 20, 21)}
            av = [-est[k + 1] / est[k] / (k + bf + 1) for k in (10, 20)]
            cv = [est[k] / ((-av[0]) ** k * math.gamma(k + bf + 1)) for k in (10, 20)]
            assert abs(av[1] / av[0] - 1) < 1e-12 and abs(cv[1] / cv[0] - 1) < 1e-11 and cv[0] > 0, (f, N, av, cv)
            assert a is None or abs(av[0] / a - 1) < 1e-12
            a = av[0]
            cs.append(cv[0])
        out[N] = [a] + cs
    return out


def significant(x, n):
    """x > 0 with n significant digits, without an exponent"""
    return "%.*f" % (n - 1 - int(math.floor(math.log10(x))), x)


def table_two():
    amp = amplitudes()
    L = ["%d&%s\\\\" % (N, "&".join(significant(x, 8) for x in amp[N])) for N in NS]
    L[-1] = L[-1][:-2]
    return L


def table_one(cells):
    L = []
    for i, (f, tex) in enumerate(FUNCS):
        if i:
            L.append(r"\hline")
        for N in NS:
            c = cells[(f, N)]
            row = [c[0], c[1], c[2], scaled_cell(c[3], 100 if f == "eta" else 10)]
            L.append("%s&%d&%s\\\\" % ("$%s$" % tex if N == 0 else "", N, "&".join("$%s$" % x for x in row)))
    L[-1] = L[-1][:-2]
    return L


# ----------------------------------------------------------------------------- the figure
def coords(pts):
    return " ".join("(%.5f,%.5f)" % p for p in pts)


def curves(r, f):
    """the grid in 1/k from the limit to the last known order, the edges of the band (from the limit to the last
    known order but BACK, so that the band covers the last known coefficients), the continuation and its maximum"""
    km = r["kmax"]
    c0, hw = CO.central(r, f), CO.halfwidth(r, f)
    xs = [i / (NPT * km) for i in range(NPT + 1)]
    xb = [i / (NPT * (km - CO.BACK)) for i in range(NPT + 1)]
    lo = [(x, c0(1.0 / x) - hw(1.0 / x) if x > 0 else 1.0) for x in xb]
    hi = [(x, c0(1.0 / x) + hw(1.0 / x) if x > 0 else 1.0) for x in xb]
    line = [(x, c0(1.0 / x) if x > 0 else 1.0) for x in xs]
    return xs, lo, hi, line, None if f in CO.NO_STAR else F.maximum(c0, km, 3000)


def panel(R, f, title, letter, first):
    under, over, ys = [], [], []
    for N in NS:
        r = R["%s N=%d" % (f, N)]
        col, mark, size = LF.OURS[N]
        _, lo, hi, line, mx = curves(r, f)
        known = [(1.0 / int(k), v) for k, v in sorted(r["ratios"].items(), key=lambda kv: int(kv[0])) if int(k) >= KMINFIG[f]]
        ys += [v for _, v in known] + [v for _, v in lo] + [v for _, v in hi]
        under.append(r"\addplot[fill=%s, fill opacity=0.18, draw=none, forget plot] coordinates {%s} -- cycle;" % (col, coords(lo + hi[::-1])))
        # the edges of the band traced, so that it shows where it is narrow
        for edge in (lo, hi):
            under.append(r"\addplot[color=%s, very thin, opacity=0.55, forget plot] coordinates {%s};" % (col, coords(edge)))
        under.append(r"\addplot[color=%s, thick, dashed, forget plot] coordinates {%s};" % (col, coords(line)))
        over.append(r"\addplot[color=%s, thick, mark=%s, mark size=%s] coordinates {%s};" % (col, mark, size, coords(known)))
        if mx and 1.0 / mx[0] > 0.004 and f not in CO.NO_STAR:
            over.append(r"\addplot[color=%s, only marks, mark=star, mark size=3pt, thick, forget plot] coordinates {(%.5f,%.5f)};" % (col, 1.0 / mx[0], mx[1]))
            ys.append(mx[1])
    pad = 0.07 * (max(ys) - min(ys))
    # the horizontal scale ends just beyond the first order drawn
    xmax = 1.0 / KMINFIG[f] + 0.01
    scale = "" if KMINFIG[f] == 4 else ", xmax=%.2f, xtick={%s}" % (xmax, ",".join("%g" % (0.05 * i) for i in range(int(xmax / 0.05 + 1e-9) + 1)))
    L = [r"\nextgroupplot[title={(%s) %s}, ymin=%.3f, ymax=%.3f%s%s]" % (letter, title, min(ys) - pad, max(ys) + pad, scale,
                                                                          ", legend pos=north west, legend columns=2" if first else ""),
         r"\addplot[gray, thin, forget plot] coordinates {(0,1) (%.2f,1)};" % xmax] + under + over
    L.append(r"\addplot[only marks, mark=*, mark size=1.6pt, black, forget plot] coordinates {(0,1)};")
    if first:
        L.append(r"\legend{%s}" % ", ".join("$N=%d$" % N for N in NS))
    return L


def detail(r, letter):
    ds = r["d"]
    xs, lo, hi, line, mx = curves(r, "beta")
    four = [(x, 1 + sum(d * x ** (j + 1) for j, d in enumerate(ds))) for x in xs]
    known = [(1.0 / int(k), v) for k, v in sorted(r["ratios"].items(), key=lambda kv: int(kv[0])) if int(k) >= 5]
    ymin, ymax = 0.97, 1.27
    L = [r"\nextgroupplot[title={(%s) $\beta$, $N=1$}, xmin=0, xmax=0.21, ymin=%.2f, ymax=%.2f, xtick={0,0.05,0.1,0.15,0.2},"
         r" legend pos=north east, legend columns=1]" % (letter, ymin, ymax),
         r"\addplot[gray, thin, forget plot] coordinates {(0,1) (0.21,1)};",
         r"\addplot[fill=blue, fill opacity=0.18, draw=none, forget plot] coordinates {%s} -- cycle;" % coords(lo + hi[::-1]),
         r"\addplot[color=blue, very thin, opacity=0.55, forget plot] coordinates {%s};" % coords(lo),
         r"\addplot[color=blue, very thin, opacity=0.55, forget plot] coordinates {%s};" % coords(hi),
         r"\addplot[color=blue, thick, mark=*, mark size=1.6pt] coordinates {%s};" % coords(known),
         r"\addplot[orange!85!black, densely dotted, very thick] coordinates {(0,1) (%.5f,%.5f)};" % ((ymax - 1) / ds[0], ymax),
         r"\addplot[violet, dashdotted, thick] coordinates {%s};" % coords(four),
         r"\addplot[color=blue, thick, dashed] coordinates {%s};" % coords(line)]
    if mx:
        L.append(r"\addplot[color=blue, only marks, mark=star, mark size=3pt, thick, forget plot] coordinates {(%.5f,%.5f)};" % (1.0 / mx[0], mx[1]))
    L.append(r"\addplot[only marks, mark=*, mark size=1.6pt, black, forget plot] coordinates {(0,1)};")
    L.append(r"\legend{known, $1+d_1/k$, $1+\sum_{j=1}^{4}d_j/k^j$, continuation}")
    return L


def figure(R):
    L = [r"\documentclass[border=4pt]{standalone}", r"\usepackage{amsmath}", r"\usepackage{pgfplots}",
         r"\usepgfplotslibrary{groupplots}", r"\pgfplotsset{compat=1.15}", r"\begin{document}",
         r"\newlength\figwidth", r"\setlength\figwidth{17.8cm}", r"\begin{tikzpicture}",
         r"\begin{groupplot}[group style={group size=2 by 2, horizontal sep=1.5cm, vertical sep=1.7cm},",
         r"  width=0.47\figwidth, height=0.34\figwidth, xmin=0, xmax=0.26, xlabel={$1/k$}, ylabel={$r_k$},",
         r"  xtick={0,0.05,0.1,0.15,0.2,0.25}, xticklabel style={/pgf/number format/fixed}, title style={font=\small, yshift=-0.6ex},",
         r"  grid=major, grid style={gray!25}, legend cell align=left,",
         r"  legend style={font=\scriptsize, draw=none, fill=white, fill opacity=0.8, text opacity=1,"
         r" /tikz/every even column/.append style={column sep=0.6em}}]"]
    L += detail(R["beta N=1"], "a")
    for i, (f, tex) in enumerate(FUNCS):
        L += panel(R, f, "$%s$" % tex, "bcd"[i], i == 0)
    return L + [r"\end{groupplot}", r"\end{tikzpicture}", r"\end{document}"]


# ----------------------------------------------------------------------------- output
def head(name, what):
    return ["%% generated/%s -- %s" % (name, what),
            "% WRITTEN BY instanton/letter.py (make -C instanton letter) from instanton/generated/refit-d3.json and",
            "% d1-d3.json, the cells and counts of the table of d1 to d4 (computed by instanton/paper.py) and",
            "% series/largeorder.py.  Do not edit by hand."]


def generate(out):
    RR = json.load(open(os.path.join(HERE, "generated", "refit-d3.json")))
    R = RR["d3"]
    D1 = json.load(open(os.path.join(HERE, "generated", "d1-d3.json")), parse_float=str)
    cells, lo = large_order()
    M, _ = values(R, D1, cells, lo, RR["d1"])
    files = {"values.tex": head("values.tex", "the numbers of the text of the Letter.")
             + ["\\newcommand*{\\%s}{%s}%s" % (n, v, "% " + c if c else "") for n, v, c in M],
             "tableone.tex": head("tableone.tex", "the rows of Table I (d1 to d4, N = 0..3).") + table_one(cells),
             "tabletwo.tex": head("tabletwo.tex", "the rows of the table of the End Matter (a and the leading amplitudes, N = 0..3).") + table_two(),
             "ratiosfig.tex": head("ratiosfig.tex", "Fig. 2 (compiled to figures/ratios.pdf by the Makefile of the Letter).") + figure(R)}
    os.makedirs(out, exist_ok=True)
    for name, lines in files.items():
        with open(os.path.join(out, name), "w") as fh:
            fh.write("\n".join(lines) + "\n")
    return sorted(files)


def main(argv):
    out = os.path.join(os.path.dirname(HERE), "papers", "letter", "generated")
    if argv[:1] == ["--out"]:
        out = argv[1]
    elif argv:
        sys.exit(__doc__)
    print("written in %s: %s" % (out, ", ".join(generate(out))))


if __name__ == "__main__":
    main(sys.argv[1:])
