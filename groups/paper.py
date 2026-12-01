#!/usr/bin/env python3
# paper.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# The numbers of the ten-loop paper on the models with two couplings, from groups/generated/: the macros of the text
# (../papers/ten-loop/generated/groups.tex: counts, degrees, the exact checks, the comparisons with the literature,
# selected coefficients, the resummation of the cubic model; then those of the O(n) x O(3) and U(n) x U(m) models and
# of the dilute Ising model) and the bodies of the table of the series that fixes N_c (groupsnc.tex), of the table of
# the resummation (groupsres.tex) and of the table of the pseudo-epsilon series of n^+(m, 3) (groupspe.tex); with
# 'fixedpoints', the macros of the resummation of the other models (groupsfp.tex) and the body of its figure
# (groupsfpfig.tex).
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
"""paper.py -- the paper's file of the models with two couplings.

usage: paper.py [--generated DIR] [--tex FILE] [--table FILE] [--restable FILE] [--petable FILE]
       paper.py fixedpoints [--generated DIR] [--tex FILE] [--figure FILE] [--table FILE]

Reads DIR/{cubic,onm,onm3,unum2,unum3,unum4,unum6}-{sums,coefficients}.json, DIR/cubic-resummation.json and
DIR/unum-pseudoeps.json (default groups/generated), the published series of ../results/checks/groups/, the summary
of the stored general sums of U(n) x U(m) (../results/checks/groups/gsums/UnxUm/summary.txt), those of the stored
orders of O(n) x O(m) (orders/onm/, onm3/summary.txt), the cost of the weights made on the workstation
(weights-cost.tsv) and the summaries of the orders made again on the cluster (timing/), and writes FILE (default
../papers/ten-loop/generated/groups.tex), one \\newcommand* per number, and the bodies of the three tables (default
groupsnc.tex, groupsres.tex and groupspe.tex next to it); a summary of what was written on stdout.  The macros of the
O(n) x O(3) and U(n) x U(m) models and of the dilute Ising model follow those of the cubic and O(n) x O(2) models in
FILE.  Contract (names: grp + what; digits spelled out):
  \\grpCubicClasses, \\grpOnmClasses           classes of the ledger weighted (b1-b10, h2-h10, c1-c10)
  \\grpCubicBetaDegree, \\grpCubicEtaDegree     highest total degree of beta and of eta, eta_phi2 (cubic)
  \\grpOnmBetaDegree, \\grpOnmEtaDegree         the same for O(n) x O(2)
  \\grpCubicNewBeta, \\grpCubicNewEta           new mixed coefficients (j >= 1, beyond Phi4tools' degrees 8 and 8)
  \\grpCubicChecksFailed, \\grpOnmChecksFailed  classes failing an exact check (0)
  \\grpCPVsixrel                               vs CPV: the median relative deviation of the six-loop entries of beta,
                                              one digit (math mode); paper.py stops unless every six-loop pull of
                                              beta is negative and the mean pull rounds to -3, as the text states
  \\grpCPVmaxpull, \\grpCPVsixpull              vs CPV: max |pull| at three to five loops; mean pull of beta at six
  \\grpPhimaxpull, \\grpPhiEtamaxpull         vs Phi4tools: max |pull| of beta (three to seven loops), of eta and
  \\grpPhiEtapull, \\grpPhiEtatpull             eta_phi2 (three to eight); mean pull of the eight-loop eta and of
                                              the seven-loop eta_phi2
  \\grpPRVmaxpull, \\grpPRVsixpull              vs PRV: the same as for CPV
  \\grp<table>I<i>J<j>N<N>                     coefficient (i, j) of a table (bu, bv, ephi, et) at N, with error
The resummation (cubic-resummation.json, resummation.py; values with the error of the resummation, fixed point
included; "Six" is the six-loop value, the rest ten loops):
  \\grpResNc, \\grpResNcSix                   N_c
  \\grpResOmegaOthree, ..Six                   omega2 at the O(3) fixed point
  \\grpResN<N><X>, N = Three, Four             the cubic fixed point: X = Ustar, Vstar, OmegaOne, OmegaTwo, Nu, Eta
  \\grpResDnu, \\grpResDeta                    nu, eta at the cubic fixed point minus those at the O(3) one (N = 3)
  \\grpResGain<X>                              the error at six loops over that at ten (N = 3; X = Fp: ubar* and vbar*,
                                              range; Nc; OmegaTwo; Nu; Eta)
  \\grpResStatRatio                            the largest statistical error over the resummation error (ten loops)
  \\grpResNtwoDev                              the largest deviation of the N = 2 control (a power of ten)
  \\grpResIsingOmega, ..Exact                  omega2 at the Ising fixed point and 3 - 2/nu_I
  \\grpResInfNu, \\grpResInfOmega (..Exact)    N -> infinity: nu and omega2, and nu_I/(1 - alpha_I), alpha_I/nu_I
  \\grpResCPV<X>                               CPV's procedure on our six-loop series, N = 3 (X = Ustar, Vstar,
                                              OmegaOne, OmegaTwo) and N_c (X = Nc; tenNc: ten loops), one standard
                                              deviation
  \\grpLit<source><X>                          the published values (resummation.LITERATURE): CPVsix<X> (six loops,
                                              one standard deviation), CPV<X> (final), Eps..., MC..., CBbound
  \\grpResPull<X>                              (ours - theirs) / combined error: Eps (N_c), MCOmegaOthree,
                                              MCOmegaTwo, MCDnu, MCNuNfour, MCEtaNfour
  \\grpResBoundSigma                           (bound - ours) / error of omega2 at the O(3) fixed point
  \\grpResNcAbove                              the smallest (3 - N_c)/error over six to ten loops
  \\grpResNcMC                                 the N_c that the Monte Carlo omega2 at N = 3 gives with our slope
The other models (models/onm3.json, unum<m>.json; unum.py; the literature of results/checks/groups/):
  \\grpOnmThreeClasses, \\grpUnumClasses        classes weighted (b1-b10, h2-h10, c1-c10)
  \\grpOnmThreeBetaDegree, ..EtaDegree,         highest total degree of beta and of eta, eta_phi2 (O(n) x O(3);
  \\grpUnumBetaDegree, \\grpUnumEtaDegree       U(n) x U(m))
  \\grpOnmThreeChecksFailed                     classes of O(n) x O(3) failing an exact check (0)
  \\grpUnumFailed                               classes of the stored general sums of U(n) x U(m) that failed (0)
  \\grpUnumMaxGB                               the largest memory of one of the processes of the cluster run that made
                                              them (GB = 10^9 bytes; summary.txt gives MiB)
  \\grpCubicTenCpuHours, \\grpOnmTenCpuHours,   the CPU hours of the weights of b10 of the cubic, O(n) x O(2),
  \\grpOnmThreeTenCpuHours, \\grpUnumTenCpuHours O(n) x O(3) and U(n) x U(m) models, two significant digits, from
                                              the records of every order (weights-cost.tsv: the time of the threads of
                                              the orders made on the workstation; the summaries of the stored orders
                                              and general sums: the CPU time of the cluster runs); paper.py stops
                                              unless b10 is more than half of every model's 29 orders, as the text
                                              states
  \\grp<Model>{Seven,Eight,Nine}CpuHours        the same for b7, b8 and b9 (Model: Cubic, Onm, OnmThree, Unum): with those
                                              of b10 the rows of the table of the cost of the weights, every one a CPU
                                              time of the cluster (the summaries of timing/, of the stored orders and
                                              of the general sums; paper.py stops if one is missing)
  \\grpBPVmaxpull, \\grpBPVsixpull              vs BPV03 at n = m = 2, 3, 4, 6: max |pull| at three to five loops;
                                              mean pull of the six-loop beta at n = m = 2
  \\grpPVmaxpull                                vs PV13 (U(2) x U(2), eta and eta_phi2 to six loops): max |pull|,
                                              the flagged entry left out
  \\grpPVsignOurs, \\grpPVsignTheirs            the flagged entry (ubar vbar^4 of eta): ours, theirs as printed
                                              (math mode, with their signs)
  \\grpUtwoOfourDev                             U(2) x U(2) (unum2, n = 2) against O(4) x O(2) (onm, n = 4): the
                                              largest relative deviation of a coefficient (math mode)
  \\grpOthreeOtwoDev                            O(2) x O(3) (onm3, n = 2) against O(3) x O(2) (onm, n = 3): the same
  \\grpCPterms, \\grpCPnew, \\grpCPmaxdev       CP04's terms of n^+(m, 3), the terms beyond them, the largest
                                              deviation of theirs from ours in units of their last digit
  \\grpCPorder                                  the highest power of tau of our series of n^+(m, 3)
  \\grpPVdilmaxpull, \\grpPVdilsixpull          the cubic model at N = 0 against PV00's MN model at M = 1, N = 0 (the
                                              dilute Ising model): max |pull| at three to five loops; mean pull of
                                              the six-loop beta
Every name is defined; a number that the sums do not give is "---".  The macros of the resummation and of the
literature are for math mode (a plain minus sign), the others for text.
The table bodies: groupsnc.tex, one row per power i of ubar of d beta_vbar / d vbar at vbar = 0 = sum_i b^(v)_i0
ubar^i, the entries R_N^-i b^(v)_i0 at N = 2, 3, 4, a dagger on the rows beyond Phi4tools (i >= 8); groupsres.tex,
one row per loop order (six to ten) with N_c, omega2 at the O(3) and at the cubic fixed point (N = 3) and nu_cubic -
nu_O(3), then the rows of the literature (resummation.LITERATURE); groupspe.tex, one row per power k of tau of
n^+(m, 3) = sum_k c_k tau^k, ours (unum-pseudoeps.json, with errors) and CP04's at m = 2, 3, 4, a dagger on the rows
beyond CP04.

'fixedpoints' reads DIR/fixedpoints.json (fixedpoints.py) and writes FILE (default
../papers/ten-loop/generated/groupsfp.tex), one \\newcommand* per number, the body of the figure of the fixed points
(default groupsfpfig.tex next to it) and the body of the table of the fixed points that the text discusses and names
(default groupsfptab.tex next to it: per point of FP_NAMED its name, \\fpname<X> of main.tex, its model, the signs of
ubar* and vbar* and rho at the highest order at which it is selected, the panel of the figure, those orders, its shares
at six to ten loops); nothing on stdout.  Contract (math mode unless marked; errors those of the
resummation; shares in per cent, rounded):
  \\grpFp<P><X>                                the fixed points inside the summable region at their last order (ten
                                              loops): P = Usix, Ueight (U(6),
                                              U(8) x U(2)), Oseven, Oeight (O(7), O(8) x O(2)); X = Ustar, Vstar,
                                              OmegaOne, OmegaTwo, Eta, Nu, Rho
  \\grpFpRobustShare                           their smallest share at any order (text mode, rounded down)
  \\grpFpUeightThreeSelected                   the orders at which U(8) x U(3), the fifth point inside the summable
                                              region, is selected (text mode, words); paper.py stops unless its rho
                                              lies in [0, FP_EDGE) there ("close to its edge") and that of the four
                                              at FP_EDGE or above at every selected order ("well inside")
  \\grpFpPVUstarSix, \\grpFpPVVstarSix          the fixed point of Pelissetto and Vicari selected at six loops
  \\grpFpPVShares                              its shares at six to ten loops (text mode, "76, 56, ... and 1")
  \\grpFpPVLastSelected                        the highest order at which a point is selected (text mode, a word)
  \\grpFpPVUnselected, \\grpFpPVTenPairs        the orders above it ("nine and ten"), the pairs of the ten-loop share
                                              (text mode, words)
  \\grpFpScan, \\grpFpScanFine                  the cells per side of the scan of the share and of the finest one of
                                              the test of convergence in the starts
  \\grpFpStartsDev, \\grpFpWindowDev            the largest change of a share, in pairs, with the finer scans and with
                                              the window enlarged by half (the series and orders of the tests)
  \\grpFpTestsClause, \\grpFpTestsSeries        the same in words, the clause of the text, and the number of series
                                              tested (text mode)
  \\grpFpPVTenZeros                            the zeros of the plane at ten loops, for the caption (text mode)
  \\grpFpSameModelDev                          U(2) x U(2) and O(4) x O(2), FP_SAME: the largest difference of the
                                              shares of the same fixed point, in pairs (text mode, a word)
  \\grpFpGridPairs, \\grpFpGridPVShares,        the control of the grid (fixedpoints.json, grid25): its pairs (625),
  \\grpFpGridOthers, \\grpFpGridDev             the shares of the point of PV13 on it (text mode, per cent), the other
                                              series and the largest difference of their shares on the two grids (per
                                              cent points, rounded up)
  \\grpFpApartPairs                            the pairs with stable zeros in two separate groups of a window (apart)
  \\grpFp<C>Share<L>                           shares: C = OtwoCh, OthreeCh (chiral points of O(2) x O(2), O(3) x
                                              O(2)), OtwoCol (O(2) x O(2), vbar < 0); L = Six, Ten (text mode)
  \\grpFpOtwoColShares                         the shares of O(2) x O(2), vbar < 0, at six to ten loops (text mode)
  \\grpFpNplus, \\grpFpNplusStat               n^+(2, 3), Calabrese and Parruccini's recipe at tau^9, its total
                                              error (recipe and statistical in quadrature); the statistical error
  \\grpFpNplusFrom                             the lowest order K from which every estimate lies within the total
                                              error of the final one
  \\grpFpAxisDev, \\grpFpUtwoOfourDev,          the controls: vbar = 0 against the stored O(N) points; U(2) x U(2)
  \\grpFpCubicDev                              against O(4) x O(2); the engine at the stored cubic point (powers of
                                              ten)
  \\grpFpPairs                                 the pairs (b, alpha) of the share (169)
  \\grpLitPV<S><X>, \\grpLitPRV<n><X>, \\grpLitCPNplus   the published values (fixedpoints.LITERATURE): S = Mzm, Ms
The figure body: the colours of n (famN2 .. famN8) and of the loop orders of the plane (ordL6 .. ordL10, from pink
to indigo), the styles fp, fpfam (the panels of the families), fpinner (no y label, no tick labels, nothing in the box),
fpOOa, fpOOb, fpOOiii, fpUU (their ranges), fpplane, fpnplus (with the range of n^+ and its ticks), the key of the
figure (\\fpKey, the contents of a tikzpicture), and one macro per panel, \\fpOOa, \\fpOOb, \\fpOOiii (O(n) x O(2)
chiral, vbar < 0, O(n) x O(3)), \\fpNplus, \\fpUU, \\fpPlane (the contents of an axis environment; FP_PANELS lists
the series of the families).  A share of FP_CROSS (10) per cent or less is a cross of fixed size, a larger one a disc
of area proportional to it; every series of a family has its own label, at the height of its last point; the boxes
of the panels hold their ink, so that sections/groupsfp.tex can measure their widths.
"""
import json, math, os, sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "series"))
sys.path.insert(0, HERE)
import rebar_ledger as RL  # noqa: E402
import literature as LIT  # noqa: E402
import resummation as RE  # noqa: E402
import rg  # noqa: E402
import unum as UN  # noqa: E402

WORDS = ["Zero", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine", "Ten", "Eleven"]
PHI4TOOLS_DEGREE = {"bu": 8, "bv": 8, "ephi": 8, "et": 8}      # the highest total degree of Phi4tools' tables
# Selected coefficients quoted by name: (table, i, j, N list)
QUOTED = [("bv", i, 0, (2, 3, 4)) for i in (8, 9, 10)] + \
         [("bu", 5, 5, (2, 3, 4)), ("bv", 5, 5, (2, 3, 4)), ("ephi", 5, 5, (2, 3, 4)), ("et", 5, 5, (2, 3, 4)),
          ("bu", 0, 10, (3,)), ("bv", 0, 10, (3,)), ("ephi", 0, 10, (3,))]


def thin(n):
    s = str(n)
    if len(s) <= 4:
        return s
    out = []
    while s:
        out.insert(0, s[-3:])
        s = s[:-3]
    return "\\,".join(out)


def num(v, e):
    return RL.fmt_err(v, e).replace("-", "$-$") if v < 0 else RL.fmt_err(v, e)


def failed(sums):
    """classes failing any exact check (the checks of an order count the same classes)"""
    return sum(max(c[1] for c in e["checks"].values()) for e in sums["orders"].values())


def new_mixed(res, table, lo):
    """entries of total degree above lo that are neither O(N) ones (vbar^0 in beta_ubar, eta, eta_phi2) nor Ising
    ones (ubar^0 in beta_vbar, eta, eta_phi2)"""
    n = 0
    for k in res["poly"][table]:
        i, j = map(int, k.split(","))
        if LIT.degree(res["group"], table, i, j) <= lo:
            continue
        if (j == 0 and table != "bv") or (i == 0 and table != "bu"):
            continue
        n += 1
    return n


def lit(t):
    """a published value as its source prints it (for math mode)"""
    return t[2]


def litcell(t):
    """the same in a table cell (text mode)"""
    return t[2].replace("-", "$-$") if t[2].startswith("-") else t[2]


def val(v, e):
    """a value with its error, for math mode"""
    return RL.fmt_err(v, e)


def pull(x, ex, y, ey):
    return "%.1f" % ((x - y) / math.hypot(ex, ey))


def resummation(res, macro):
    """the macros of the resummation of the cubic model (all for math mode)"""
    q = lambda r: val(r["value"], r["err"])
    C, O, D = res["cubic"], res["on"], res["diff"]["3"]
    macro("grpResNc", val(res["nc"]["10"]["value"], res["nc"]["10"]["err"]), "N_c, ten loops")
    macro("grpResNcSix", val(res["nc"]["6"]["value"], res["nc"]["6"]["err"]), "N_c, six loops")
    macro("grpResOmegaOthree", q(O["3"]["10"]["omega2"]), "omega2 at the O(3) fixed point, ten loops")
    macro("grpResOmegaOthreeSix", q(O["3"]["6"]["omega2"]), "omega2 at the O(3) fixed point, six loops")
    for N, w in (("3", "Three"), ("4", "Four")):
        for k, x in (("ustar", "Ustar"), ("vstar", "Vstar"), ("omega1", "OmegaOne"), ("omega2", "OmegaTwo"),
                     ("nu", "Nu"), ("eta", "Eta")):
            macro("grpResN%s%s" % (w, x), q(C[N]["10"][k]), "cubic fixed point, N = %s, ten loops: %s" % (N, k))
    macro("grpResDnu", q(D["10"]["nu"]), "nu_cubic - nu_O(3), ten loops")
    macro("grpResDeta", q(D["10"]["eta"]), "eta_cubic - eta_O(3), ten loops")
    g = lambda r6, r10: r6["err"] / r10["err"]
    c6, c10 = C["3"]["6"], C["3"]["10"]
    fp = [g(c6[k], c10[k]) for k in ("ustar", "vstar")]
    macro("grpResGainFp", "%d--%d" % (round(min(fp)), round(max(fp))),
          "error of ubar*, vbar* (N = 3): six over ten loops (text mode)")
    macro("grpResGainNc", "%d" % round(res["nc"]["6"]["err"] / res["nc"]["10"]["err"]),
          "error of N_c: six over ten loops")
    macro("grpResGainOmegaTwo", "%d" % round(g(c6["omega2"], c10["omega2"])), "error of omega2 (N = 3): six over ten")
    macro("grpResGainNu", "%.1f" % g(c6["nu"], c10["nu"]), "error of nu (N = 3): six over ten loops")
    macro("grpResGainEta", "%.1f" % g(c6["eta"], c10["eta"]), "error of eta (N = 3): six over ten loops")
    ratios = [C[N]["10"]["stat"][k] / C[N]["10"][k]["err"] for N in ("3", "4")
              for k in ("ustar", "vstar", "omega1", "omega2", "eta", "nu")]
    ratios += [O[N]["10"]["stat"][k] / O[N]["10"][k]["err"] for N in ("2", "3", "4") for k in ("ustar", "omega2")]
    ratios.append(res["nc"]["10"]["stat"] / res["nc"]["10"]["err"])
    macro("grpResStatRatio", "%.2f" % max(ratios), "largest statistical error over the resummation error, ten loops")
    n2 = max(abs(d[k]) for d in res["controls"]["N2"].values() for k in ("ustar", "vstar", "eta", "nu"))
    macro("grpResNtwoDev", "10^{%d}" % math.ceil(math.log10(n2)), "N = 2 control: largest deviation of ubar*, vbar*, "
          "eta, nu over six to ten loops (%.1e), in math mode" % n2)
    macro("grpResIsingOmega", q(res["ising"]["10"]["omega2"]), "omega2 at the Ising fixed point, ten loops")
    macro("grpResIsingOmegaExact", "%.5f" % res["controls"]["Ising"]["omega2_exact"], "3 - 2/nu_I")
    I = res["controls"]["inf"]
    macro("grpResInfNu", q(C["inf"]["10"]["nu"]), "nu at the cubic fixed point, N -> infinity, ten loops")
    macro("grpResInfNuExact", "%.5f" % I["nu_exact"], "nu_I/(1 - alpha_I)")
    macro("grpResInfOmega", q(C["inf"]["10"]["omega2"]), "omega2 at the cubic fixed point, N -> infinity, ten loops")
    macro("grpResInfOmegaExact", "%.5f" % I["omega2_exact"], "alpha_I/nu_I")
    cp = res["cpv"]["6"]
    for k, x in (("ustar", "Ustar"), ("vstar", "Vstar"), ("omega1", "OmegaOne"), ("omega2", "OmegaTwo")):
        macro("grpResCPV%s" % x, val(*cp["cubic"]["3"][k]), "CPV's procedure on our six-loop series, N = 3: %s" % k)
        macro("grpLitCPVsix%s" % x, lit(RE.LITERATURE["CPV6"]["cubic"][3][k]), "CPV, six loops, N = 3: %s" % k)
    macro("grpResCPVNc", val(*cp["nc"]["Nc"]), "CPV's procedure on our six-loop series: N_c")
    macro("grpLitCPVsixNc", lit(RE.LITERATURE["CPV6"]["Nc"]), "CPV, six loops: N_c")
    macro("grpResCPVtenNc", val(*res["cpv"]["10"]["nc"]["Nc"]), "CPV's procedure on our ten-loop series: N_c")
    L = RE.LITERATURE
    macro("grpLitCPVNc", lit(L["CPV"]["Nc"]), "CPV, final: N_c")
    macro("grpLitCPVOmegaOthree", lit(L["CPV"]["omega2 O(3)"]), "CPV, final: omega2 at the O(3) fixed point")
    for N, w in ((3, "Three"), (4, "Four")):
        for k, x in (("ustar", "Ustar"), ("vstar", "Vstar"), ("omega2", "OmegaTwo"), ("nu", "Nu"), ("eta", "Eta")):
            macro("grpLitCPVN%s%s" % (w, x), lit(L["CPV"][N][k]), "CPV, final, N = %d: %s" % (N, k))
    macro("grpLitEpsNc", lit(L["eps"]["Nc"]), "six-loop epsilon expansion: N_c")
    macro("grpLitCBbound", "%.5f" % L["CB"]["omega2 O(3) bound"], "bootstrap: upper bound of omega2 at O(3)")
    macro("grpLitMCOmegaOthree", lit(L["MC"]["omega2 O(3)"]), "Monte Carlo: omega2 at O(3)")
    macro("grpLitMCOmegaTwo", lit(L["MC"][3]["omega2"]), "Monte Carlo: omega2 at the cubic fixed point, N = 3")
    macro("grpLitMCDnu", lit(L["MC"]["dnu"]), "Monte Carlo: nu_cubic - nu_O(3), N = 3")
    for k, x in (("omega1", "OmegaOne"), ("omega2", "OmegaTwo"), ("nu", "Nu"), ("eta", "Eta")):
        macro("grpLitMCNFour%s" % x, lit(L["MC"][4][k]), "Monte Carlo, N = 4: %s" % k)
    nc10 = res["nc"]["10"]
    macro("grpResPullEps", pull(L["eps"]["Nc"][0], L["eps"]["Nc"][1], nc10["value"], nc10["err"]),
          "(epsilon - ours) / combined error: N_c")
    o3 = O["3"]["10"]["omega2"]
    macro("grpResPullMCOmegaOthree", pull(o3["value"], o3["err"], *L["MC"]["omega2 O(3)"][:2]),
          "(ours - Monte Carlo) / combined error: omega2 at O(3)")
    macro("grpResPullMCOmegaTwo", pull(c10["omega2"]["value"], c10["omega2"]["err"], *L["MC"][3]["omega2"][:2]),
          "the same: omega2 at the cubic fixed point, N = 3")
    macro("grpResPullMCDnu", pull(D["10"]["nu"]["value"], D["10"]["nu"]["err"], *L["MC"]["dnu"][:2]),
          "the same: nu_cubic - nu_O(3)")
    c4 = C["4"]["10"]
    for k, x in (("nu", "Nu"), ("eta", "Eta"), ("omega2", "OmegaTwo")):
        macro("grpResPullMC%sNfour" % x, pull(c4[k]["value"], c4[k]["err"], *L["MC"][4][k][:2]),
              "the same: %s at the cubic fixed point, N = 4" % k)
    macro("grpResBoundSigma", "%.1f" % ((L["CB"]["omega2 O(3) bound"] - o3["value"]) / o3["err"]),
          "(bootstrap bound - ours) / our error: omega2 at O(3)")
    macro("grpResNcAbove", "%.1f" % min((3 - res["nc"][str(l)]["value"]) / res["nc"][str(l)]["err"] for l in RE.LS),
          "the smallest (3 - N_c)/error, six to ten loops")
    macro("grpResNcMC", "%.3f" % (3 - L["MC"]["omega2 O(3)"][0] / nc10["slope"]),
          "N_c from the Monte Carlo omega2 at N = 3 with our slope d omega2/dN")


def restable(res):
    """the body of Table tab:groupsres"""
    q = lambda r: num(r["value"], r["err"])
    rows = ["% groupsres.tex -- generated by groups/paper.py from groups/generated/cubic-resummation.json; do not "
            "edit.",
            "% Rows: loops; N_c, omega2 at the O(3) fixed point, omega2 and 10^4 (nu_cubic - nu_O(3)) at the cubic one "
            "(N = 3);",
            "% then the published values (resummation.LITERATURE)."]
    for l in RE.LS:
        L = str(l)
        d = res["diff"]["3"][L]["nu"]
        rows.append("%d & %s & %s & %s & %s \\\\" % (l, num(res["nc"][L]["value"], res["nc"][L]["err"]),
                                                     q(res["on"]["3"][L]["omega2"]), q(res["cubic"]["3"][L]["omega2"]),
                                                     num(1e4 * d["value"], 1e4 * d["err"])))
    T = RE.LITERATURE
    rows.append("\\hline")
    rows.append("CPV~\\cite{CarmonaPelissettoVicari2000} & %s & %s & %s & --- \\\\" % (
        litcell(T["CPV"]["Nc"]), litcell(T["CPV"]["omega2 O(3)"]), litcell(T["CPV"][3]["omega2"])))
    rows.append("$\\varepsilon$~\\cite{AdzhemyanEtAl2019} & %s & --- & --- & --- \\\\" % litcell(T["eps"]["Nc"]))
    rows.append("CB~\\cite{ChesterEtAl2021} & $<3$ & $<%.5f$ & --- & --- \\\\" % T["CB"]["omega2 O(3) bound"])
    mc = T["MC"]["dnu"]
    rows.append("MC~\\cite{Hasenbusch2023} & --- & %s & %s & %s \\\\" % (
        litcell(T["MC"]["omega2 O(3)"]), litcell(T["MC"][3]["omega2"]), num(1e4 * mc[0], 1e4 * mc[1])))
    return "\n".join(rows) + "\n"


def sci(x):
    """1.234e-15 -> '1.2\\times10^{-15}' (math mode; two digits)"""
    if x == 0:
        return "0"
    m, e = RL.fmt_sci(x, 2)
    return "%s\\times10^{%d}" % (m, e)


def cluster(path):
    """(classes failed, CPU core-hours, largest memory in GB) of the summary of the stored general sums"""
    failed, cpu, rss = 0, 0.0, 0.0
    with open(path) as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            f = line.rstrip("\n").split("\t")
            failed += int(f[3])
            cpu += float(f[5])
            rss = max(rss, float(f[7]))
    return failed, cpu / 3600, rss * 2 ** 20 / 1e9


def workstation(path):
    """{model: {order: seconds}} of weights-cost.tsv (the time of the threads of every order made on the workstation)"""
    out = {}
    with open(path) as fh:
        head = None
        for line in fh:
            if line.startswith("#"):
                continue
            f = line.rstrip("\n").split("\t")
            if head is None:
                head = f
                continue
            r = dict(zip(head, f))
            out.setdefault(r["model"], {})[r["order"]] = float(r["thread_s"])
    return out


def stored_orders(d):
    """the orders stored in d (results/checks/groups/orders/<model>/)"""
    return set(n.split(".")[0] for n in os.listdir(d) if n.endswith(".json.xz"))


def summary_cpu(path, orders=None):
    """{order: CPU seconds} of the summary.txt of a cluster run (the CPU column, the sixth), for the orders given
    (all if None; every one of them must be there)"""
    out = {}
    with open(path) as fh:
        for line in fh:
            f = line.rstrip("\n").split("\t")
            if line.startswith("#") or (orders is not None and f[0] not in orders):
                continue
            out[f[0]] = float(f[5])
    if orders is not None and set(out) != set(orders):
        raise SystemExit("paper.py: %s does not give the cost of every order of %s" % (path, sorted(orders)))
    return out


def sig2(x):
    """x to two significant digits, without an exponent"""
    if x >= 10:
        return "%d" % round(x, 1 - int(math.floor(math.log10(x))))
    return "%.1f" % x if x >= 1 else "%.*f" % (1 - int(math.floor(math.log10(x))), x)


def more_models(load, macro):
    """the macros of the O(n) x O(3) and U(n) x U(m) models and of the dilute Ising model"""
    o3s, o3c = load("onm3-sums.json"), load("onm3-coefficients.json")
    us = load("unum2-sums.json")
    uc = {m: load("unum%d-coefficients.json" % m) for m in (2, 3, 4, 6)}
    macro("grpOnmThreeClasses", thin(sum(e["classes"] for e in o3s["orders"].values())),
          "classes with O(n) x O(3) weights (%s)" % " ".join(o3s["orders"]))
    macro("grpUnumClasses", thin(sum(e["classes"] for e in us["orders"].values())),
          "classes with U(n) x U(m) weights (%s)" % " ".join(us["orders"]))
    macro("grpOnmThreeBetaDegree", o3c["degrees"]["bu"], "highest total degree of beta (O(n) x O(3))")
    macro("grpOnmThreeEtaDegree", min(o3c["degrees"]["ephi"], o3c["degrees"]["et"]), "of eta and eta_phi2 (O(n) x O(3))")
    macro("grpUnumBetaDegree", uc[2]["degrees"]["bu"], "highest total degree of beta (U(n) x U(m))")
    macro("grpUnumEtaDegree", min(uc[2]["degrees"]["ephi"], uc[2]["degrees"]["et"]), "of eta and eta_phi2 (U(n) x U(m))")
    macro("grpOnmThreeChecksFailed", failed(o3s), "classes failing an exact check (O(n) x O(3))")
    nf, hours, gb = cluster(os.path.join(ROOT, "results", "checks", "groups", "gsums", "UnxUm", "summary.txt"))
    macro("grpUnumFailed", nf, "classes of the stored general sums of U(n) x U(m) that failed")
    macro("grpUnumMaxGB", "%d" % round(gb), "the largest memory of one of its processes, GB")
    # the cost of the weights, per order, as recorded: the orders made on the workstation (weights-cost.tsv, the time
    # of the threads) and those made on the cluster (the summaries of the stored orders and general sums, CPU time).
    # The text: "the cost of the weights is dominated by the last order, the ten-loop four-point graphs, which took
    # ... CPU hours": b10 of every model more than half of all its orders
    checks = os.path.join(ROOT, "results", "checks", "groups")
    cost = workstation(os.path.join(checks, "weights-cost.tsv"))
    for name in ("onm", "onm3"):
        d = os.path.join(checks, "orders", name)
        cost[name].update(summary_cpu(os.path.join(d, "summary.txt"), stored_orders(d)))
    cost["unum"] = summary_cpu(os.path.join(checks, "gsums", "UnxUm", "summary.txt"))
    # the four-point orders from seven loops on, the rows of the table of the cost of the weights, are all CPU times
    # of the cluster: nine and ten loops of O(n) x O(m) from the summaries of the stored orders, the others from the
    # run that made them again there (timing/), U(n) x U(m) from its general sums
    table = ("b7", "b8", "b9", "b10")
    cluster_cost = {"unum": {o: cost["unum"][o] for o in table}}
    for name in ("cubic", "onm", "onm3"):
        c = summary_cpu(os.path.join(checks, "timing", "%s-summary.txt" % name))
        if name != "cubic":
            c.update(summary_cpu(os.path.join(checks, "orders", name, "summary.txt"), set(("b9", "b10"))))
        if set(c) != set(table):
            raise SystemExit("paper.py: the cluster times of %s are those of %s, not of %s" % (name, sorted(c), table))
        cluster_cost[name] = c
        cost[name].update(c)
    for name, P in (("cubic", "Cubic"), ("onm", "Onm"), ("onm3", "OnmThree"), ("unum", "Unum")):
        c = cost[name]
        if len(c) != 29 or not c["b10"] > sum(c.values()) / 2:
            raise SystemExit("paper.py: the recorded cost of the weights of %s (%d orders): b10 %.0f s of %.0f s, not "
                             "the larger part, as the text states" % (name, len(c), c.get("b10", 0), sum(c.values())))
        macro("grp%sTenCpuHours" % P, sig2(c["b10"] / 3600), "CPU hours of the weights of b10 (%s): %.0f s of the %.0f "
              "s of its 29 orders" % (name, c["b10"], sum(c.values())))
        # the four-point orders from seven loops on, the rows of the table of the cost of the weights
        for o, W in (("b7", "Seven"), ("b8", "Eight"), ("b9", "Nine")):
            macro("grp%s%sCpuHours" % (P, W), sig2(cluster_cost[name][o] / 3600), "CPU hours of the weights of %s "
                  "(%s): %.0f s" % (o, name, cluster_cost[name][o]))
    # the published series of U(n) x U(m)
    data = UN.load()
    rows = {m: UN.compare(data, uc[m], rg.load_model("unum%d" % m)) for m in (2, 3, 4, 6)}
    bpv = [r for m in rows for r in rows[m] if r[0] == "BPV03" and r[9] is not None and not r[11]]
    macro("grpBPVmaxpull", "%.1f" % max(abs(r[9]) for r in bpv if 3 <= r[4] <= 5),
          "BPV03: largest |pull| at three to five loops, n = m = 2, 3, 4, 6")
    six = [r[9] for r in rows[2] if r[0] == "BPV03" and r[4] == 6 and r[9] is not None]
    macro("grpBPVsixpull", "%.1f" % (sum(six) / len(six)), "BPV03: mean pull of the six-loop beta at n = m = 2")
    # the text: at six loops ours revise BPV03's "in the same direction as those of the cubic model, every coefficient
    # below theirs"
    if not six or any(x >= 0 for x in six):
        raise SystemExit("paper.py: the six-loop beta against BPV03 at n = m = 2 is not as the text states (every pull "
                         "negative): %d of %d pulls >= 0" % (sum(1 for x in six if x >= 0), len(six)))
    pv = [r for r in rows[2] if r[0] == "PV13"]
    macro("grpPVmaxpull", "%.1f" % max(abs(r[9]) for r in pv if r[9] is not None and not r[11]),
          "PV13: largest |pull| of eta and eta_phi2 of U(2) x U(2), the flagged entry left out")
    flag = [r for r in pv if r[11]]
    if len(flag) != 1:
        raise SystemExit("paper.py: %d flagged entries of PV13, not one" % len(flag))
    r = flag[0]
    macro("grpPVsignOurs", val(r[5], r[6]), "PV13's normalisation, [u v^4] of eta at N = 2: ours")
    macro("grpPVsignTheirs", "%+.9f" % r[7] if r[7] else "0", "the same as printed in PV13, Eq. (A1)")
    w = UN.identity_u2o4(uc[2], rg.load_model("unum2"), load("onm-coefficients.json"), rg.load_model("onm"))
    macro("grpUtwoOfourDev", sci(max(v[0] for v in w.values())), "U(2) x U(2) against O(4) x O(2): largest relative "
          "deviation of a coefficient (%d functions x orders)" % len(w))
    w = UN.identity_tables(o3c, "2", load("onm-coefficients.json"), "3")
    macro("grpOthreeOtwoDev", sci(max(v[0] for v in w.values())), "O(2) x O(3) against O(3) x O(2): largest relative "
          "deviation of an entry")
    pe = load("unum-pseudoeps.json")["models"]
    lit = {d["m"]: UN.cp_series(data, d["m"]) for d in pe.values()}
    dev = max(abs(t[0] - lit[d["m"]][k][0]) / (2 * lit[d["m"]][k][1]) for d in pe.values()
              for k, t in enumerate(d["tau"]) if k < len(lit[d["m"]]))
    nlit = min(len(x) for x in lit.values())
    macro("grpCPterms", WORDS[nlit].lower(), "CP04's terms of n^+(m, 3) (text)")
    macro("grpCPnew", WORDS[min(len(d["tau"]) for d in pe.values()) - nlit].lower(), "our terms beyond them (text)")
    macro("grpCPmaxdev", "%.1f" % dev, "CP04 against ours: largest deviation in units of their last digit")
    macro("grpCPorder", min(len(d["tau"]) for d in pe.values()) - 1, "the highest power of tau of our series")
    # the dilute Ising model: the cubic model at N = 0 against the MN model of PV00 at M = 1
    dil = [r for r in LIT.compare(load("cubic-coefficients.json"), "cubic", "PV00", LIT.load("pv-mn.tsv")) if r[3] == 0]
    macro("grpPVdilmaxpull", "%.1f" % max(abs(r[9]) for r in dil if 3 <= r[4] <= 5 and r[9] is not None),
          "PV00 (MN model, M = 1, N = 0): largest |pull| at three to five loops")
    six = [r[9] for r in dil if r[4] == 6 and r[0] in ("bu", "bv") and r[9] is not None]
    macro("grpPVdilsixpull", "%.1f" % (sum(six) / len(six)), "PV00: mean pull of the six-loop beta at N = 0")


def petable(load):
    """the body of Table tab:groupspe"""
    data = UN.load()
    pe = load("unum-pseudoeps.json")["models"]
    cols = sorted(pe.values(), key=lambda d: d["m"])
    lit = {d["m"]: data["series"]["CP04-pseudo-eps"]["m"][str(d["m"])]["tau"] for d in cols}
    rows = ["% groupspe.tex -- generated by groups/paper.py from groups/generated/unum-pseudoeps.json and "
            "results/checks/groups/unum-literature.json; do not edit.",
            "%% n^+(m, 3) = sum_k c_k tau^k of U(n) x U(m): rows k; at m = %s ours (with errors) and CP04's." %
            ", ".join(str(d["m"]) for d in cols)]
    for k in range(max(len(d["tau"]) for d in cols)):
        cells = []
        for d in cols:
            cells.append(num(*d["tau"][k]) if k < len(d["tau"]) else "---")
            t = lit[d["m"]]
            cells.append(litcell(("", "", t[k])) if k < len(t) else "---")
        mark = "$^\\dagger$" if all(k >= len(lit[d["m"]]) for d in cols) else ""
        rows.append("%d%s & %s \\\\" % (k, mark, " & ".join(cells)))
    return "\n".join(rows) + "\n"


# ------------------------------------------------------------------------------------------------- fixedpoints
FP_YLIM = (-1.1, 0.5)                        # the axis of rho in the panels of the families
FP_HEIGHT = 0.265                            # the height of every panel, in \textwidth
FP_AXH = FP_HEIGHT * 179.3                   # ... in mm at the paper's \textwidth (510 pt): the spacing of the labels
FP_LINE = 2.6                                # the spacing of the labels of a panel (mm)
FP_TICK = 1.2                                # their coloured tick starts this many mm right of the axis
FP_RMAX = 2.6                                # the radius of the disc of 100 % (pt)
FP_CROSS = 10.0                              # at or below this share (per cent) a cross, not a disc
FP_XSIZE = 1.5                               # the size of the cross (pt)
FP_PT = 25.4 / 72.27                         # a point in mm
# the colours of n (a path from cool to warm that skips the hues of the loop orders) and of the loop orders of the
# plane (from pink to indigo, L = 6 .. 10)
FP_PALETTE = {2: "133047", 3: "00667A", 4: "03999D", 5: "AA9E40", 6: "9D6132", 7: "6A3820", 8: "52281E"}
FP_ORDERS = {6: "F19DC2", 7: "D075C4", 8: "9F57CA", 9: "6441C2", 10: "26349E"}
FP_GREY, FP_GREYFILL = "gray!60", "gray!50"
FP_BOX = (-6.0, -1.5, 3.5, 8.5)              # the plane of panel f


FP_SAME = (("u2u2pv", "o4o2col"), ("u2u2ch", "o4o2ch"))   # the same fixed points of U(2) x U(2) = O(4) x O(2)
FP_NAMES = {"o2o2ch": "$O(2)\\times O(2)$", "o8o2ch": "$O(8)\\times O(2)$"}   # in the text
# the fixed points that the text discusses (Table tab:groupsfpnames): the series, the macro of its name (\fpname<X>,
# defined in main.tex), its model and the panel of Fig. fig:groupsfp that shows it
FP_NAMED = (("u6u2", "Usix", "$U(6)\\times U(2)$", "(e)"), ("u8u2", "Ueight", "$U(8)\\times U(2)$", "(e)"),
            ("o7o2ch", "Oseven", "$O(7)\\times O(2)$", "(a)"), ("o8o2ch", "Oeight", "$O(8)\\times O(2)$", "(a)"),
            ("o2o2ch", "Ctwo", "$O(2)\\times O(2)$", "(a)"), ("o3o2ch", "Cthree", "$O(3)\\times O(2)$", "(a)"),
            ("o2o2col", "Ntwo", "$O(2)\\times O(2)$", "(b)"), ("u2u2pv", "PV", "$U(2)\\times U(2)$", "(e)"))
FP_EDGE = 0.1        # rho below which a fixed point inside the summable region lies "close to its edge" (the text)


def fp_orders_words(Ls):
    """'ten', 'nine and ten': loop orders in words (text mode)"""
    xs = [WORDS[L].lower() for L in Ls]
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]


def fp_dodge(n):
    return 0.033 * (n - 5)


def fpcol(n):
    return "famN%d" % n


# the panels of the families: (key of fixedpoints.SERIES, label group, label (its lines), colour, inside the summable
# region (grey), error bars, dashed (the vbar < 0 side), published point (a key of fixedpoints.LITERATURE),
# horizontal shift).  O(3) x O(2) with vbar < 0 is also O(2) x O(3) (panel c, n = 2).  A fixed point that the text
# names (FP_NAMED) has its name, \fpname<X> of main.tex, in its label, and so has every other series that is the same
# fixed point (FP_SAME: the point of PV13 is also the one of O(4) x O(2) with vbar < 0); fp_figure checks it.
FP_PANELS = {
    "OOa": dict(lmax=10, series=[
        ("o2o2ch", 2, ["$n=2$ (\\fpnameCtwo)"], fpcol(2), False, True, False, ("PRV", 2), fp_dodge(2)),
        ("o3o2ch", 3, ["$n=3$ (\\fpnameCthree)"], fpcol(3), False, True, False, ("PRV", 3), fp_dodge(3)),
        ("o4o2ch", 4, ["$n=4$"], fpcol(4), False, False, False, None, fp_dodge(4)),
        ("o5o2ch", 5, ["$n=5$"], fpcol(5), False, False, False, None, fp_dodge(5)),
        ("o6o2ch", 6, ["$n=6$"], fpcol(6), False, False, False, None, fp_dodge(6)),
        ("o7o2ch", 7, ["$n=7$ (\\fpnameOseven)"], FP_GREY, True, True, False, None, 0.0),
        ("o8o2ch", 8, ["$n=8$ (\\fpnameOeight)"], FP_GREY, True, True, False, None, 0.0)]),
    "OOb": dict(lmax=10, series=[
        ("o2o2col", 2, ["$n=2$ (\\fpnameNtwo)"], fpcol(2), False, False, True, None, fp_dodge(2)),
        ("o3o2col", 3, ["$n=3$"], fpcol(3), False, False, True, None, fp_dodge(3)),
        ("o4o2col", 4, ["$n=4$ (\\fpnamePV)"], fpcol(4), False, False, True, None, fp_dodge(4)),
        ("o5o2col", 5, ["$n=5$"], fpcol(5), False, False, True, None, fp_dodge(5)),
        ("o6o2col", 6, ["$n=6$"], fpcol(6), False, False, True, None, fp_dodge(6)),
        ("o7o2col", 7, ["$n=7$"], fpcol(7), False, False, True, None, fp_dodge(7))]),
    "OOiii": dict(lmax=10, series=[
        ("o3o2col", 2, ["$n=2$"], fpcol(2), False, True, True, None, fp_dodge(2)),
        ("o3o3col", 3, ["$n=3$"], fpcol(3), False, False, True, None, fp_dodge(3)),
        ("o4o3col", 4, ["$n=4$"], fpcol(4), False, False, True, None, fp_dodge(4)),
        ("o5o3col", 5, ["$n=5$"], fpcol(5), False, False, True, None, fp_dodge(5)),
        ("o6o3col", 6, ["$n=6$"], fpcol(6), False, False, True, None, fp_dodge(6)),
        ("o8o3col", 8, ["$n=8$"], fpcol(8), False, False, True, None, fp_dodge(8)),
        ("o6o3ch", "6p", ["$n=6$, $\\bar v>0$"], fpcol(6), False, False, False, None, fp_dodge(6)),
        ("o8o3ch", "8p", ["$n=8$, $\\bar v>0$"], fpcol(8), False, False, False, None, fp_dodge(8))]),
    "UU": dict(lmax=10, series=[
        ("u2u2pv", "pv", ["$U(2)^2$, $\\bar v>0$", "(\\fpnamePV)"], fpcol(4), False, True, False, ("PV13", "mzm"),
         -0.05),
        ("u2u2ch", "ch", ["$U(2)^2$, $\\bar v<0$"], fpcol(4), False, False, True, None, 0.05),
        ("u4u2", "u4u2", ["$U(4)\\times U(2)$"], fpcol(6), False, False, False, None, 0.0),
        ("u3u3", "u3u3", ["$U(3)^2$, $\\bar v<0$"], fpcol(8), False, False, True, None, -0.1),
        ("u4u3", "u4u3", ["$U(4)\\times U(3)$"], fpcol(2), False, False, False, None, 0.1),
        ("u6u3", "u6u3", ["$U(6)\\times U(3)$"], fpcol(5), False, False, False, None, -0.1),
        ("u8u3", "u8u3", ["$U(8)\\times U(3)$"], FP_GREY, True, True, False, None, 0.0),
        ("u6u2", "u6u2", ["$U(6)\\times U(2)$ (\\fpnameUsix)"], FP_GREY, True, True, False, None, 0.0),
        ("u8u2", "u8u2", ["$U(8)\\times U(2)$ (\\fpnameUeight)"], FP_GREY, True, True, False, None, 0.0)]),
}


def fpnum(x):
    return ("%.5f" % x).rstrip("0").rstrip(".") if abs(x) < 1e4 else "%.6g" % x


def fp_macro(name, lines):
    return "\\newcommand*{\\%s}{%%\n%s\n}" % (name, "\n".join("  " + x for x in lines))


def fp_spread(items, sep, lo, hi):
    """the heights of the first lines of the labels, as close as possible to their anchors: items (anchor, lines),
    sorted by anchor; a label of k lines takes k slots of height sep from its first line down, so that a label stands
    at least as many slots above the one under it as it has lines; colliding labels are set at those distances,
    centred on their anchors (least squares), and the whole kept within [lo, hi]"""
    blocks = [[t] for t in items]

    def offs(b):
        o = [0.0]
        for t in b[1:]:
            o.append(o[-1] + t[1] * sep)
        return o

    def pos(b):
        o = offs(b)
        c = sum(t[0] - oi for t, oi in zip(b, o)) / len(b)
        return [c + oi for oi in o]
    changed = True
    while changed:
        changed = False
        for i in range(len(blocks) - 1):
            if pos(blocks[i])[-1] + blocks[i + 1][0][1] * sep > pos(blocks[i + 1])[0]:
                blocks[i:i + 2] = [blocks[i] + blocks[i + 1]]
                changed = True
                break
    out = [p for b in blocks for p in pos(b)]
    if not out:
        return out
    shift = max(0.0, lo - (out[0] - (items[0][1] - 1) * sep))
    out = [p + shift for p in out]
    over = max(0.0, out[-1] - hi)
    return [p - over for p in out]


def fp_family(res, FP, gen, fam):
    """the contents of the axis of a family: rho against the loop order, every series of FP_PANELS[fam] with its own
    label at the height of its last point (no leaders)"""
    spec = FP_PANELS[fam]
    y0, y1 = FP_YLIM
    lmax = spec["lmax"]
    xr = lmax + 0.45
    L = ["\\fill[gray, fill opacity=0.14] (axis cs:5.2,%s) rectangle (axis cs:%s,0);" % (fpnum(y0), fpnum(xr)),
         "\\draw[black, thin] (axis cs:5.2,0) -- (axis cs:%s,0);" % fpnum(xr),
         "\\draw[black, thin, densely dotted] (axis cs:5.2,-1) -- (axis cs:%s,-1);" % fpnum(xr)]
    groups, order, stars, lines, marks = {}, [], [], [], []
    nplot = 0
    for key, grp, label, c, robust, bars_on, dashed, star, dx in spec["series"]:
        s = res["series"][key]
        M = FP.Model(s["model"], s["n"], gen)
        pts = []
        for Lk in sorted(s["orders"], key=int):
            r = s["orders"][Lk]
            if r["selected"]:
                pts.append((int(Lk), r["rho"]["value"], r["rho"]["err"], True, 100 * r["share"]))
            elif "mean" in r:
                pts.append((int(Lk), r["mean"]["rho"], 0.0, False, 100 * r["share"]))
        if not pts:
            continue
        if robust != all(p[1] >= 0 for p in pts):        # grey: inside the summable region, at every order
            raise SystemExit("paper.py: panel %s, %s: grey is for the series inside the summable region" % (fam, key))
        nplot += 1
        width = "semithick" if bars_on and not robust else "thin"
        for a, b in zip(pts, pts[1:]):   # dotted (none selected) lighter than the solid and dashed ones
            style = ("densely dotted, very thin, opacity=0.5" if not b[3] else
                     ("dashed, " + width if dashed else "solid, " + width))
            lines.append("\\draw[%s, %s] (axis cs:%s,%s) -- (axis cs:%s,%s);" % (
                c, style, fpnum(a[0] + dx), fpnum(a[1]), fpnum(b[0] + dx), fpnum(b[1])))
        for i, (Lk, r, re, sel, frac) in enumerate(pts):
            if frac <= FP_CROSS:              # an evanescent point: a cross of fixed size
                marks.append("\\addplot[only marks, mark=x, mark size=%spt, %s, mark options={solid, line width="
                             "0.5pt}, forget plot] coordinates {(%s,%s)};" % (fpnum(FP_XSIZE), c, fpnum(Lk + dx),
                                                                             fpnum(r)))
                continue
            size = FP_RMAX * math.sqrt(frac / 100.0)
            fill = FP_GREYFILL if robust else c
            bars = sel and re > 0 and bars_on
            eb = (", error bars/.cd, y dir=both, y explicit, error bar style={thin, solid, %s, opacity=0.45}" % c) \
                if bars else ""
            co = ("(%s,%s) += (0,%s) -= (0,%s)" % (fpnum(Lk + dx), fpnum(r), fpnum(min(re, y1 - r)),
                                                   fpnum(min(re, r - y0))) if bars else
                  "(%s,%s)" % (fpnum(Lk + dx), fpnum(r)))
            marks.append("\\addplot[only marks, mark=*, mark size=%spt, %s, mark options={fill=%s, draw=white, "
                         "line width=0.2pt, solid}, forget plot%s] coordinates {%s};" % (fpnum(size), c, fill, eb, co))
            if sel and i == 0 and not bars and not robust:   # a selected first order without error bar: a thin ring
                marks.append("\\draw[%s, line width=0.3pt] (axis cs:%s,%s) circle (%spt);" % (
                    c, fpnum(Lk + dx), fpnum(r), fpnum(size + 0.55)))
        if star:
            tu, tv = FP.LITERATURE[star[0]][star[1]]
            stars.append((M.rho(tu[0], tv[0]), FP.rho_err(M, tu[0], tu[1], tv[0], tv[1]), c))
        if grp not in groups:
            groups[grp] = dict(label=label, colour=c, ends=[])
            order.append(grp)
        groups[grp]["ends"].append((pts[-1][0] + dx, pts[-1][1], c))
    L += lines + marks
    for i, (r, e, c) in enumerate(stars):   # the published points at the left edge, side by side
        L.append("\\addplot[only marks, mark=star, mark size=2.2pt, %s, thick, forget plot, error bars/.cd, "
                 "y dir=both, y explicit, error bar style={thin, %s}] coordinates {(%s,%s) +- (0,%s)};" % (
                     c, c, fpnum(5.4 + 0.18 * i), fpnum(r), fpnum(e)))
    if any(not groups[g]["label"] for g in order) or any(len(groups[g]["ends"]) > 1 for g in order) or \
            len(order) != nplot:
        raise SystemExit("paper.py: panel %s: a series without a label of its own" % fam)
    # the labels in the right margin: the first line at the height of the last point of the series, further lines
    # under it, stacked in the order of those heights and spread apart where they would collide
    labs = sorted(([groups[g]["ends"][0][1], groups[g]] for g in order), key=lambda t: t[0])
    sep = (y1 - y0) * FP_LINE / FP_AXH
    ys = fp_spread([(t[0], len(t[1]["label"])) for t in labs], sep, y0 + sep / 2, y1 - sep / 2)
    for (yend, g), y in zip(labs, ys):
        L.append("\\draw[%s, line width=1.2pt] ([xshift=%smm]axis cs:%s,%s) -- ([xshift=%smm]axis cs:%s,%s);" % (
            g["colour"], fpnum(FP_TICK), fpnum(xr), fpnum(y), fpnum(FP_TICK + 1.6), fpnum(xr), fpnum(y)))
        for i, text in enumerate(g["label"]):   # no margin at the sides: the box of a label is its ink
            L.append("\\node[anchor=west, font=\\tiny, inner xsep=0pt, inner ysep=0.5pt, text=black] at "
                     "([xshift=%smm]axis cs:%s,%s) {%s};" % (fpnum(FP_TICK + 1.75 + 0.5 * FP_PT), fpnum(xr),
                                                             fpnum(y - i * sep), text))
    return L


def fp_key():
    """the key of the whole figure, a strip across its top (the contents of a tikzpicture, in mm): the share as a
    cross or a disc, the lines, the error bar, the grey of the points inside the summable region"""
    L = ["\\node[anchor=west, font=\\tiny, inner sep=0pt] at (0,0) {share:};"]
    x = 11.0
    L.append("\\draw[black, line width=0.5pt] (%smm,-%spt) -- ++(%spt,%spt) (%smm,%spt) -- ++(%spt,-%spt);" % (
        fpnum(x), fpnum(FP_XSIZE), fpnum(2 * FP_XSIZE), fpnum(2 * FP_XSIZE), fpnum(x), fpnum(FP_XSIZE),
        fpnum(2 * FP_XSIZE), fpnum(2 * FP_XSIZE)))
    L.append("\\node[anchor=west, font=\\tiny, inner sep=0pt] at (%smm,0) {$\\le%d$\\%%};" % (fpnum(x + 1.6),
                                                                                        round(FP_CROSS)))
    x += 11.5
    for f in (25, 50, 100):
        L.append("\\fill[black] (%smm,0) circle (%spt);" % (fpnum(x), fpnum(FP_RMAX * math.sqrt(f / 100.0))))
        L.append("\\node[anchor=west, font=\\tiny, inner sep=0pt] at (%smm,0) {%d\\%%};" % (fpnum(x + 1.4), f))
        x += 8.5
    x += 3.0
    for style, what, w in (("solid, semithick", "selected", 11.0), ("densely dotted, very thin, opacity=0.5",
                                                                     "none selected", 16.0),
                           ("dashed, semithick", "$\\bar v<0$ side", 14.0)):
        L.append("\\draw[black, %s] (%smm,0) -- ++(5mm,0);" % (style, fpnum(x)))
        L.append("\\node[anchor=west, font=\\tiny, inner sep=0pt] at (%smm,0) {%s};" % (fpnum(x + 5.8), what))
        x += w + 6.5
    L.append("\\draw[black, thin, opacity=0.6] (%smm,-1.4mm) -- (%smm,1.4mm);" % (fpnum(x), fpnum(x)))
    L.append("\\fill[black] (%smm,0) circle (1.2pt);" % fpnum(x))
    L.append("\\node[anchor=west, font=\\tiny, inner sep=0pt] at (%smm,0) {selected, with its error};" % fpnum(x + 1.2))
    x += 29.0
    L.append("\\fill[%s, draw=%s] (%smm,0) circle (1.8pt);" % (FP_GREYFILL, FP_GREY, fpnum(x)))
    L.append("\\node[anchor=west, font=\\tiny, inner sep=0pt] at (%smm,0) {grey: inside the summable region};"
             % fpnum(x + 1.4))
    return L


def fp_clip(poly, a, b):
    """Sutherland-Hodgman: the polygon clipped to a u + b v >= 0"""
    out = []
    for i in range(len(poly)):
        P, Q = poly[i], poly[(i + 1) % len(poly)]
        fp, fq = a * P[0] + b * P[1], a * Q[0] + b * Q[1]
        if fp >= 0:
            out.append(P)
        if (fp >= 0) != (fq >= 0):
            t = fp / (fp - fq)
            out.append((P[0] + t * (Q[0] - P[0]), P[1] + t * (Q[1] - P[1])))
    return out


def fp_segment(a, b, box, extra=()):
    """the part of the line a u + b v = 0 inside box and in the half-planes extra"""
    u0, u1, v0, v1 = box
    du, dv = b, -a
    lo, hi = -1e9, 1e9
    for (c, lo_, hi_) in ((du, u0, u1), (dv, v0, v1)):
        if abs(c) < 1e-14:
            if not lo_ <= 0 <= hi_:
                return None
            continue
        t1, t2 = sorted((lo_ / c, hi_ / c))
        lo, hi = max(lo, t1), min(hi, t2)
    for (a2, b2) in extra:
        g = a2 * du + b2 * dv
        if abs(g) < 1e-14:
            continue
        if g > 0:
            lo = max(lo, 0.0)
        else:
            hi = min(hi, 0.0)
    if hi - lo < 1e-12:
        return None
    return (lo * du, lo * dv), (hi * du, hi * dv)


def fp_plane(res, FP, gen):
    """panel f: the plane of U(2) x U(2) around the point of Pelissetto and Vicari: the regions, every stable zero of
    the share by order (translucent; a lone one, at most three at an order, opaque, larger and outlined), the
    selected points (outlined, with their errors, joined by a thin line), the published one, and the inset of the
    shares by order at the top right"""
    s = res["series"][FP.PLANE]
    M = FP.Model(s["model"], s["n"], gen)
    (a1, b1), (a2, b2) = [(a / M.k, b / M.kv) for (a, b) in M.forms]
    u0, u1, v0, v1 = FP_BOX
    rect = [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]
    B = fp_clip(fp_clip(rect, a1, b1), a2, b2)
    X = fp_clip(rect, -(a1 + a2), -(b1 + b2))

    def path(pts):
        return " -- ".join("(axis cs:%s,%s)" % (fpnum(x), fpnum(y)) for x, y in pts) + " -- cycle"
    L = []
    if B:
        L.append("\\fill[gray, fill opacity=0.14, even odd rule] (axis cs:%s,%s) rectangle (axis cs:%s,%s) %s;"
                 % (fpnum(u0), fpnum(v0), fpnum(u1), fpnum(v1), path(B)))
    else:
        L.append("\\fill[gray, fill opacity=0.14] (axis cs:%s,%s) rectangle (axis cs:%s,%s);"
                 % (fpnum(u0), fpnum(v0), fpnum(u1), fpnum(v1)))
    if len(X) >= 3:
        L.append("\\fill[gray, fill opacity=0.22] %s;" % path(X))
    for (a, b), other in (((a1, b1), (a2, b2)), ((a2, b2), (a1, b1))):
        sg = fp_segment(a, b, FP_BOX, [other])
        if sg:
            L.append("\\draw[black, thin] (axis cs:%s,%s) -- (axis cs:%s,%s);" % (
                fpnum(sg[0][0]), fpnum(sg[0][1]), fpnum(sg[1][0]), fpnum(sg[1][1])))
    sg = fp_segment(a1 + a2, b1 + b2, FP_BOX)
    if sg:
        L.append("\\draw[black, thin, densely dotted] (axis cs:%s,%s) -- (axis cs:%s,%s);" % (
            fpnum(sg[0][0]), fpnum(sg[0][1]), fpnum(sg[1][0]), fpnum(sg[1][1])))
    for Lk in sorted(s["orders"], key=int):
        z = s["orders"][Lk]["zeros"]
        if z:
            lone = len(z) <= 3
            L.append("\\addplot[only marks, mark=*, mark size=%spt, ordL%s, mark options={%s}, forget plot] "
                     "coordinates {%s};" % ("1.2" if lone else "0.75", Lk,
                                            "draw=black!70, line width=0.25pt" if lone else
                                            "draw=none, fill opacity=0.5",
                                            " ".join("(%s,%s)" % (fpnum(w[2]), fpnum(w[3])) for w in z)))
    sel = [(int(Lk), s["orders"][Lk]) for Lk in sorted(s["orders"], key=int) if s["orders"][Lk]["selected"]]
    # back to front: the zeros (main layer: pgfplots draws the marks and the error bars of a layer after its paths);
    # the line joining the selected points and their error bars (axis descriptions); their circles, then the published
    # point with its error bars (axis foreground)
    if len(sel) > 1:
        L.append("\\addplot[black!60, thin, forget plot, on layer=axis descriptions] coordinates {%s};" % " ".join(
            "(%s,%s)" % (fpnum(r["ustar"]["value"]), fpnum(r["vstar"]["value"])) for _, r in sel))
    for Lk, r in sel:
        L.append("\\addplot[draw=none, mark=none, forget plot, on layer=axis descriptions, error bars/.cd, x dir=both, "
                 "x explicit, y dir=both, y explicit, error bar style={semithick, ordL%d}, error mark=none] "
                 "coordinates {(%s,%s) +- (%s,%s)};" % (Lk, fpnum(r["ustar"]["value"]), fpnum(r["vstar"]["value"]),
                                                        fpnum(r["ustar"]["err"]), fpnum(r["vstar"]["err"])))
    for Lk, r in sel:
        L.append("\\addplot[only marks, mark=*, mark size=1.3pt, ordL%d, mark options={draw=black!80, line width=0.3pt}"
                 ", forget plot, on layer=axis foreground, mark layer=like plot] coordinates {(%s,%s)};" % (
                     Lk, fpnum(r["ustar"]["value"]), fpnum(r["vstar"]["value"])))
    (su, eu), (sv, ev) = [x[:2] for x in FP.LITERATURE[s["published"][0]][s["published"][1]]]
    L.append("\\addplot[only marks, mark=star, mark size=2.8pt, black, thick, forget plot, on layer=axis foreground, "
             "mark layer=like plot, error bars/.cd, x dir=both, x explicit, y dir=both, y explicit, error bar style="
             "{thin}] coordinates {(%s,%s) +- (%s,%s)};" % (fpnum(su), fpnum(sv), fpnum(eu), fpnum(ev)))
    cx = sum(r["ustar"]["value"] for _, r in sel) / len(sel)
    cy = sum(r["vstar"]["value"] for _, r in sel) / len(sel)
    fr = [(int(Lk), s["orders"][Lk]["share"]) for Lk in sorted(s["orders"], key=int)]
    pitch, bw, gh = 2.7, 2.0, 6.0
    w = len(fr) * pitch
    ox, oy = -(w + 3.0), -(gh + 10.5)          # the inset at the top right corner of the axis (mm from it)

    def at(dx, dy):
        return "([xshift=%smm, yshift=%smm]rel axis cs:1,1)" % (fpnum(ox + dx), fpnum(oy + dy))
    L.append("\\draw[gray, very thin] (axis cs:%s,%s) -- %s;" % (fpnum(cx), fpnum(cy), at(-2.4, gh / 2)))
    L.append("\\fill[white, fill opacity=0.9] %s rectangle %s;" % (at(-2.4, -3.3), at(w + 2.4, gh + 7.0)))
    L.append("\\draw[gray!60, very thin] %s rectangle %s;" % (at(0, 0), at(w, gh)))
    for i, (Lk, f) in enumerate(fr):
        x0 = i * pitch + (pitch - bw) / 2
        if f > 0:
            L.append("\\fill[ordL%d] %s rectangle %s;" % (Lk, at(x0, 0), at(x0 + bw, gh * f)))
        L.append("\\fill[ordL%d] %s rectangle %s;" % (Lk, at(x0, -0.9), at(x0 + bw, -0.45)))
        L.append("\\node[anchor=north, font=\\tiny, inner sep=0.3pt] at %s {%d};" % (at(x0 + bw / 2, -1.0), Lk))
    L.append("\\node[anchor=south, font=\\tiny, inner sep=0.3pt, align=center] at %s {share of the\\\\ $(b,\\alpha)$ "
             "grid [\\%%],\\\\ by loop order};" % at(w / 2, gh))
    return L


def fp_nplus(res, FP):
    """panel d: n^+(2, 3) by the order K of the pseudo-epsilon series (Calabrese and Parruccini's recipe, K = 5 .. 9)
    with their errors, the band of the final value with its total error, their published value as a star; the range
    set by the error bars from K = 6 on, the band and the centres of K = 5 and of the star, the longer bars cut at
    the frame with an arrow; returns (axis options, contents)"""
    n = res["nplus"]
    lit = FP.LITERATURE["CP04"]["nplus2"]
    pts = sorted((int(K), e[0], e[1]) for K, e in n["orders"].items() if e and int(K) >= 5)   # from CP04's order
    lo = min([v - e for K, v, e in pts if K >= 6] + [v for K, v, e in pts if K < 6] + [n["value"] - n["err"], lit[0]])
    hi = max([v + e for K, v, e in pts if K >= 6] + [v for K, v, e in pts if K < 6] + [n["value"] + n["err"], lit[0]])
    step = 0.01
    lo, hi = math.floor(lo / step - 0.3) * step + step / 2, math.ceil(hi / step + 0.3) * step - step / 2
    ticks = [round(t * step, 2) for t in range(int(math.ceil(lo / step)), int(math.floor(hi / step)) + 1)]
    K0, K1 = pts[0][0] - 0.5, pts[-1][0] + 0.5
    L = ["\\fill[gray, fill opacity=0.2] (axis cs:%s,%s) rectangle (axis cs:%s,%s);" % (
             fpnum(K0), fpnum(n["value"] - n["err"]), fpnum(K1), fpnum(n["value"] + n["err"])),
         "\\draw[black, thin] (axis cs:%s,%s) -- (axis cs:%s,%s);" % (fpnum(K0), fpnum(n["value"]), fpnum(K1),
                                                                     fpnum(n["value"]))]
    cut = "black, thin, -stealth, shorten >=0.15pt"

    def bar(x, v, e, mark):
        if v - e >= lo and v + e <= hi:
            L.append("\\addplot[only marks, %s, black, forget plot, error bars/.cd, y dir=both, y explicit, "
                     "error bar style={thin}] coordinates {(%s,%s) +- (0,%s)};" % (mark, fpnum(x), fpnum(v), fpnum(e)))
            return
        for end, edge, out in ((v + e, hi, v + e > hi), (v - e, lo, v - e < lo)):
            L.append("\\draw[%s] (axis cs:%s,%s) -- (axis cs:%s,%s);" % (
                cut if out else "black, thin", fpnum(x), fpnum(v), fpnum(x), fpnum(edge if out else end)))
        L.append("\\addplot[only marks, %s, black, forget plot] coordinates {(%s,%s)};" % (mark, fpnum(x), fpnum(v)))
    for K, v, e in pts:
        bar(K, v, e, "mark=*, mark size=1.4pt")
    bar(5.32, lit[0], lit[1], "mark=star, mark size=2.2pt, thick")
    return "ymin=%s, ymax=%s, ytick={%s}" % (fpnum(lo), fpnum(hi), ",".join("%.2f" % t for t in ticks)), L


def fp_figure(res, FP, gen):
    labels = {s[0]: " ".join(s[2]) for spec in FP_PANELS.values() for s in spec["series"]}
    for key, name, model, panel in FP_NAMED:
        same = [key] + [b if a == key else a for a, b in FP_SAME if key in (a, b)]
        named = [k for k, lab in labels.items() if "\\fpname%s" % name in lab]
        if sorted(named) != sorted(same):
            raise SystemExit("paper.py: the name \\fpname%s is in the labels of %s, the fixed point is %s" % (
                name, ", ".join(sorted(named)) or "none", ", ".join(sorted(same))))
    out = ["% groupsfpfig.tex -- generated by groups/paper.py from groups/generated/fixedpoints.json (make -C groups); "
           "do not edit.",
           "% The body of Fig. fig:groupsfp (sections/groupsfp.tex): colours, styles, the key and one macro per panel."]
    out += ["\\definecolor{famN%d}{HTML}{%s}" % (n, h) for n, h in sorted(FP_PALETTE.items())]
    out += ["\\definecolor{ordL%d}{HTML}{%s}" % (n, h) for n, h in sorted(FP_ORDERS.items())]
    h = "%s\\textwidth" % fpnum(FP_HEIGHT)
    out.append("\\pgfplotsset{fp/.style={scale only axis, grid=major, grid style={gray!25}, tick label style={font="
               "\\tiny}, label style={font=\\scriptsize}, title style={font=\\scriptsize, yshift=-1.2ex}, xlabel "
               "style={yshift=1.2ex}, ylabel style={inner ysep=0pt, yshift=-1.2ex, yshift=.3333em}, scaled "
               "ticks=false, "
               "xticklabel style={/pgf/number format/fixed}, yticklabel style={/pgf/number format/fixed}, every axis "
               "plot/.append style={thin}},")
    out.append("  fpfam/.style={fp, height=%s, clip=false, xmin=5.2, xtick={6,7,8,9,10}, xlabel={loop order $L$}, "
               "ylabel={$\\rho=q_{\\min}/q_{\\max}$}, ytick={-1,-0.5,0,0.5}, ymin=%s, ymax=%s}," % (
                   h, fpnum(FP_YLIM[0]), fpnum(FP_YLIM[1])))
    out.append("  fpinner/.style={ylabel={}, yticklabels={}, yticklabel style={overlay}},")
    for fam, spec in FP_PANELS.items():
        out.append("  fp%s/.style={xmax=%s}," % (fam, fpnum(spec["lmax"] + 0.45)))
    out.append("  fpplane/.style={fp, height=%s, xlabel={$\\bar u$}, ylabel={$\\bar v$}, xmin=%s, xmax=%s, ymin=%s, "
               "ymax=%s, xtick={-6,-5,-4,-3,-2}, ytick={4,6,8}, set layers}," % (
                   (h,) + tuple(fpnum(x) for x in FP_BOX)))
    nopts, nbody = fp_nplus(res, FP)
    out.append("  fpnplus/.style={fp, height=%s, xmin=4.5, xmax=9.5, xtick={5,6,7,8,9}, xlabel={order $K$ in $\\tau$}, "
               "ylabel={$n^+(2,3)$}, yticklabel style={/pgf/number format/precision=2}, %s}}" % (h, nopts))
    out.append(fp_macro("fpKey", fp_key()))
    for fam in FP_PANELS:
        out.append(fp_macro("fp%s" % fam, fp_family(res, FP, gen, fam)))
    out.append(fp_macro("fpNplus", nbody))
    out.append(fp_macro("fpPlane", fp_plane(res, FP, gen)))
    return "\n".join(out) + "\n"


def fp_words_fine(xs):
    """as fp_words, a share below 1 per cent with one decimal (one pair of 625 is 0.2, not 0)"""
    xs = ["%.1f" % x if x < 1 else "%d" % round(x) for x in xs]
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]


def fp_words(xs):
    """'76, 56, 28, 16 and 1'"""
    xs = ["%d" % round(x) for x in xs]
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]


def fp_macros(res):
    S = res["series"]
    M = ["% groupsfp.tex -- generated by groups/paper.py from groups/generated/fixedpoints.json (make -C groups); do "
         "not edit.",
         "% The resummation of the models with two couplings other than the cubic one (groups/fixedpoints.py)."]

    def macro(name, value, comment):
        M.append("\\newcommand*{\\%s}{%s}%% %s" % (name, value, comment))
    q = lambda r: val(r["value"], r["err"])
    for key, P in (("u6u2", "Usix"), ("u8u2", "Ueight"), ("o7o2ch", "Oseven"), ("o8o2ch", "Oeight")):
        s = S[key]
        L = max(s["orders"], key=int)
        r = s["orders"][L]
        for k, X in (("ustar", "Ustar"), ("vstar", "Vstar"), ("omega1", "OmegaOne"), ("omega2", "OmegaTwo"),
                     ("eta", "Eta"), ("nu", "Nu"), ("rho", "Rho")):
            macro("grpFp%s%s" % (P, X), q(r[k]), "%s, %s loops: %s" % (key, L, k))
    macro("grpFpRobustShare", "%d" % math.floor(min(100 * r["share"] for key in ("u6u2", "u8u2", "o7o2ch", "o8o2ch")
                                                   for r in S[key]["orders"].values())),
          "the smallest share of the fixed points inside the summable region, per cent, rounded down (text mode)")
    # the text: the four lie "well inside" the summable region; "a fifth, of U(8) x U(3), lies close to its edge and is
    # selected only at ... loops; it is shown without discussion": rho of the four >= FP_EDGE at every selected order,
    # that of the fifth in [0, FP_EDGE) at every order where it is selected
    o = S["u8u3"]["orders"]
    sel = [int(L) for L in sorted(o, key=int) if o[L]["selected"]]
    four = [r["rho"]["value"] for key in ("u6u2", "u8u2", "o7o2ch", "o8o2ch") for r in S[key]["orders"].values()
            if r["selected"]]
    if not sel or any(not 0 <= o[str(L)]["rho"]["value"] < FP_EDGE for L in sel) or min(four) < FP_EDGE:
        raise SystemExit("paper.py: U(8) x U(3) is not close to the edge of the summable region, or the four not well "
                         "inside it, as the text states (rho %s; the four at least %.3f)" % (
                             [o[str(L)]["rho"]["value"] for L in sel], min(four)))
    macro("grpFpUeightThreeSelected", fp_orders_words(sel),
          "U(8) x U(3), close to the edge of the summable region: the orders at which it is selected (text mode)")
    pv = S["u2u2pv"]["orders"]
    macro("grpFpPVUstarSix", q(pv["6"]["ustar"]), "U(2) x U(2), the point of PV13 selected at six loops: ubar*")
    macro("grpFpPVVstarSix", q(pv["6"]["vstar"]), "the same: vbar*")
    macro("grpFpPVShares", fp_words([100 * pv[L]["share"] for L in sorted(pv, key=int)]),
          "its shares at six to ten loops, per cent (text mode)")
    last = max(int(L) for L in pv if pv[L]["selected"])
    macro("grpFpPVLastSelected", WORDS[last].lower(), "the highest order at which it is selected (text mode)")
    later = [WORDS[int(L)].lower() for L in sorted(pv, key=int) if int(L) > last]
    macro("grpFpPVUnselected", later[0] if len(later) == 1 else ", ".join(later[:-1]) + " and " + later[-1],
          "the orders above it, at which none is selected (text mode)")
    c10 = pv["10"]["count"]
    macro("grpFpPVTenPairs", WORDS[c10].lower() if c10 < len(WORDS) else "%d" % c10,
          "the pairs of its share at ten loops, a word (text mode)")
    macro("grpFpPVTenZeros", "none at ten loops" if c10 == 0 else "at ten loops %s, opaque, larger and outlined" % (
        "a single one" if c10 == 1 else WORDS[c10].lower() if c10 <= 3 else "%d" % c10),
          "the zeros of the plane at ten loops, for the caption (text mode)")
    for key, C in (("o2o2ch", "OtwoCh"), ("o3o2ch", "OthreeCh"), ("o2o2col", "OtwoCol")):
        o = S[key]["orders"]
        macro("grpFp%sShareSix" % C, "%d" % round(100 * o["6"]["share"]), "%s: share at six loops (text mode)" % key)
        macro("grpFp%sShareTen" % C, "%d" % round(100 * o["10"]["share"]), "%s: share at ten loops (text mode)" % key)
    o = S["o2o2col"]["orders"]
    macro("grpFpOtwoColShares", fp_words([100 * o[L]["share"] for L in sorted(o, key=int)]),
          "O(2) x O(2), vbar < 0: shares at six to ten loops (text mode)")
    n = res["nplus"]
    macro("grpFpNplus", val(n["value"], n["err"]), "n^+(2, 3), total error (recipe and statistical in quadrature)")
    macro("grpFpNplusStat", "%.3f" % n["err_stat"], "its statistical error")
    first = min(int(K) for K in n["orders"] if all(
        abs(n["orders"][k][0] - n["value"]) <= n["err"] for k in n["orders"] if int(k) >= int(K)))
    macro("grpFpNplusFrom", "%d" % first,
          "the lowest order K from which every estimate lies within the total error of the final one")
    c = res["controls"]
    p10 = lambda x: "10^{%d}" % math.ceil(math.log10(max(x, 1e-300)))
    macro("grpFpAxisDev", p10(max(r["dev"] for a in c["axis"].values() for r in a["orders"].values())),
          "vbar = 0 against the stored O(N) fixed points: largest deviation")
    macro("grpFpUtwoOfourDev", p10(max(c["u2o4"]["dev"], c["u2o4"]["dA"])),
          "U(2) x U(2) against O(4) x O(2): largest relative deviation of the resummed beta functions")
    macro("grpFpCubicDev", p10(c["cubic"]["dev"]), "the engine at the stored cubic point: largest deviation")
    macro("grpFpPairs", "%d" % res["method"]["pairs"], "the pairs (b, alpha) of the share")
    m = res["method"]
    tests = [(r["tests"], r["count"]) for key in m["tests"] for r in S[key]["orders"].values()]
    macro("grpFpScan", "%d" % m["scan"], "the scan of the share for brackets of the zeros: cells per side")
    macro("grpFpScanFine", "%d" % max(m["scan_tests"]), "the finest scan of the test of convergence in the starts")
    macro("grpFpStartsDev", "%d" % max(abs(c - n) for t, n in tests for c in t["k"].values()),
          "the largest change of a share, in pairs, with the finer scans (the series and orders of the tests)")
    dk = max(abs(c - n) for t, n in tests for c in t["k"].values())
    dw = max(abs(t["window15"]["count"] - n) for t, n in tests)
    macro("grpFpWindowDev", "%d" % dw, "the largest change of a share, in pairs, with the window enlarged by half")
    fine = "$%d\\times%d$" % (max(m["scan_tests"]), max(m["scan_tests"]))
    macro("grpFpTestsClause", ("the shares do not change when the grid is refined to %s, nor when the window is "
                               "enlarged by half" % fine) if dk == dw == 0 else
          ("the shares change by at most %d of the pairs when the grid is refined to %s, and not at all when the "
           "window is enlarged by half" % (dk, fine)) if dw == 0 else
          ("the shares do not change when the grid is refined to %s, and change by at most %d of the pairs when the "
           "window is enlarged by half" % (fine, dw)) if dk == 0 else
          ("the shares change by at most %d of the pairs when the grid is refined to %s, and by at most %d when the "
           "window is enlarged by half" % (dk, fine, dw)),
          "the tests of the share, in words (text mode)")
    macro("grpFpTestsSeries", WORDS[len(m["tests"])].lower(), "the series of the tests, a word (text mode)")
    g = res["grid25"]
    gp = g["series"]["u2u2pv"]
    macro("grpFpGridPairs", "%d" % g["pairs"], "the pairs of the half-integer grid of the control")
    macro("grpFpGridPVShares", fp_words_fine([100 * gp[L]["share"] for L in sorted(gp, key=int)]),
          "the shares of the point of PV13 on the half-integer grid, six to ten loops, per cent (text mode)")
    others = [k for k in g["series"] if k != "u2u2pv"]
    gdev = max(abs(100 * r["share"] - 100 * r["share169"]) for k in others for r in g["series"][k].values())
    macro("grpFpGridDev", "%d" % math.ceil(gdev - 1e-9),
          "the other series of the control: the largest difference of the shares on the two grids, per cent points, "
          "rounded up (text mode)")
    macro("grpFpGridOthers", "the chiral points of " + " and ".join(FP_NAMES[k] for k in others),
          "the other series of the control (text mode)")
    ap = res["apart"]
    macro("grpFpApartPairs", "%d" % sum(len(r["pairs_in_two"]) for rows in ap.values() for r in rows.values()),
          "the pairs with stable zeros in two separate groups of a window, every series and order")
    same = max(abs(S[a]["orders"][L]["count"] - S[b]["orders"][L]["count"]) for a, b in FP_SAME
               for L in S[b]["orders"] if L in S[a]["orders"])
    # the text says that the two counts of PV13's point are equal at every order
    assert all(S["u2u2pv"]["orders"][L]["count"] == S["o4o2col"]["orders"][L]["count"]
               for L in S["o4o2col"]["orders"] if L in S["u2u2pv"]["orders"]), "PV13's point: the two counts differ"
    macro("grpFpSameModelDev", WORDS[same].lower() if same < len(WORDS) else "%d" % same,
          "U(2) x U(2) and O(4) x O(2): the largest difference of the shares of the same fixed point, in pairs, a word "
          "(text mode)")
    lit = res["method"]["literature"]
    macro("grpLitPVMzmU", lit["PV13"]["mzm"][0][2], "PV13, six loops, MZM: ubar*")
    macro("grpLitPVMzmV", lit["PV13"]["mzm"][1][2], "PV13, six loops, MZM: vbar*")
    macro("grpLitPVMsU", lit["PV13"]["ms"][0][2], "PV13, five loops, MS-bar: u*")
    macro("grpLitPVMsV", lit["PV13"]["ms"][1][2], "PV13, five loops, MS-bar: v*")
    for nn, w in (("2", "Two"), ("3", "Three")):
        macro("grpLitPRV%sU" % w, lit["PRV"][nn][0][2], "PRV, n = %s: ubar*" % nn)
        macro("grpLitPRV%sV" % w, lit["PRV"][nn][1][2], "PRV, n = %s: vbar*" % nn)
    macro("grpLitCPNplus", lit["CP04"]["nplus2"][2], "CP04: n^+(2, 3) from their tau^5 series")
    return "\n".join(M) + "\n"


def fp_orders(Ls):
    """'6--10', '6--8', '6, 7 and 9': the loop orders Ls (ascending integers) in words"""
    runs = []
    for L in Ls:
        if runs and L == runs[-1][1] + 1:
            runs[-1][1] = L
        else:
            runs.append([L, L])
    xs = ["%d" % a if a == b else ("%d, %d" % (a, b) if b == a + 1 else "%d--%d" % (a, b)) for a, b in runs]
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]


def fp_table(res):
    """the body of Table tab:groupsfpnames: per fixed point that the text discusses (FP_NAMED) its name, its model, the
    signs of ubar* and vbar* and rho (two decimals) at the highest order at which it is selected, the panel of the
    figure, the orders at which it is selected and its shares from six to ten loops (one number when it is the same at
    every order)"""
    out = ["% groupsfptab.tex -- generated by groups/paper.py from groups/generated/fixedpoints.json (make -C groups); "
           "do not edit.",
           "% Rows of Table tab:groupsfpnames: name & model & signs of (ubar*, vbar*) & rho & panel & selected at L & "
           "shares [%], L = 6-10."]
    for key, name, model, panel in FP_NAMED:
        o = res["series"][key]["orders"]
        Ls = sorted(o, key=int)
        sel = [L for L in Ls if o[L]["selected"]]
        if not sel:
            raise SystemExit("paper.py: %s, which the text discusses, is selected at no order" % key)
        r = o[sel[-1]]
        sg = lambda x: "+" if x > 0 else "-"
        shares = ["%d" % round(100 * o[L]["share"]) for L in Ls]
        out.append("\\fpname%s & %s & $(%s,%s)$ & $%s$ & %s & %s & %s \\\\" % (
            name, model, sg(r["ustar"]["value"]), sg(r["vstar"]["value"]), "%.2f" % r["rho"]["value"],
            panel, fp_orders([int(L) for L in sel]), shares[0] if len(set(shares)) == 1 else ", ".join(shares)))
    return "\n".join(out) + "\n"


def fixedpoints_main(argv):
    gen, tex, fig = os.path.join(HERE, "generated"), os.path.join(ROOT, "papers", "ten-loop", "generated",
                                                                  "groupsfp.tex"), None
    table = None
    it = iter(argv)
    for a in it:
        if a == "--generated":
            gen = next(it)
        elif a == "--tex":
            tex = next(it)
        elif a == "--figure":
            fig = next(it)
        elif a == "--table":
            table = next(it)
        else:
            print(__doc__)
            return 2
    fig = fig or os.path.join(os.path.dirname(tex), "groupsfpfig.tex")
    table = table or os.path.join(os.path.dirname(tex), "groupsfptab.tex")
    import fixedpoints as FP
    res = json.load(open(os.path.join(gen, "fixedpoints.json")))
    RL.write_if_changed(tex, fp_macros(res))
    RL.write_if_changed(fig, fp_figure(res, FP, gen))
    RL.write_if_changed(table, fp_table(res))
    return 0


def main(argv):
    if argv and argv[0] == "fixedpoints":
        return fixedpoints_main(argv[1:])
    gen, tex = os.path.join(HERE, "generated"), os.path.join(ROOT, "papers", "ten-loop", "generated", "groups.tex")
    table = rtable = petab = None
    it = iter(argv)
    for a in it:
        if a == "--generated":
            gen = next(it)
        elif a == "--tex":
            tex = next(it)
        elif a == "--table":
            table = next(it)
        elif a == "--restable":
            rtable = next(it)
        elif a == "--petable":
            petab = next(it)
        else:
            print(__doc__)
            return 2
    table = table or os.path.join(os.path.dirname(tex), "groupsnc.tex")
    rtable = rtable or os.path.join(os.path.dirname(tex), "groupsres.tex")
    petab = petab or os.path.join(os.path.dirname(tex), "groupspe.tex")
    load = lambda name: json.load(open(os.path.join(gen, name)))
    cs, cc = load("cubic-sums.json"), load("cubic-coefficients.json")
    os_, oc = load("onm-sums.json"), load("onm-coefficients.json")
    M = []

    def macro(name, value, comment):
        M.append("\\newcommand*{\\%s}{%s}%% %s" % (name, value, comment))
    macro("grpCubicClasses", thin(sum(e["classes"] for e in cs["orders"].values())),
          "classes with cubic weights (%s)" % " ".join(cs["orders"]))
    macro("grpOnmClasses", thin(sum(e["classes"] for e in os_["orders"].values())),
          "classes with O(n) x O(2) weights (%s)" % " ".join(os_["orders"]))
    # the text gives one number of classes for both models
    assert sum(e["classes"] for e in cs["orders"].values()) == sum(e["classes"] for e in os_["orders"].values()), \
        "the cubic and O(n) x O(2) models do not have the same number of classes"
    macro("grpCubicBetaDegree", cc["degrees"]["bu"], "highest total degree of beta_ubar, beta_vbar (cubic)")
    macro("grpCubicEtaDegree", min(cc["degrees"]["ephi"], cc["degrees"]["et"]), "of eta and eta_phi2 (cubic)")
    macro("grpOnmBetaDegree", oc["degrees"]["bu"], "highest total degree of beta (O(n) x O(2))")
    macro("grpOnmEtaDegree", min(oc["degrees"]["ephi"], oc["degrees"]["et"]), "of eta and eta_phi2 (O(n) x O(2))")
    macro("grpCubicNewBeta", new_mixed(cc, "bu", PHI4TOOLS_DEGREE["bu"]) + new_mixed(cc, "bv", PHI4TOOLS_DEGREE["bv"]),
          "new coefficients of beta_ubar and beta_vbar, neither O(N) nor Ising (degree > %d)" % PHI4TOOLS_DEGREE["bu"])
    macro("grpCubicNewEta", new_mixed(cc, "ephi", PHI4TOOLS_DEGREE["ephi"]) + new_mixed(cc, "et", PHI4TOOLS_DEGREE["et"]),
          "new coefficients of eta and eta_phi2, neither O(N) nor Ising (degree > 8)")
    macro("grpCubicChecksFailed", failed(cs), "classes failing an exact check (cubic)")
    macro("grpOnmChecksFailed", failed(os_), "classes failing an exact check (O(n) x O(2))")
    # Comparisons with the literature
    S, R = {}, {}
    for group, res in (("cubic", cc), ("onm", oc)):
        for name, fn in LIT.SOURCES[group]:
            R[name] = LIT.compare(res, group, name, LIT.load(fn))
            S[name] = LIT.summary(R[name])

    def maxpull(s, lo, hi, tabs):
        return max(v["max_pull"] for (t, l), v in s.items() if lo <= l <= hi and t in tabs and not v["exact"])

    def meanpull(s, l, tabs):
        xs = [(v["mean_pull"], v["n"]) for (t, ll), v in s.items() if ll == l and t in tabs and not v["exact"]]
        return sum(a * n for a, n in xs) / sum(n for a, n in xs)
    beta = ("bu", "bv")
    macro("grpCPVmaxpull", "%.1f" % maxpull(S["CPV"], 3, 5, ("bu", "bv", "ephi", "et")),
          "CPV: largest |pull| at three to five loops, N = 0-4")
    macro("grpCPVsixpull", "%.1f" % meanpull(S["CPV"], 6, beta), "CPV: mean pull of beta at six loops")
    # the text: "every coefficient lies below theirs by about grpCPVsixrel in relative terms, three of our standard
    # deviations": every six-loop pull of beta negative, the mean pull 3 in absolute value once rounded
    six = [r for r in R["CPV"] if r[0] in beta and r[4] == 6 and r[9] is not None]
    if not six or any(r[9] >= 0 for r in six) or round(abs(meanpull(S["CPV"], 6, beta))) != 3:
        raise SystemExit("paper.py: the six-loop beta against CPV is not as the text states (every pull negative, "
                         "the mean -3 once rounded): %d entries, %d pulls >= 0, mean %.2f" % (
                             len(six), sum(1 for r in six if r[9] >= 0), meanpull(S["CPV"], 6, beta)))
    rel = sorted(r[10] for r in six)
    med = (rel[(len(rel) - 1) // 2] + rel[len(rel) // 2]) / 2
    e = int(math.floor(math.log10(med)))
    d = int(round(med / 10 ** e))
    if d == 10:
        d, e = 1, e + 1
    macro("grpCPVsixrel", "%d\\times10^{%d}" % (d, e), "CPV: the median relative deviation of the %d six-loop "
          "entries of beta (N = 0-4), one digit (%.2e; at most %.2e)" % (len(six), med, rel[-1]))
    macro("grpPhimaxpull", "%.1f" % maxpull(S["Phi4tools"], 3, 7, beta), "Phi4tools: largest |pull| of beta, 3-7 loops")
    macro("grpPhiEtamaxpull", "%.1f" % maxpull(S["Phi4tools"], 3, 8, ("ephi", "et")),
          "Phi4tools: largest |pull| of eta and eta_phi2, 3-8 loops")
    macro("grpPhiEtapull", "%.1f" % meanpull(S["Phi4tools"], 8, ("ephi",)), "Phi4tools: mean pull of the eight-loop eta")
    macro("grpPhiEtatpull", "%.1f" % meanpull(S["Phi4tools"], 7, ("et",)), "Phi4tools: mean pull of the seven-loop eta_phi2")
    macro("grpPRVmaxpull", "%.1f" % maxpull(S["PRV"], 3, 5, beta), "PRV: largest |pull| at three to five loops")
    macro("grpPRVsixpull", "%.1f" % meanpull(S["PRV"], 6, beta), "PRV: mean pull of beta at six loops")
    for t, i, j, Ns in QUOTED:
        for N in Ns:
            x = cc["N"]["%g" % N][t].get("%d,%d" % (i, j))
            macro("grp%sI%sJ%sN%s" % (t, WORDS[i], WORDS[j], WORDS[N]), num(*x) if x else "---",
                  "cubic, R_N^-i X_ij of table %s, (%d,%d), N = %d" % (t, i, j, N))
    resummation(load("cubic-resummation.json"), macro)
    M.append("% The O(n) x O(3) and U(n) x U(m) models, and the dilute Ising model (the cubic model at N = 0).")
    more_models(load, macro)
    head =["% groups.tex -- generated by groups/paper.py from groups/generated/*.json (make -C groups); do not edit.",
            "% The cubic and O(n) x O(2) models from the ledger's integrals with their tensor weights."]
    text = "\n".join(head + M) + "\n"
    rows = ["% groupsnc.tex -- generated by groups/paper.py from groups/generated/cubic-coefficients.json; do not edit.",
            "% d beta_vbar / d vbar at vbar = 0 = sum_i b^(v)_i0 ubar^i: rows i, R_N^-i b^(v)_i0 at N = 2, 3, 4."]
    for i in range(cc["degrees"]["bv"]):
        key = "%d,0" % i
        cells = [num(*cc["N"]["%g" % N]["bv"][key]) for N in (2, 3, 4)]
        mark = "$^\\dagger$" if LIT.degree("cubic", "bv", i, 0) > PHI4TOOLS_DEGREE["bv"] else ""
        rows.append("%d%s & %s \\\\" % (i, mark, " & ".join(cells)))
    body = "\n".join(rows) + "\n"
    rbody = restable(load("cubic-resummation.json"))
    pbody = petable(load)
    for path, content in ((tex, text), (table, body), (rtable, rbody), (petab, pbody)):
        RL.write_if_changed(path, content)
    sys.stdout.write(text + body + rbody + pbody)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
