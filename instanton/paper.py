#!/usr/bin/env python3
# paper.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# Writes the generated files of papers/large-order (besides the figure bodies of largeorderfig.py and the table of
# elements.py): the numbers of the text as LaTeX macros (generated/values.tex); the bodies of its tables
# (generated/constantstable.tex, diagramstable.tex, dimstable.tex, d123table.tex, derivedtable.tex through derived.py,
# combtable.tex, knowntable.tex, refittable.tex, freetable.tex); the figure sources drawn from the identifiers of
# their graphs (figures/diagrams.mp, example.mp, reductions.mp); and the table of the contributions of the instanton
# ledger (instanton/ledger/CONTRIBUTIONS.md).  Its inputs: the intermediate outputs of instanton/generated, the stored
# data of instanton/data (among them the stored GPU runs, the correction of the table of the propagators and the tests
# of the radial integrals), the instanton ledger, the ten-loop coefficients and theories/instanton-ON.json.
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
r"""paper.py -- the numbers and table bodies of papers/large-order.

usage: paper.py [--generated DIR] [--out DIR] [--figures DIR] [--ledger DIR]
    DIR of the inputs d1-d3.json, fits.json, onedim.json, d2-d3.json, d3-d3.json, refit-d3.json, d3-gauges.json,
    instanton-runs.json, w1.json, w1s.json, w1-h025.json, w1s-h025.json (default instanton/generated); OUT the directory
    of the .tex files (default papers/large-order/generated); FIGURES the directory of the figure sources it writes
    (diagrams.mp, example.mp and reductions.mp, drawn from the identifiers of their graphs by theories/drawgraph.py;
    default papers/large-order/figures); LEDGER the directory of CONTRIBUTIONS.md
    (default instanton/ledger).

Rounding: single values to the nearest at the quoted precision (half to even, in decimal arithmetic on the shortest
representation of the double); a value with an uncertainty as v(u), u rounded up to one significant digit and v to
its position, or, for d4 (errors above 1), u rounded up to an integer and v to the units; bounds ("below",
"to", "less than") rounded up to one significant digit; ranges as the nearest
roundings of their ends, a single value when they coincide.  The tests of the radial integrals (radial()): changes in
units of an error rounded up to three decimals or to the power of ten above them; a change with its error as v\pm u,
u to one significant digit and v to its position, both to the nearest, or (v\pm u)\times10^k, k the exponent of the
larger, both mantissas to one decimal.  Table entries: the uncertainty of an integral is the
larger of its numerical error and its difference from the independent recomputation, where there is one.
Every macro is used by the paper (check L8 verifies it).
"""
import collections
import json
import lzma
import math
import os
import re
import sys
from decimal import Decimal as Dd, ROUND_CEILING, ROUND_HALF_EVEN
from fractions import Fraction
Fr = Fraction

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "higher"))
import continuation as CO  # noqa: E402
import formula as FO  # noqa: E402
import inputs as IN  # noqa: E402
import tablecorr as TC  # noqa: E402
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "tools"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "theories"))
import instanton_ledger as IL  # noqa: E402
import drawgraph as DG  # noqa: E402
import identifier as ID  # noqa: E402
import d3 as D3  # noqa: E402

DIGITS = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven")
D1KEYS = ("beta", "eta_phi2", "eta", "beta_test", "eta_phi2_test")


# ------------------------------------------------------------------------------------------------- formatting
def dec(x):
    return x if isinstance(x, Dd) else Dd(repr(float(x)))


def fixed(x, n):
    """x to n decimals"""
    q = dec(x).quantize(Dd(1).scaleb(-n), ROUND_HALF_EVEN)
    return format(abs(q) if q == 0 else q, "f")


def signed(x, n):
    s = fixed(x, n)
    return s if s.startswith("-") else "+" + s


def with_err_sig(v, e, sig):
    """v(u): u = e rounded up to sig significant digits (in units of the last place of v), v rounded to that place"""
    e = dec(e)
    ex = e.adjusted() - sig + 1
    u = int(e.scaleb(-ex).to_integral_value(ROUND_CEILING))
    if u >= 10 ** sig:
        u, ex = u // 10, ex + 1
    q = dec(v).quantize(Dd(1).scaleb(ex), ROUND_HALF_EVEN)
    return "%s(%d)" % (format(q, "f"), u)


def with_err(v, e):
    """v(u): u = e rounded up to one significant digit, v rounded to its position"""
    e = dec(e)
    ex = e.adjusted()
    digit = int(e.scaleb(-ex).to_integral_value(ROUND_CEILING))
    if digit == 10:
        digit, ex = 1, ex + 1
    q = dec(v).quantize(Dd(1).scaleb(ex), ROUND_HALF_EVEN)
    return "%s(%d)" % (format(q, "f"), digit)


def sci(x, sig=2, rounding=ROUND_HALF_EVEN):
    """m\\times10^{e} with sig significant digits (10^{e} when the mantissa is 1)"""
    d = abs(dec(x))
    ex = d.adjusted()
    m = d.scaleb(-ex).quantize(Dd(1).scaleb(1 - sig), rounding)
    if m >= 10:
        ex += 1
        m = d.scaleb(-ex).quantize(Dd(1).scaleb(1 - sig), rounding)
    if m == 1:
        return "10^{%d}" % ex
    return "%s\\times10^{%d}" % (format(m, "f"), ex)


def bound(x):
    """an upper bound of x: rounded up to one significant digit"""
    return sci(x, 1, ROUND_CEILING)


DASH = "\\mbox{--}"                                # an en dash, in math mode as in text


def truncated(s, n):
    """the decimal string s truncated (not rounded) to n significant digits; the digits that follow in s must not be
    all 0 or all 9 for four places (a carry or a borrow of the rounding of s could then reach the n-th digit)"""
    import decimal
    with decimal.localcontext() as ctx:
        ctx.prec = 200
        v = Dd(s)
        q = Dd(1).scaleb(v.adjusted() - n + 1)
        t = v.quantize(q, rounding=decimal.ROUND_DOWN)
        rest = format(v - t, "f").split(".")[1][n - 1 - v.adjusted():][:4]     # the four digits after the n-th
    assert len(s.replace(".", "").lstrip("0")) >= n + 4 and rest not in ("0000", "9999"), (s, n, rest)
    return format(t, "f")


def dpi(prec):
    """pi to prec significant digits, by Machin's formula, as a Decimal"""
    import decimal
    with decimal.localcontext() as ctx:
        ctx.prec = prec + 10

        def atan_inv(n):
            x, n2, s, k, sign = Dd(1) / n, n * n, Dd(0), 1, 1
            while True:
                t = x / k
                if t == 0 or abs(t) < Dd(10) ** -(prec + 8):
                    return s
                s += sign * t
                x /= n2
                k += 2
                sign = -sign
        p = 16 * atan_inv(5) - 4 * atan_inv(239)
    with decimal.localcontext() as ctx:
        ctx.prec = prec
        return +p


CST_DECIMALS = 120        # the table of the constants: the instanton and its integrals truncated to this many decimals (two lines)
CST_LINE = 60             # its decimals per line, in groups of five


def confirmed_digits(K):
    """{key: n}: the significant digits of each value of U. D. Jentschura's (the source's 'confirmed') that agree with
    the source's, his value being the source's rounded to its digits (n = all of them) or else the leading digits
    that the two share"""
    import decimal
    out = {}
    with decimal.localcontext() as ctx:
        ctx.prec = 400
        for k, s in K["confirmed"].items():
            if k.startswith("_"):
                continue
            n = len(s.replace(".", "").lstrip("0"))
            v = Dd(K["constants"][k]["value"])
            q = Dd(1).scaleb(v.adjusted() - n + 1)
            if v.quantize(q, rounding=decimal.ROUND_HALF_EVEN) != Dd(s):
                a, b = s.replace(".", ""), K["constants"][k]["value"].replace(".", "")
                n = next(i for i in range(len(a)) if a[i] != b[i])
            out[k] = n
    return out


def constants_table(K):
    """the body of the table of the constants: the instanton and its integrals truncated to CST_DECIMALS decimals,
    the determinants with all their certified digits and the uncertainty of the last, the decimals in groups of five
    and lines of CST_LINE; a dagger on the constants that U. D. Jentschura confirmed, with a note of how many digits"""
    C = K["constants"]
    rows = [("$\\Phi(0)$", "Phi0", ""), ("$\\Acal=I_2$", "A", ""), ("$\\Acal_0=6\\Acal$", "AA", ""),
            ("$I_1=I_3$", "I1", ""), ("$I_4$", "I4", ""), ("$I_6$", "I6", ""), ("$J_1=\\int x^2\\Phi$", "J1", ""),
            ("$H_3=J_1-6I_1$", "H3", ""), ("$\\Omega_R^L$", "DBAR1", "-"), ("$\\Omega_R^T$", "DBAR13", "")]
    conf = confirmed_digits(K)
    assert sorted(conf) == sorted(k for _, k, _ in rows if k in conf)
    L = ["% generated/constantstable.tex -- the table of the constants (the constants of the instanton in d = 3: the integrals",
         "%% truncated to %d decimals, the determinants with their %s certified digits). WRITTEN BY instanton/paper.py" % (
             CST_DECIMALS, " and ".join(sorted({"%d" % C[k]["digits"] for k in ("DBAR1", "DBAR13")}))),
         "% (make -C instanton) from series/data/instanton-d3.json: do not edit by hand.",
         "\\begin{tabular}{l@{\\qquad}r@{}l}", "\\hline\\hline"]
    for sym, key, sign in rows:
        if key in ("DBAR1", "DBAR13"):
            ip, fp = C[key]["value"].split(".")
            u = Dd(C[key]["error"]).scaleb(-(Dd(C[key]["value"]).adjusted() - C[key]["digits"] + 1))
            assert u == u.to_integral_value() and 0 < u < 10
            tail = "(%d)" % u
        else:
            nd = len(C[key]["value"].split(".")[0].lstrip("-")) + CST_DECIMALS      # significant digits printed
            assert nd <= C[key]["digits"], (key, nd, C[key]["digits"])
            ip, fp = truncated(C[key]["value"], nd).split(".")
            assert len(fp) == CST_DECIMALS
            tail = "\\ldots"
        groups = [fp[i:i + 5] for i in range(0, len(fp), 5)]
        per = CST_LINE // 5
        lines = ["\\,".join(groups[i:i + per]) for i in range(0, len(groups), per)]
        mark = "$^\\dagger$" if key in conf else ""
        for i, x in enumerate(lines):
            last = i == len(lines) - 1
            L.append("%s & %s & $%s%s$\\\\" % (sym + mark if i == 0 else "", "$%s%s.$" % (sign, ip) if i == 0 else "",
                                                x, tail if last else ""))
    lo, hi = min(conf.values()), max(conf.values())
    L += ["\\hline\\hline",
          "\\multicolumn{3}{@{}l}{$^\\dagger$Reproduced to %s digits by the second, independent program of "
          "Sec.~\\ref{the constants of the instanton} (for the determinants, row (b) of Table~\\ref{the table of the determinants}).}\\\\" % (
              "%d" % lo if lo == hi else "%d--%d" % (lo, hi)),
          "\\end{tabular}"]
    return "\n".join(L) + "\n"


def span(values, n):
    """the range of values to n decimals, a single value if the ends coincide"""
    lo, hi = fixed(min(values), n), fixed(max(values), n)
    return lo if lo == hi else lo + DASH + hi


def kspan(values):
    lo, hi = "%d" % round(min(values)), "%d" % round(max(values))
    return lo if lo == hi else lo + DASH + hi


def words(xs, n):
    """'$a$, $b$ and $c$' to n decimals (text mode)"""
    s = ["$%s$" % fixed(x, n) for x in xs]
    return ", ".join(s[:-1]) + " and " + s[-1]


# Numbers that are computed here and that the text of the paper does not quote: they are not written to values.tex,
# where check L8 requires every macro to be used.
NOT_QUOTED = frozenset((
    "bracketbetaNoneHigh", "bracketbetaNoneLow", "bracketetaphiNoneHigh", "bracketetaphiNoneLow", "calFourFifteen",
    "calFourSixty", "calFourTwelve", "calFourTwenty", "calkmin", "calOneSixty", "calrsixty", "calSixty",
    "calTwelve", "calTwenty", "contFourKBetaNfour", "contFourKEtaNfour", "contFourREtaNfour", "contKEtaNfour",
    "contKEtaphiNone", "contREtaNfour", "contREtaphiNone", "contWithBetaNfour", "curContribs", "curHours",
    "curSamples", "dFourEtaNone", "dFourEtaphiNone", "dThreeEtaDdAll", "dThreeEtaGdAll", "dThreeEtaNone",
    "dThreeEtaphiNone", "dTwoEtaNone", "dTwoEtaphiNone", "dTwoGpuMinutes", "dTwoGpuSamples", "errKtenRatio",
    "etaalt", "exFirstRep", "exFirstSamples", "exMpfContribs", "exReplicas", "exSamples", "fitresbetaNone",
    "fitresetaphiNone", "freeczerobeta", "FreeDThreeNone", "FreeDTwoNone", "gpuHours", "gpuHoursLow",
    "gpuHoursMulti", "gpuRate", "gpuSamples", "lastthreebetaNthree", "lastthreek", "ledgerContribs", "ledgerHours",
    "ledgerSamples", "lsqFourRes", "ordAboveAfter", "ordNextFive", "ordNextFour", "ordNextSix", "ordNextThree",
    "ordNextTwo", "ordThreeMaxPct", "ordWideKBeta", "ordWideOne", "rbetaNfourfirst", "rbetaNfourlast",
    "rbetaNoneminK", "retaNone", "wHours", "widthThreeBetaNone", "wSamples"))


class Macros:
    def __init__(self):
        self.lines = []

    def comment(self, text):
        self.lines.append("%% %s" % text)

    def add(self, name, value, what):
        if name in NOT_QUOTED:
            return
        self.lines.append("\\newcommand*{\\%s}{%s}%% %s" % (name, value, what))

    def text(self):
        return "\n".join(self.lines) + "\n"


# ---------------------------------------------------------------------------------------------------- the numbers
# The macros of the integrals of the table of the integrals of d1 for N != 1 and of those with the weights x^2 needed for eta, in the order of
# its rows, and the keys of their values in instanton/generated/d1-d3.json.
TRANSVERSE = (("intDHT", "DHT"), ("intDTT", "DTT"), ("intST", "ST"), ("intHHT", "HHT"), ("intHTtwo", "HT2"),
              ("intKT", "KT"), ("intPH", "PH"), ("intPT", "PT"), ("intuPHT", "uPHT"), ("intFtwoT", "F2T"),
              ("intsH", "sH"), ("intsT", "sT"), ("intQtwo", "Q2"), ("intQtwoT", "Q2T"))


def values(d3, fits, d1, raw):
    M = Macros()
    M.comment("generated/values.tex -- the numbers of the text of papers/large-order, as LaTeX macros.  WRITTEN BY")
    M.comment("instanton/paper.py (make -C instanton) from instanton/generated/{d1-d3,fits,onedim}.json and")
    M.comment("instanton/data/{integrals-d3,free-energy-d2}.json: do not edit by hand.  Every value is math-mode")
    M.comment("content, to be used inside $...$, except the lists \\introratios, \\lastthreebetaNthree and \\retaNone")
    M.comment("and the words \\contWithBetaNfour, \\contFourWithBetaNfour, \\wholePoints, \\quadLines,")
    M.comment("\\quadFourLines and \\extSingleFrac, which are text.  Suffixes: Nzero .. Nfour = N = 0 .. 4, Done, Dtwo = d = 1, 2.")
    M.comment("Rounding: see instanton/paper.py.")
    c = {k: Dd(v) for k, v in raw["constants"].items()}
    nd = lambda N: "N" + DIGITS[N]
    R = lambda N: d3["N"][str(N)]
    F = lambda f, N: fits["d3"]["%s N=%d" % (f, N)]
    M.comment("the constants of the instanton: the instanton in d = 3 (data/integrals-d3.json)")
    # the constants of the instanton, from their single source (series/data/instanton-d3.json, which series/largeorder.py
    # reads and check L5 compares with instanton/): in the text truncated to 12 significant digits with an ellipsis,
    # in the table of the constants (constants_table()) to CST_DECIMALS decimals, the determinants with all their certified digits
    K = IN.load_json(os.path.join(IN.SERIES, "data", "instanton-d3.json"))["constants"]
    # (the source has its certified digits, 117 to 148, integrals-d3.json 30: equal to the shorter, which check L5
    # verifies)
    assert all(abs(Dd(K[k]["value"]) - x) < Dd("1e-25") for k, x in (("AA", 6 * c["A"]), ("I1", c["I1"]),
                                                                       ("I6", c["I6"]), ("H3", c["H3"])))
    for name, key, sign, what in (("cstAzero", "AA", "", "the action A_0 = 6A in the coupling g0/4!"),
                                  ("cstPhizero", "Phi0", "", "Phi(0)"), ("cstA", "A", "", "I2 = A"),
                                  ("cstIone", "I1", "", "I1 = I3"), ("cstIsix", "I6", "", "I6"),
                                  ("cstJone", "J1", "", "J1 = int x^2 Phi"), ("cstHthree", "H3", "", "H3 = J1 - 2d I1"),
                                  ("cstOmegaL", "DBAR1", "-", "Omega_R^L = -DBAR1, the longitudinal determinant"),
                                  ("cstOmegaT", "DBAR13", "", "Omega_R^T = DBAR13, the transverse determinant")):
        M.add(name, sign + truncated(K[key]["value"], 12) + "\\ldots", what + " (12 digits, truncated)")
    # a = 1/(A_0 n_k) with n_k = (N + 8)/(48 pi) in d = 3: a = [16 pi/(3 A_0)] x 9/(N + 8), the form of Eq. (3.4) of
    # GuidaZinnJustin1998
    import decimal
    with decimal.localcontext() as ctx:
        ctx.prec = 60
        a9 = format(16 * dpi(60) / (3 * Dd(K["AA"]["value"])), "f")
    M.add("cstaNine", truncated(a9, 9) + "\\ldots", "a (N + 8)/9 = 16 pi/(3 A_0) in d = 3 (9 digits, truncated)")
    M.add("cstAcube", sci(c["A"] ** 3), "A^3, the factor of the w^(3) in d3 (the evaluation in d = 3)")
    M.add("cstAfour", sci(c["A"] ** 4), "A^4, the factor of the w^(4) in d4 (what limits the computation)")
    M.comment("the constants of the instanton: the independent evaluations of the determinants (series/data/instanton-d3.json, keys "
              "second and spectrum); the section on the determinants: the factor of the zero modes")
    KF = IN.load_json(os.path.join(IN.SERIES, "data", "instanton-d3.json"))
    with decimal.localcontext() as ctx:
        ctx.prec = 60
        for tag, src, what in (("sec", KF["second"], "the second implementation of the partial waves"),
                               ("spec", KF["spectrum"], "the discrete spectrum")):
            for name, key, sign in (("OmegaL", "DBAR1", "-"), ("OmegaT", "DBAR13", "")):
                v, e = src[key]["value"], Dd(src[key]["error"])
                ndec = len(v.split(".")[1])
                u = int(e.scaleb(ndec).to_integral_value(rounding=ROUND_HALF_EVEN))
                assert 1 <= u < 100, (key, u)
                M.add(tag + name, "%s%s(%d)" % (sign, v, u), "%s from %s, with its uncertainty" % (key, what))
                diff = abs(Dd(v) - Dd(K[key]["value"]))
                assert diff < e, (key, diff, e)
                if tag == "sec":
                    M.add(tag + name.replace("Omega", "Diff"), sci(diff, 1), "|%s - the table of the constants|, %s" % (what, key))
        for name, key, sign in (("OmegaL", "DBAR1", "-"), ("OmegaT", "DBAR13", "")):
            v = K[key]["value"]
            M.add("cmp" + name, sign + v[:v.index(".") + 14] + "\\ldots", "%s of the table of the constants, 13 decimals, truncated "
                  "(the table of the determinants)" % key)
        I4, I6 = Dd(K["I4"]["value"]), Dd(K["I6"]["value"])
        RL = 3 * I4 / (4 * (I6 - I4))
        cut = lambda x, n: (lambda s: s[:s.index(".") + 1 + n])(format(x, "f")) + "\\ldots"
        M.add("zmRL", cut(RL, 12), "R_L = d I4/(4 (I6 - I4)) in d = 3, the factor of a zero mode of the translations")
        M.add("zmDL", cut(-RL ** 3 * Dd(K["DBAR1"]["value"]), 10), "D_L = R_L^3 Omega_R^L")
        M.add("zmDT", cut(Dd(K["DBAR13"]["value"]) / 4, 12), "D_T = R_T Omega_R^T = Omega_R^T/4 in d = 3")
    M.comment("the expansion around the instanton: the difference between the paper and the test scheme at N = 1")
    M.add("testshiftNone", fixed(R(1)["d1"]["beta"] - R(1)["d1"]["beta_test"], 4), "At^2 d eta2/(4(4-d)), N = 1")
    M.comment("the exact checks: d = 1 (instanton/generated/onedim.json)")
    M.add("dOneEtaDoneNone", fixed(Dd(d1["N"]["1"]["closed_forms"]["eta_paper"]), 14), "d1(eta), d = 1, N = 1 (closed form)")
    M.add("exactclosedagree", bound(max(max(v["closed_minus_exact"].values()) for v in d1["N"].values())),
          "closed forms - 250-order extraction, N = 1..4, all five functions")
    M.add("exactampagree", bound(max(v["amplitude_ratio_minus_1_max"] for v in d1["N"].values())),
          "leading amplitudes of the exact series / formula - 1")
    M.add("freeenergyagree", bound(max(v["deviations"]["AX bare"] for v in d1["N"].values())),
          "the ground-state 1/k coefficient from the integrals, four gauges, N = 1..4, against -(21N^2+54N+20)/72")
    M.comment("the table of the integrals of d1 and the comparison with MPR: d = 3 (instanton/generated/d1-d3.json; N = 1 for X and T1)")
    I = d3["integrals"]
    lap = format(-3 * Dd(K["A"]["value"]) / 4, "f")                       # the closed form -3A/4, from the source
    M.add("intLapLLap", truncated(lap, 12) + "\\ldots",
          "int int Lap Phi L Lap Phi = -3A/4 (the table of the integrals of d1; 12 digits, truncated)")
    M.add("diagLapLLap", truncated(lap, 8) + "\\ldots", "the same, in the text of the comparison with MPR (8 digits, truncated)")
    M.add("mprLapDiff", bound(abs(Dd(MPR_LAPLAP) + 3 * c["A"] / 4)),
          "|MPR's (107c) - (-3A/4)|, bound (MPR's value typed in paper.py, MPR_LAPLAP)")
    # MPR's Table IV rebuilt from the diagrams of their Table III (the comparison with MPR, 'A misprint'), with the multiplicities
    # of their Eq. (69) as printed and with that of their Eq. (68i); check L6 recomputes the three numbers from the table of the integrals of d1
    t4p, t4c = mpr_table4(c["A"])
    t4 = Dd(MPR_TABLE4)
    assert abs(t4 - t4c) > 10 * abs(t4 - t4p)      # the text: reproduced by the printed form, not with Eq. (68i)
    M.add("mprTabFour", MPR_TABLE4, "MPR's Table IV, xi - (3/4) V G0^2(0) in d = 3 (typed in paper.py, MPR_TABLE4)")
    M.add("mprTabFourPrinted", fixed(t4p, 3), "the same from the diagrams of MPR's Table III (TABLE2, MPR_LAPLAP) "
          "with the multiplicities of their Eq. (69) as printed")
    M.add("mprTabFourCorrected", fixed(t4c, 3), "the same with the multiplicity of their Eq. (68i), -(d-1)/(2A^2 d)")
    M.add("mprTabFourDiff", upto(abs(t4 - t4p), 3), "|MPR's Table IV - the printed form|, rounded up")
    # MPR's Omega_R^perp in d = 3 (their Table II) against Omega_R^L = -DBAR1 of the source
    om = Dd(K["DBAR1"]["value"])
    M.add("mprOmegaR", MPR_OMEGA, "MPR's Omega_R^perp in d = 3, their Table II (typed in paper.py, MPR_OMEGA)")
    M.add("mprOmegaRel", sci(abs(Dd(MPR_OMEGA) + om) / om, 2),
          "|MPR's Omega_R^perp - Omega_R^L| / |Omega_R^L|, relative")
    for name, key in (("intDH", "DH"), ("intSL", "SL"), ("intHH", "H2"), ("intKP", "KP"), ("intuPH", "uPH"),
                      ("intFtwo", "F2")):
        M.add(name, with_err(I[key]["value"], I[key]["uncertainty"]), "%s (the table of the integrals of d1)" % key)
    assert I["R"]["uncertainty"] < 1e-13 * abs(I["R"]["value"])         # the ten digits shown are exact
    M.add("intR", truncated(repr(I["R"]["value"]), 10) + "\\ldots",
          "R (the table of the integrals of d1; known to about 15 digits, 10 shown, truncated)")
    M.add("intX", with_err(R(1)["parts"]["X"], R(1)["err_lin"]["X"]), "X at N = 1 (the table of the integrals of d1)")
    M.add("intTone", with_err(R(1)["parts"]["T1"], R(1)["err_lin"]["T1"]), "T1 at N = 1 (the table of the integrals of d1)")
    for name, key in TRANSVERSE:
        M.add(name, with_err(I[key]["value"], I[key]["uncertainty"]), "%s (the table of the integrals of d1)" % key)
    # the caption of the table of the integrals of d1: its integrals are those of the gauge gd (the default of data/integrals-d3.json, the
    # Gaussian gauge of the translations, MPR's propagator, and the delta gauge of the rotations); in dd several of them
    # differ, while X, w2, w4 and w2p do not (their spread over the four gauges, assemble.py's)
    assert raw["default"] == d3["default"] == "gaussian-delta"
    assert all(I[k]["value"] == I[k]["gauges"]["gaussian-delta"][0] for k in I)
    assert sum(1 for k in I if abs(I[k]["gauges"]["delta-delta"][0] - I[k]["value"]) > 1e6 * I[k]["uncertainty"]) > 2
    assert all(R(N)["gauge_spread"][k] < 1e-9 for N in range(5) for k in ("X", "w2", "w4", "w2p"))
    M.add("AXNoneFour", fixed(R(1)["AX"], 4), "A X, N = 1, the comparison with MPR")
    M.add("AXNoneTwo", fixed(R(1)["AX"], 2), "A X, N = 1 (abstract)")
    # d = 2 (data/free-energy-d2.json, written by freeenergy/freeenergy.py): the digits printed must not depend on its
    # error, which check L37 verifies too
    ax2, eax2 = IN.load_json(IN.data_path("free-energy-d2.json"))["result"]["AX"]
    for n in (4, 2):
        assert abs(dec(ax2) - Dd(fixed(ax2, n))) + dec(eax2) < Dd(5).scaleb(-n - 1), (ax2, eax2, n)
    M.add("AXDtwoNoneFour", fixed(ax2, 4), "A X, N = 1, d = 2 (data/free-energy-d2.json), the comparison with MPR")
    M.add("AXDtwoNoneTwo", fixed(ax2, 2), "A X, N = 1, d = 2 (abstract)")
    # the paper follows these numbers with an ellipsis: their digits must be first digits, not rounded up
    assert all(abs(float(fixed(x, n))) <= abs(x) for x in (R(1)["AX"], ax2) for n in (2, 4)), \
        "an ellipsis after a digit rounded up"
    errd1 = max(R(N)["err_lin"][k] for N in range(5) for k in D1KEYS)
    errax = max(R(N)["err_lin"]["AX"] for N in range(5))
    M.add("errdOne", bound(errd1), "bound of the numerical errors of the d1, N = 0..4 (linear propagation)")
    M.add("errAX", bound(errax), "bound of the numerical errors of A X, N = 0..4")
    M.add("gaugespread", bound(max(R(N)["gauge_spread"][k] for N in range(5) for k in D1KEYS)),
          "largest difference of the d1 between the four gauge sets")
    M.add("indepshift", bound(max(abs(v) for N in range(5) for k, v in R(N)["independent_shift"].items() if k in D1KEYS)),
          "largest change of the d1 with the independently recomputed integrals")
    M.comment("the results on d1: d1 at N = 1 and their parts")
    for name, key in (("Beta", "beta"), ("Etaphi", "eta_phi2"), ("Eta", "eta")):
        M.add("dOne%sNone" % name, with_err(R(1)["d1"][key], R(1)["err_lin"][key]), "d1(%s), N = 1" % key)
    M.add("dOneBetaTestNone", fixed(R(1)["d1"]["beta_test"], 6), "d1(beta), test scheme, N = 1")
    M.add("dOneEtaphiTestNone", fixed(R(1)["d1"]["eta_phi2_test"], 6), "d1(eta_phi2), test scheme, N = 1")
    M.add("dOneBetaNoneSix", fixed(R(1)["d1"]["beta"], 6), "d1(beta), N = 1 (abstract)")
    M.add("dOneBetaNoneTwo", fixed(R(1)["d1"]["beta"], 2), "d1(beta), N = 1 (conclusions)")
    pb, pe = R(1)["pieces"]["beta"], R(1)["pieces"]["eta_phi2"]
    M.add("piecePiNone", fixed(pb["pert"], 2), "the two-loop relation between the couplings, Pi, N = 1")
    M.add("pieceAXNone", fixed(pb["AX"], 2), "the vacuum part A X, N = 1")
    M.add("pieceToneBetaNone", fixed(pb["T1"], 2), "the one-point function in d1(beta), N = 1")
    M.add("pieceToneEtaphiNone", fixed(pe["T1"], 2), "the one-point function in d1(eta_phi2), N = 1")
    M.add("pieceFtwoBetaNone", signed(pb["F2"], 2), "the Gaussian two-point function in d1(beta), N = 1")
    M.add("pieceFtwoEtaphiNone", signed(pe["F2"], 2), "the Gaussian two-point function in d1(eta_phi2), N = 1")
    for N in (0, 4):
        s = R(N)["sums"]["beta"]
        M.add("constBeta" + nd(N), signed(s["constant"], 2), "the terms without integrals in d1(beta), N = %d" % N)
        M.add("longBeta" + nd(N), signed(s["longitudinal"], 2), "the longitudinal integrals in d1(beta), N = %d" % N)
        M.add("transBeta" + nd(N), signed(s["transverse"], 2), "the transverse integrals in d1(beta), N = %d" % N)
    M.comment("the continuations: the fits (instanton/generated/fits.json)")
    M.add("figkmin", "4", "first order shown in the figures")
    M.add("figkmineta", "5", "first order shown in the figure of eta (largeorderfig.py, KMIN_BY)")
    M.add("fitkmin", "%d" % F("beta", 1)["kmin"], "first order of the fits")
    M.add("fitkmaxbeta", "%d" % F("beta", 1)["kmax"], "last known order of beta")
    M.add("fitkmaxetaphi", "%d" % F("eta_phi2", 1)["kmax"], "last known order of eta_phi2")
    M.add("fitkmaxeta", "%d" % F("eta", 1)["kmax"], "last known order of eta")
    forms, ip = fits["forms"], fits["forms"][0]
    res = lambda f, N, t: F(f, N)["fits"][t]["maxres"]
    M.add("fitresbetaNone", sci(res("beta", 1, ip)), "residual of the continuation of beta (inverse powers), N = 1")
    M.add("fitresetaphiNone", sci(res("eta_phi2", 1, ip)), "the same for eta_phi2")
    allres = [res(f, N, t) for f in ("beta", "eta_phi2") for N in range(5) for t in forms]
    M.add("fitresmin", sci(min(allres)), "smallest residual of the two forms, beta and eta_phi2, N = 0..4")
    M.add("fitresmax", sci(max(allres)), "largest residual of the two forms, beta and eta_phi2, N = 0..4")
    cal = fits["calibration"].values()
    win = list(cal)[0]["window"]
    M.add("calkmin", "%d" % win[0], "d = 1 calibration: first order of the window")
    M.add("calkmax", "%d" % win[1], "d = 1 calibration: last order of the window")
    M.add("calrsixty", span([100 * abs(c_["pred_err"][t]["60"]) for c_ in cal
                              for t in ("pow d1 exact, d2 d3", "fac D1 exact, D2 D3")], 1),
          "d = 1 calibration: error (per cent) of the predicted ratio at k = 60, N = 1..4, all functions, both forms")
    M.add("calczero", span([c_["free"][0] for c_ in cal], 2), "d = 1 calibration: c0 of the free fit")
    M.add("calmiss", span([c_["bracket"]["miss"] for c_ in cal if c_["f"] == "eta"], 1),
          "d = 1 calibration: distance of the exact d1(eta) from the bracket of the d1-free fits")
    for f, tag in (("beta", "beta"), ("eta_phi2", "etaphi")):
        b = F(f, 1)["bracket"]
        M.add("bracket%sNoneLow" % tag, fixed(b["low"], 1), "d1-free bracket of %s, N = 1, lower end" % f)
        M.add("bracket%sNoneHigh" % tag, fixed(b["high"], 1), "d1-free bracket of %s, N = 1, upper end" % f)
    r3 = F("beta", 3)
    k3 = sorted(int(k) for k in r3["ratios"])[-3:]
    M.add("lastthreebetaNthree", words([r3["ratios"][str(k)][0] for k in k3], 3), "ratios of beta at the last orders, N = 3")
    M.add("lastthreek", "%d%s%d" % (k3[0], DASH, k3[-1]), "those orders")
    r4 = F("beta", 4)["ratios"]
    M.add("rbetaNfourfirst", fixed(r4["4"][0], 2), "ratio of beta at k = 4, N = 4")
    M.add("rbetaNfourlast", fixed(r4[str(F("beta", 4)["kmax"])][0], 2), "ratio of beta at the last order, N = 4")
    fc = lambda N: F("beta", N)["fits"]["free c0(1+d1/k+d2/k^2)"]["c0"]
    M.add("freeczerobetaNone", fixed(fc(1), 2), "c0 of the free fit of beta, N = 1")
    M.add("freeczerobetaNoneOne", fixed(fc(1), 1), "the same, one decimal (introduction)")
    M.add("freeczerobeta", span([fc(N) for N in range(5)], 2), "c0 of the free fit of beta, N = 0..4")
    r1 = F("beta", 1)["ratios"]
    ks = sorted(int(k) for k in r1)
    M.add("introratios", words([r1[str(k)][0] for k in ks[-5:]], 3), "ratios of beta, N = 1, at the last five orders")
    M.add("rbetaNoneminK", "%d" % min((r1[str(k)][0], k) for k in ks if k >= 4)[1], "order of the minimum of the "
          "ratios of beta, N = 1")
    rp1 = F("eta_phi2", 1)["ratios"]
    M.add("retaphiNoneminK", "%d" % min((rp1[str(k)][0], k) for k in sorted(int(k) for k in rp1) if k >= 4)[1],
          "order of the minimum of the ratios of eta_phi2, N = 1")
    re1 = F("eta", 1)["ratios"]
    M.add("retaNone", words([re1[str(k)][0] for k in range(F("eta", 1)["kmin"], F("eta", 1)["kmax"] + 1)], 2),
          "ratios of eta, N = 1, on the window of the fits")
    lo = min(min(min(v) for v in F("eta", N)["scan"].values()) for N in range(5))
    lo = min([lo] + [res("eta", N, t) for N in range(5) for t in forms])
    hi = max(res("eta", N, t) for N in range(5) for t in forms)
    M.add("etaresrange", "%s%s%s\\times10^{-2}" % (fixed(100 * lo, 0), DASH, fixed(100 * hi, 0)),
          "residuals of the fits of eta, any imposed d1 (scan) and the computed one, N = 0..4")
    alt = [abs(a["free_d1_d2_d3"] - F("eta", N)["d1"]) for N in range(5) for a in F("eta", N)["alternating"].values()]
    M.add("etaalt", span(alt, 1), "distance of the d1-free fits of eta with the alternating component from the computed d1")
    return M.text()


# ------------------------------------------------------------------------------------------------- table bodies
def free_energy(d2, d3):
    """{N: d1, d2 (value, error), d3 (value, error), sig2, sig3} of the free energy in d = 3.  Its discontinuity relative
    to one loop is f = 1 + omega_1 t + omega_2 t^2 + omega_3 t^3 (the series of Z composed by d2.py, w["f"], and the
    vacuum piece X3 apart, from the instanton ledger, data/d3-leaf-d3.json, d3, as every other d3 of the paper: omega_3
    = X3 + X1 X2 + X1^3/6, X1 = omega_1, X2 = omega_2 - omega_1^2/2); the formula of the d_n with Atilde = A and b = (d + N - 3)/2 =
    N/2 (the zero modes of the d translations and N - 1 rotations; checked in d = 1 by L20) gives d_1 = A omega_1 = A X,
    d_2 = A^2 omega_2 - b A omega_1 and d_3 = A^3 omega_3 - (2b - 1) A^2 omega_2 + b^2 A omega_1.  Errors: those of X2
    (its multi-point integrals; X2 is asserted equal to its deterministic part plus those integrals, within the
    correction of their table, about 1e-6) and of X3 (its integrals in the ledger); gauge tests: the replica scatter of
    the differences of the same samples, |X2(dd) - X2(gd)| and |X3(dd) - X3(gd)| in units of their errors"""
    A = d2["constants"]["A"]
    out = {}
    for N in range(5):
        F2 = {}
        for g in ("dd", "gd"):
            f = d2["N"][str(N)][g]["w"]["f"]
            F2[g] = f[2] - f[1] ** 2 / 2
            v0, e0, cw = d2["N"][str(N)][g]["pieces"]["X2"]
            X2 = v0 + sum(c * d2["multipoint"][i][g][0] for i, c in cw.items())
            assert abs(X2 - F2[g]) < 1e-5, (N, g, X2, F2[g])
        v0, e0, cw = d2["N"][str(N)]["dd"]["pieces"]["X2"]
        e2 = math.sqrt(e0 ** 2 + sum((c * d2["multipoint"][i]["dd"][1]) ** 2 for i, c in cw.items()))
        g2 = math.sqrt(sum((c * d2["multipoint"][i]["gd_minus_dd"][1]) ** 2 for i, c in cw.items()))
        b = N / 2.0
        f = d2["N"][str(N)]["dd"]["w"]["f"]
        X1, X2 = f[1], f[2] - f[1] ** 2 / 2
        x3, e3 = d3["N"][str(N)]["dd"]["x3"]
        w3 = x3 + X1 * X2 + X1 ** 3 / 6
        dv, de = d3["N"][str(N)]["x3_diff"]
        dn = FO.free_energy_dn(A, b, f[1], f[2], w3)        # the formula of the d_n: the function that check L20 runs in d = 1
        out[N] = {"d1": dn[0], "d2": (dn[1], A ** 2 * e2), "d3": (dn[2], A ** 3 * e3),
                  "sig2": abs(F2["dd"] - F2["gd"]) / g2, "sig3": abs(dv) / de}
    return out


def freetable(fe, d1d3):
    L = ["% generated/freetable.tex -- body of the table of the free energy (the corrections d1, d2, d3 of the free energy, d = 3, N = 0..4).",
         "% WRITTEN BY instanton/paper.py (make -C instanton) from instanton/generated/{d1-d3,d2-d3}.json and",
         "% data/d3-leaf-d3.json (free_energy):",
         "% do not edit by hand.  d1 = A X of the two-loop computation (equal to A omega_1 of d2-d3.json, asserted).",
         "\\begin{tabular}{rrrr}", "$N$ & $d_1=\\Acal X$ & $d_2$ & $d_3$\\\\", "\\hline"]
    for N in range(5):
        ax = d1d3["N"][str(N)]["AX"]
        assert abs(ax - fe[N]["d1"]) < 1e-8, (N, ax, fe[N]["d1"])
        L.append("%d & $%s$ & $%s$ & $%s$\\\\" % (N, fixed(ax, 5), with_err(*fe[N]["d2"]), with_err(*fe[N]["d3"])))
    L.append("\\end{tabular}")
    return "\n".join(L) + "\n"


# ------------------------------------------------------------------------- the table of the integrals of d1, from the regrouped list
# The integrals of relative order t, as the regrouped list names them (the identifier of the graph), with the symbol,
# the definition and the value macro the paper uses, and the equation and value of Malatesta, Parisi and Rizzo (typed):
# symbol, definition (empty when the symbol is the integral itself), macro, MPR equation, MPR value.  The table has
# one column for the two, "symbol = definition"
TABLE2 = {
    "[V=Phi,Phi;E=0-0:H,0-1:L,1-1:H]": ("D_H", r"\iint(\Phi H)\,L\,(\Phi H)", "intDH", "(107a)", "0.38075(8)"),
    "[V=Phi,Phi;E=0-0:H,0-1:L,1-1:HT]": ("D_{HT}", r"\iint(\Phi H)\,L\,(\Phi H_T)", "intDHT", "", ""),
    "[V=Phi,Phi;E=0-0:HT,0-1:L,1-1:HT]": ("D_{TT}", r"\iint(\Phi H_T)\,L\,(\Phi H_T)", "intDTT", "", ""),
    "[V=Phi,Phi;E=0-1:Y.L.L.L]": ("S_L", r"\iint\Phi\,\big[L^3-G_0^3\big]\,\Phi", "intSL", "(83a)", "-1.1295(3)"),
    "[V=Phi,Phi;E=0-1:Y.L.LT.LT]": ("S_T", r"\iint\Phi\,\big[LL_T^2-G_0^3\big]\,\Phi", "intST", "", ""),
    "[V=Phi,Phi;E=0-1:R]": ("R", r"\int_p\tilde\Phi(p)^2\,\big[K(p)-K(0)\big]", "intR", "(83b)", "-0.00545801"),
    "[V=M.0.0.0;E=0-0:H,0-0:H]": (r"\int H^2", "", "intHH", "(104)", "0.058015(6)"),
    "[V=M.0.0.0;E=0-0:H,0-0:HT]": (r"\int HH_T", "", "intHHT", "", ""),
    "[V=M.0.0.0;E=0-0:HT,0-0:HT]": (r"\int H_T^2", "", "intHTtwo", "", ""),
    "[V=M.1.1.1;E=0-0:H]": ("K_P", r"\int\Phi\,(x\cdot\nabla\Phi)\,H", "intKP", r"$-2\times$(107b)", "-20.1240(10)"),
    "[V=M.1.1.1;E=0-0:HT]": ("K_T", r"\int\Phi\,(x\cdot\nabla\Phi)\,H_T", "intKT", "", ""),
    "[V=M.2.0.0;E=0-0:H]": ("P_H", r"\int\Phi^2H", "intPH", "", ""),
    "[V=M.2.0.0;E=0-0:HT]": ("P_T", r"\int\Phi^2H_T", "intPT", "", ""),
    "[V=1,Phi;E=0-1:L,1-1:H]": (r"\int u\,\Phi H", "", "intuPH", "", ""),
    "[V=1,Phi;E=0-1:L,1-1:HT]": (r"\int u\,\Phi H_T", "", "intuPHT", "", ""),
    "[V=Phi,x2;E=0-0:H,0-1:L]": ("s_H", r"\int x^2\,L\,(\Phi H)", "intsH", "", ""),
    "[V=Phi,x2;E=0-0:HT,0-1:L]": ("s_T", r"\int x^2\,L\,(\Phi H_T)", "intsT", "", ""),
    "[V=1,1;E=0-1:L;D=sub]": ("F_2", r"\iint(L-G_0)", "intFtwo", "", ""),
    "[V=1/ext:a,1/ext:a;E=0-1:T;D=sub]": ("F_2^T", r"\iint(L_T-G_0)", "intFtwoT", "", ""),
    "[V=1,1;E=0-1:L,0-1:X2;D=sub]": ("Q_2", r"\iint(x-y)^2(L-G_0)", "intQtwo", "", ""),
    "[V=1/ext:a,1/ext:a;E=0-1:T,0-1:X2;D=sub]": ("Q_2^T", r"\iint(x-y)^2(L_T-G_0)", "intQtwoT", "", ""),
}
# the pieces of relative order t and the title of their group of rows (the symbol the paper gives the piece)
# the closed form that the regrouped list no longer contains as a graph (it enters X through K_P and the constant):
# its row is drawn from this identifier
TABLE2_CLOSED = "[V=LapPhi,LapPhi;E=0-1:L]"
MPR_LAPLAP = "-14.170027"      # MPR's value of (107c), int int Lap Phi L Lap Phi (its error 1 in the last digit)
MPR_TABLE4 = "3.4988"          # MPR's Table IV, xi - (3/4) V G0^2(0) in d = 3 (its error 9 in the last digit)
MPR_OMEGA = "-10.5459"         # MPR's Table II, Omega_R^perp in d = 3 (with a Thomas-Fermi tail; no error quoted)


def mpr_table4(A, d=3):
    """MPR's Table IV, xi - (3/4) V G0^2(0), from the diagrams of their Table III (the MPR values of TABLE2 and
    MPR_LAPLAP, as typed there) with the multiplicities of their Eq. (69): -(9/2)(107a) - 3[S + R] - (3/4)(104) +
    (3/A)(107b) - [(d-1)/(2Ad)](107c), as printed, and with the last one -(d-1)/(2A^2 d) of their Eq. (68i):
    (printed, corrected)"""
    v = {eq: Dd(re.sub(r"\(\d+\)$", "", val)) for sym, defn, macro, eq, val in TABLE2.values() if val}
    v["(107b)"] = -v.pop(r"$-2\times$(107b)") / 2       # TABLE2 gives K_P = -2 x (107b)
    v["(107c)"] = Dd(MPR_LAPLAP)
    rest = -Dd(9) / 2 * v["(107a)"] - 3 * (v["(83a)"] + v["(83b)"]) - Dd(3) / 4 * v["(104)"] + 3 / A * v["(107b)"]
    return rest - (d - 1) / (2 * A * d) * v["(107c)"], rest - (d - 1) / (2 * A * A * d) * v["(107c)"]
TABLE2_PIECES = (("X1", "the vacuum part $X$, Eq.~\\eqref{the formula of X}"), ("T1", "the one-point function $T_1$, Eq.~\\eqref{the formula of T1}"),
                 ("S1", "the one-point function $S_1$ of $\\int x^2\\eta$, Eq.~\\eqref{the formula of w2p}"),
                 ("F2", "the two-point function $F_2$"), ("F2T", "the two-point function $F_2^T$"),
                 ("Q2", "the two-point function $Q_2$"), ("Q2T", "the two-point function $Q_2^T$"))
SYMTEX = {"A": "\\Acal", "I2": "I_2", "N": "N"}


def npoly_factor(terms):
    """a polynomial in N, {exponent: Fraction} -> (leading rational, TeX factor): a (N - r1)(N - r2)... over the
    integer roots in [-6, 6], or (1, the plain polynomial in parentheses) when it does not factor so"""
    deg = max(terms)
    coef = [terms.get(k, Fr(0)) for k in range(deg + 1)]
    if deg == 0:
        return coef[0], ""
    roots, rest = [], coef[:]
    while len(rest) > 1:
        r = next((n for n in range(-6, 7) if sum(c * Fr(n) ** k for k, c in enumerate(rest)) == 0), None)
        if r is None:
            break
        roots.append(r)
        new, carry = [Fr(0)] * (len(rest) - 1), Fr(0)   # synthetic division by (N - r)
        for k in range(len(rest) - 1, 0, -1):
            new[k - 1] = rest[k] + carry
            carry = new[k - 1] * r
        rest = new
    if len(rest) > 1:
        parts = []
        for k in range(deg, -1, -1):
            c = coef[k]
            if c == 0:
                continue
            m = "N" if k == 1 else "N^%d" % k if k else ""
            a = frac_tex(c) if not m or abs(c) != 1 else ("-" if c < 0 else "")
            parts.append(("+" if c > 0 and parts else "") + a + m)
        return Fr(1), "(%s)" % "".join(parts)
    from collections import Counter
    fac = "".join(("(N%+d)" % -r if r else "N") + ("^%d" % m if m > 1 else "") for r, m in sorted(Counter(roots).items()))
    return rest[0], fac


def frac_tex(q):
    q = Fr(q)
    if q.denominator == 1:
        return "%d" % q.numerator
    return ("-" if q < 0 else "") + "\\tfrac{%d}{%d}" % (abs(q.numerator), q.denominator)


def coef_tex(poly):
    """the coefficient of an integral in its piece: [[rational, {symbol: exponent}], ...] of d2-terms-d3.json ->
    TeX, at the counterterm of the paper (cb1 = cb2 = cb3 = 0), the N-polynomial of each monomial in 1/A, 1/I_2
    factored, as Eq. (the formula of X) writes them"""
    by = {}
    for c, mono in poly:
        if any(k.startswith("cb") for k in mono):
            continue
        key = tuple(sorted((k, e) for k, e in mono.items() if k != "N"))
        by.setdefault(key, {})
        by[key][mono.get("N", 0)] = by[key].get(mono.get("N", 0), Fr(0)) + Fr(c)
    parts = []
    for key in sorted(by, key=lambda k: (len(k), k)):
        terms = {k: v for k, v in by[key].items() if v}
        if not terms:
            continue
        lead, fac = npoly_factor(terms)
        den = "".join(SYMTEX[k] + ("^%d" % -e if e != -1 else "") for k, e in key)
        sign = "-" if lead < 0 else ""
        a = abs(lead)
        if den:
            num = ("%d" % a.numerator if a.numerator != 1 or not fac else "") + fac
            t = "%s\\frac{%s}{%s%s}" % (sign, num or "1", "%d" % a.denominator if a.denominator != 1 else "", den)
        else:
            t = sign + (frac_tex(a) if a != 1 or not fac else "") + fac
        parts.append(("+" if not t.startswith("-") and parts else "") + t)
    return "".join(parts) or "0"


def diagrams_table(terms, figures):
    """The body of the table of the integrals of d1: every integral of the pieces of relative order t of the regrouped list
    (data/d2-terms-d3.json.xz), by group (piece), with its glyph (figures/diagrams.mp, drawn by theories/drawgraph.py
    from the identifier; page k for row k), the symbol and the definition of TABLE2 in one column, its coefficient in the piece at
    the paper's counterterm, its value (the int* macros) and the equation and value of Ref. MPR where it gives them.
    The constant of a piece (the empty graph) and the integrals whose coefficient vanishes at that counterterm (the
    tadpoles int H and int H_T, whose coefficients are multiples of cb1) are left out."""
    from termio import term_id
    comp = {c["id"]: c for c in terms["components"]}
    rules = DG.load_rules()
    rows, pages, k = [], [], 0
    rows.append("% generated/diagramstable.tex -- body of the table of the integrals of d1 (the integrals of relative order t, by piece).")
    rows.append("% WRITTEN BY instanton/paper.py (make -C instanton) from data/d2-terms-d3.json.xz (the regrouped list), the")
    rows.append("% symbols and definitions of paper.py TABLE2 and the values of generated/values.tex: do not edit by hand.")
    rows.append("% The glyphs are the pages of figures/diagrams.pdf, drawn by theories/drawgraph.py from the identifiers (page = row).")
    count = 0
    for piece, title in TABLE2_PIECES:
        entries = []
        for poly, ids, sub in terms["pieces"][piece]:
            if not ids:                       # the constant of the piece (no integral)
                continue
            assert len(ids) == 1, (piece, ids)
            c = comp[ids[0]]
            key = tuple(_tup_json(json.loads(c["key"])))
            ident = term_id(key, c["sub"])
            tex = coef_tex(poly)
            if ident == "[V=]" or tex == "0":
                continue
            entries.append((ident.count("T") + ident.count("HT"), ident, tex))
        rows.append("\\hline")
        rows.append("\\multicolumn{6}{c}{%s: %d integral%s}\\\\" % (title[0].upper() + title[1:], len(entries), "" if len(entries) == 1 else "s"))
        rows.append("\\hline")
        for _, ident, tex in sorted(entries):
            if ident not in TABLE2:
                raise SystemExit("paper.py: the integral %s of %s has no entry in TABLE2" % (ident, piece))
            sym, defn, macro, eq, val = TABLE2[ident]
            k += 1
            count += 1
            pages.append(DG.page(k, ID.from_text(ident), rules, names=False, comment="%d: %s (%s of %s)" % (k, ident, sym, piece),
                        centred="y"))
            rows.append("\\dgp{%d} & $%s$ & $%s$ & $\\%s$ & %s & %s\\\\" % (
                k, sym + "=" + defn if defn else sym, tex, macro, eq if eq.startswith("$") else ("%s" % eq if eq else ""), ("$%s$" % val) if val else ""))
    # the rows that are not integrals of the list, in a section of their own: the closed form that enters X through
    # K_P and the constant, compared with MPR (drawn from TABLE2_CLOSED), and the totals of the first two pieces
    k += 1
    pages.append(DG.page(k, ID.from_text(TABLE2_CLOSED), rules, names=False,
                         comment="%d: %s (the closed form of X1, not an integral of the list)" % (k, TABLE2_CLOSED),
                         centred="y"))
    rows.append("\\hline")
    rows.append("\\multicolumn{6}{c}{The closed form of Eqs.~\\eqref{the closed forms} and the totals $X$ and $T_1$}\\\\")
    rows.append("\\hline")
    rows.append("\\dgp{%d} & $\\iint\\Delta\\Phi L\\Delta\\Phi=-3\\Acal/4$ & --- & "
                "$\\intLapLLap$ & (107c) & $%s(1)$\\\\" % (k, MPR_LAPLAP))
    rows.append(" & $X$, Eq.~\\eqref{the formula of X} & & $\\intX$ & &\\\\")
    rows.append(" & $T_1$, Eq.~\\eqref{the formula of T1} & & $\\intTone$ & &\\\\")
    head = ("diagrams.mp -- WRITTEN BY instanton/paper.py (diagrams_table, through theories/drawgraph.py) from the identifiers of\n"
            "the integrals of relative order t of the regrouped list (data/d2-terms-d3.json.xz) and the glyphs table of\n"
            "theories/instanton-ON.json with its companion: do not edit by hand.  the table of the integrals of d1 of the large-order paper:\n"
            "page k is the glyph of the k-th row with a graph (the closed form of X last).  Composite lines (the subtracted sunsets Y, R) are drawn as their lines side by\n"
            "side; a one-point weight M.a.b.c as an open dot with the weight beside it.  Glyph k is written to\n"
            "diagrams-k.eps; the paper's Makefile converts them and merges them into the pages of diagrams.pdf:\n"
            "MPINPUTS=../../feyncad: mpost -tex=latex diagrams.mp")
    IN.write_text(os.path.join(figures, "diagrams.mp"), DG.document(pages, rules, head))
    return "\n".join(rows) + "\n", count


def _tup_json(x):
    return tuple(_tup_json(y) for y in x) if isinstance(x, list) else x


# ----------------------------------------------------------------------------------- the second and third corrections
FN = (("beta", "Beta"), ("eta_phi2", "Etaphi"), ("eta", "Eta"))
D4EXP = {"beta": 1, "eta_phi2": 1, "eta": 2}   # d4 in the table of d1 to d4 and in the text: in units of 10^D4EXP, as integers
KP = ("12", "15", "20", "30", "60")         # the orders at which refit.py evaluates the continuations


def upto(x, n):
    """x rounded up to n decimals"""
    return format(dec(x).quantize(Dd(1).scaleb(-n), ROUND_CEILING), "f")


def with_err_int(v, e):
    """v(u): u = e rounded up to an integer, v rounded to an integer"""
    return "%s(%d)" % (fixed(v, 0), int(dec(e).to_integral_value(ROUND_CEILING)))


def of_six(env):
    """the continuations of an envelope with a maximum, as text: 'all six', 'three of the six' or 'none of the six'"""
    assert env["total"] == 6
    return "all six" if env["with_max"] == 6 else "none of the six" if env["with_max"] == 0 else \
        "%s of the six" % DIGITS[env["with_max"]]


def sig(x, n=2):
    """x to n significant digits, with its sign"""
    return signed(x, max(0, n - 1 - dec(x).adjusted()))


def d2of(d2, N, key):
    """d2 (delta-delta gauge, the more precise, as d3 and d4) and its error"""
    e = d2["d2"][str(N)][key]
    return e["dd"][0], e["dd"][1]


def d3of(d3, N, f, test=False):
    """d3 (delta-delta gauge) and its error, the offset's included"""
    e = d3["N"][str(N)]["dd"]["d3_test" if test else "d3"][f]
    return e["value"], e["error_total"]


def gpu_runs():
    """{list: (samples, device seconds)} of the stored GPU runs"""
    out = {}
    for name in ("multipoint", "low"):
        n = t = 0.0
        with lzma.open(IN.data_path("d3-gpu-%s.txt.xz" % name), "rt") as fh:
            for line in fh:
                p = line.split()
                if len(p) == 21 and not p[0].startswith("#"):
                    n += float(p[5])
                    t += float(p[19])
        out[name] = (n, t)
    return out


def kspan_int(x):
    return None if x is None else kspan(x)


def d4of(d4, N, f):
    """d4 (delta-delta gauge, with the measured kernel-table correction) and its error: statistical, from the w^(3),
    from the leaf tables and from the correction of the kernel table"""
    e = d4["d4"][f]["dd"][N]
    assert e["table_applied"]
    return e["value"], (e["stat"] ** 2 + e["err_w3"] ** 2 + e["leaf"] ** 2 + e["table_err"] ** 2) ** 0.5


def pert_sensitivity(d4):
    """the perturbative input of d3 and d4 (the RG functions from the vertex functions), through higher/sens4.py's engine with the orders and P of
    the assembly (ledger/orders.json): {'err': the largest change of d4 (FN, N = 0..4) when each coefficient of the
    RG functions that enters (series/generated/coefficients.json) moves by its error, the changes added in quadrature;
    'ratio': the largest of that change over the error of d4 (d4of); 'more': the largest change of d3 and d4 with two
    more orders of the RG functions and of the series (check_P), which must be zero}.  The w's are those of the
    assembly (w^(1), w^(2) of generated/d2-d3.json, gd; w^(3) of data/d3-leaf-d3.json, dd; w^(4) = 0): d4 is affine
    in them, so that its sensitivity to the input does not depend on them at this precision"""
    import copy
    import sens4 as S4
    eng = IN.load_json(os.path.join(IN.HERE, "ledger", "orders.json"))["parts"]["d4"]["assembly"]["engine"]
    d2 = IN.load_json(IN.generated_path("d2-d3.json"))
    d3 = IN.load_json(os.path.join(IN.HERE, "data", "d3-leaf-d3.json"))
    sym = d2["constants"]
    js0 = IN.coefficients()
    keep = IN.coefficients
    err, ratio, more = 0.0, 0.0, 0.0
    try:
        for N in range(5):
            w = {x: list(d2["N"][str(N)]["gd"]["w"][x][:3]) + [d3["N"][str(N)]["dd"]["w3"][x][0], 0.0]
                 for x in S4.WS}
            e0 = S4.engine(N, w, sym, eng["P"], eng["orders"])
            e2 = S4.engine(N, w, sym, eng["check_P"], {k: v + 2 for k, v in eng["orders"].items()})
            more = max([more] + [abs(e2[k][j] - e0[k][j]) for k in e0 for j in (2, 3)])
            var = {f: 0.0 for f, _ in FN}
            for f in eng["orders"]:
                for n in range(1, eng["orders"][f] + 1):
                    c = js0["coefficients"][f].get(str(n))
                    if c is None or not c["N"][str(N)][1]:
                        continue
                    js = copy.deepcopy(js0)
                    v = js["coefficients"][f][str(n)]["N"][str(N)]
                    v[0] += v[1]
                    IN.coefficients = lambda js=js: js
                    e1 = S4.engine(N, w, sym, eng["P"], eng["orders"])
                    IN.coefficients = keep
                    for g, _ in FN:
                        var[g] += (e1[g + "_paper"][3] - e0[g + "_paper"][3]) ** 2
            for g, _ in FN:
                s = math.sqrt(var[g])
                err, ratio = max(err, s), max(ratio, s / d4of(d4, N, g)[1])
    finally:
        IN.coefficients = keep
    return {"err": err, "ratio": ratio, "more": more}


def gauge_combination(d4, nd3):
    """the combination of the two translation gauges, x = d(dd) + c [d(gd) - d(dd)], whose expectation is that of
    d(dd) since d(dd) - d(gd) vanishes, with the c of least variance, c = (V_dd - C_dg) / V_diff: for d4 (data/d4-d3.json)
    V_dd and V_gd the variances of each gauge's statistical, lower-order and table errors (stat, err_w3, table_err),
    V_diff that of their difference (gauge_check: the three terms of the difference, from the same samples), C_dg =
    (V_dd + V_gd - V_diff) / 2, the leaf-table bounds combined linearly, (1 - c) leaf_dd + c leaf_gd; for d3
    (data/d3-leaf-d3.json) its errors as d3of forms them (the offset's included) and that of its gauge check.  Per
    function and N: c, the value, its error (as d4of forms it, the combination's variance V_dd - (V_dd - C_dg)^2 /
    V_diff), the delta gauge's error and their ratio; and per function the single c of least summed relative variance
    over N, with the loss it costs"""
    out = {"d4": {}, "d3": {}}
    for f, _ in FN:
        rows = []
        for N in range(5):
            a, b = d4["d4"][f]["dd"][N], d4["d4"][f]["gd"][N]
            Vd = a["stat"] ** 2 + a["err_w3"] ** 2 + a["table_err"] ** 2
            Vg = b["stat"] ** 2 + b["err_w3"] ** 2 + b["table_err"] ** 2
            Vx = d4["gauge_check"][f][N]["error"] ** 2
            rows.append(dict(vd=a["value"], vg=b["value"], Vd=Vd, Vg=Vg, Vx=Vx, Cdg=(Vd + Vg - Vx) / 2,
                             ld=a["leaf"], lg=b["leaf"]))
        out["d4"][f] = rows
    for f, _ in FN:
        rows = []
        for N in range(5):
            a, b = nd3["N"][str(N)]["dd"]["d3"][f], nd3["N"][str(N)]["gd"]["d3"][f]
            Vd, Vg = a["error_total"] ** 2, b["error_total"] ** 2
            Vx = nd3["N"][str(N)]["gauge_check"][f]["error"] ** 2
            rows.append(dict(vd=a["value"], vg=b["value"], Vd=Vd, Vg=Vg, Vx=Vx, Cdg=(Vd + Vg - Vx) / 2, ld=0.0,
                             lg=0.0))
        out["d3"][f] = rows

    def at(r, c):
        V = r["Vd"] - 2 * c * (r["Vd"] - r["Cdg"]) + c * c * r["Vx"]
        lf = (1 - c) * r["ld"] + c * r["lg"]
        return r["vd"] + c * (r["vg"] - r["vd"]), math.sqrt(max(V, 0.0) + lf * lf)
    res = {}
    for t, D in out.items():
        res[t] = {}
        for f, rows in D.items():
            cs = [(r["Vd"] - r["Cdg"]) / r["Vx"] for r in rows]
            cf = sum((r["Vd"] - r["Cdg"]) / r["Vd"] for r in rows) / sum(r["Vx"] / r["Vd"] for r in rows)
            e0 = [math.sqrt(r["Vd"] + r["ld"] ** 2) for r in rows]
            one = [at(r, c) for r, c in zip(rows, cs)]
            per = [at(r, cf) for r in rows]
            res[t][f] = dict(c=cs, value=[x[0] for x in one], error=[x[1] for x in one], error_dd=e0,
                             factor=[e / x[1] for e, x in zip(e0, one)], c_function=cf,
                             value_function=[x[0] for x in per], error_function=[x[1] for x in per],
                             loss_function=max(p[1] / x[1] - 1 for p, x in zip(per, one)))
    return res


def combination(gc, d4):
    """the macros and the table of the combined gauges (the results on d1 to d4) of the combination of the two gauges (gauge_combination): d4 so
    combined with a single c per function (that of least variance summed over N relative to the delta gauge's), in the
    units of the table of d1 to d4, with the factors by which its errors are smaller than those of the delta gauge; c; the
    largest gain that a c per function and N would add; d4(eta) at N = 0 to 3 in standard deviations; the gain for d3"""
    M = Macros()
    M.comment("the results on d1 to d4, the table of the combined gauges: the combination of the two gauges, d(dd) + c [d(gd) - d(dd)], c of least")
    M.comment("variance per function (instanton/paper.py, gauge_combination; check L8)")
    g4, g3 = gc["d4"], gc["d3"]
    fac = {t: {f: [e0 / e for e0, e in zip(g[f]["error_dd"], g[f]["error_function"])] for f, _ in FN}
           for t, g in (("d4", g4), ("d3", g3))}
    for f, tag in FN:
        M.add("twoGauge%sC" % tag, signed(g4[f]["c_function"], 2), "d4(%s): the gamma of least variance" % f)
        M.add("twoGauge%sFactor" % tag, "%s%s%s" % (fixed(min(fac["d4"][f]), 2), DASH, fixed(max(fac["d4"][f]), 2)),
              "d4(%s): the error of the delta gauge over that of the combination, N = 0..4, range" % f)
    z = [g4["eta"]["value_function"][N] / g4["eta"]["error_function"][N] for N in range(5)]
    assert all(z[N] < -2.5 for N in (0, 1, 2, 3)) and abs(z[4]) < 1.5
    M.add("twoGaugeEtaSigma", "%s to %s" % (fixed(math.floor(10 * min(-z[N] for N in (0, 1, 2, 3))) / 10, 1),
                                         fixed(math.floor(10 * max(-z[N] for N in (0, 1, 2, 3))) / 10, 1)),
          "d4(eta) combined, N = 0..3: its negative value in standard deviations, range, rounded down")
    M.add("twoGaugeEtaSigmaOther", upto(abs(z[4]), 1), "d4(eta) combined, N = 4: |value| / error, rounded up")
    M.add("twoGaugeThreeFactor", "%s%s%s" % (fixed(min(x for f, _ in FN for x in fac["d3"][f]), 2), DASH,
                                           fixed(max(x for f, _ in FN for x in fac["d3"][f]), 2)),
          "d3: the error of the delta gauge over that of the combination (a c per function), range over the "
          "functions and N")
    M.add("twoGaugeLoss", upto(100 * max(g4[f]["loss_function"] for f, _ in FN), 1),
          "d4: what a c per function and N would lower the errors by, at most, per cent")
    head = ["% generated/combtable.tex -- body of the table of the combined gauges: d4 with the two gauges combined, d(dd) + c [d(gd) "
            "- d(dd)],",
            "% c of least variance per function, divided by 10 (beta, eta_phi2) or 100 (eta) as in the table of d1 to d4, and "
            "the factor",
            "% by which its error is smaller than that of the delta gauge.  WRITTEN BY instanton/paper.py (make -C "
            "instanton) from",
            "% data/d4-d3.json: do not edit by hand."]
    rows = []
    for N in range(5):
        cells = ["%d" % N]
        for f, _ in FN:
            s = 10 ** D4EXP[f]
            cells += ["$%s$" % with_err_int(g4[f]["value_function"][N] / s, g4[f]["error_function"][N] / s),
                      "%s" % fixed(fac["d4"][f][N], 2)]
        rows.append(" & ".join(cells) + "\\\\")
    return M.text(), "\n".join(head + rows) + "\n"


def higher(d2, d3, nd3, d4, runs, tabrun, lruns, refit, gpu, ncomp, tab, gauges, fits):
    """d3 is the first computation (every integral sampled whole, generated/d3-d3.json), nd3 the primary one (leaf
    tables, data/d3-leaf-d3.json), d4 (data/d4-d3.json, its kernel-table correction measured, data/d4-tab-run.json),
    runs the record of the leaf route (data/d34-leaf-runs.json: the counts of integrals, one-point factors and MPFs),
    lruns the contributions of the instanton ledger compared (generated/instanton-runs.json, every part)"""
    M = Macros()
    M.comment("the evaluation in d = 3 and the results on d1 to d4: the second, third and fourth corrections (instanton/generated/{d2-d3,d3-d3,refit-d3,d3-gauges}.json,")
    M.comment("data/d3-leaf-d3.json, data/d4-d3.json, data/d4-tab-run.json, data/d34-leaf-runs.json, the stored GPU runs")
    M.comment("instanton/data/d3-gpu-*.txt.xz, the correction of their table d3-gpu-table.txt.xz and the regrouped term list")
    M.comment("data/d2-terms-d3.json.xz)")
    M.add("dTwoQuad", "%d" % ncomp[0], "d2: the integrals by deterministic quadrature")
    M.add("dTwoMulti", "%d" % ncomp[1], "d2: the multi-point integrals of X2, by the tropical sampler on a GPU")
    mp = d2["multipoint"].values()
    M.add("dTwoRep", "%d" % min(b["replicas"] for b in mp), "d2: the replicas of every multi-point integral")
    M.add("dTwoGpuSamples", sci(sum(b["samples"] for b in mp)), "d2: the samples of the multi-point integrals")
    M.add("dTwoGpuMinutes", fixed(sum(b["device_s"] for b in mp) / 60, 1),
          "d2: the minutes of device time of the multi-point integrals")
    mc = d2["multipoint_check"]
    for g in ("dd", "gd"):
        M.add("dTwoQmcChi%s" % g.capitalize(), fixed(mc["chi2"][g], 1),
              "d2: chi^2 of the multi-point integrals, sampler - lattice Monte Carlo (h = 0.025), gauge %s" % g)
    M.add("dTwoQmcPull", upto(mc["max_pull"], 1), "d2: the largest |pull| of a multi-point integral, sampler - lattice")
    rows = [e for r in d2["d2"].values() for e in r.values()]
    M.add("dTwoQmcDtwo", upto(max(abs(e["pull_qmc_h025"][g]) for e in rows for g in ("gd", "dd")), 1),
          "d2: the largest |pull| of d2 with the lattice values (h = 0.025) against d2, N = 0..4, both gauges")
    M.add("dTwoTableShift", span([e["qmc_table_shift"][g] for e in rows for g in ("gd", "dd")], 4),
          "d2: its change from the h = 0.025 to the h = 0.0125 table, from the lattice values at the same points")
    M.add("dTwoTableAgree", bound(max(abs(e["gpu_table_d1"][g] - e["qmc_table_shift"][g]) for e in rows
                                      for g in ("gd", "dd"))),
          "d2: the same change from the sampler (D1) minus that from the lattice values, largest |difference|")
    # the correction of the table of the propagators (data/d3-gpu-table.txt.xz, applied by d2.py and d3.py)
    M.add("tabRep", "%d" % min(x["R"] for x in tab["integrals"].values()), "table: the replicas of every integral")
    o = TC.orders(tab, TC.r2)
    M.add("tabOrder", span([TC.order(o["other", g][0]) for g in ("dd", "gd")], 2),
          "table: the order p (D2/D1 = 2^-p, least squares) of the integrals without (x_i - x_j)^2, both gauges")
    M.add("tabOrderRtwo", span([TC.order(o["r2", g][0]) for g in ("dd", "gd")], 1),
          "table: the same for the integrals with (x_i - x_j)^2")
    M.add("tabAngular", bound(max(abs(v) for v in TC.angular(tab, lambda x: x["class"]).values())),
          "table: Da/D1 (least squares) of every class of integrals, both gauges: bound")
    t2 = [e["table"][g] for e in rows for g in ("dd", "gd")]
    M.add("tabdTwoDd", span([e["table"]["dd"][0] for e in rows], 4), "table: the change of d2(dd), N = 0..4, five functions")
    M.add("tabdTwoGd", span([e["table"]["gd"][0] for e in rows], 4), "table: the change of d2(gd), N = 0..4, five functions")
    M.add("tabdTwoFrac", upto(max(abs(e["table"][g][0]) / e[g][1] for e in rows for g in ("gd", "dd")), 1),
          "table: the change of d2 in units of its error, largest")
    assert all(abs(x[0]) > 10 * x[1] for x in t2)
    t3 = [(f, nd3["N"][str(N)][g]["d3"][f]) for N in range(5) for g in ("dd", "gd") for f, _ in FN]
    M.add("tabdThree", upto(max(abs(e["table"]["total"]) for f, e in t3 if f != "eta"), 2),
          "table: the largest |change| of d3 (integrals and offset), beta and eta_phi2, N = 0..4, both gauges")
    M.add("tabdThreeEta", upto(max(abs(e["table"]["total"]) for f, e in t3 if f == "eta"), 1), "the same for eta")
    M.add("tabdThreeFrac", upto(max(abs(e["table"]["total"]) / e["error_total"] for f, e in t3), 2),
          "table: the change of d3 in units of its error, largest")
    M.add("tabOrderFour", bound(max(abs(e["table"]["order4"]) for f, e in t3 if f != "eta")),
          "table: |the change of d3| that Richardson at order 4 (for alpha' h^4 alone) would make, beta and eta_phi2: bound")
    M.add("tabOrderFourEta", bound(max(abs(e["table"]["order4"]) for f, e in t3 if f == "eta")), "the same for eta")
    M.add("tabOrderFourFrac", bound(max(abs(e["table"]["order4"]) / e["error_total"] for f, e in t3)),
          "the same in units of the error of d3, largest: bound")
    st = d3["stats"]
    M.add("dThreeMulti", "%d" % st["multipoint"]["integrals"], "d3: the multi-point integrals on the GPUs")
    M.add("dThreeLow", "%d" % st["low"]["integrals"], "d3: the low-point integrals on the GPUs")
    M.add("dThreeInt", "%d" % (st["multipoint"]["integrals"] + st["low"]["integrals"]), "d3: the integrals on the GPUs")
    reps = {r for s in st.values() for r, _ in s["replicas"]}
    M.add("dThreeRep", "%d" % min(reps), "d3: the replicas of every integral")
    ns, ts = sum(v[0] for v in gpu.values()), sum(v[1] for v in gpu.values())
    M.add("gpuSamples", sci(ns), "d3: the samples of the GPU runs")
    M.add("gpuHours", fixed(ts / 3600, 0), "d3: the device hours of the GPU runs")
    M.add("gpuHoursMulti", fixed(gpu["multipoint"][1] / 3600, 1), "d3: the device hours of the multi-point runs")
    M.add("gpuHoursLow", fixed(gpu["low"][1] / 3600, 1), "d3: the device hours of the low-point runs")
    M.add("gpuRate", sci(ns / ts), "d3: the mean sampling rate of one GPU (samples per second of device time)")
    M.add("errdTwo", bound(max(max(e["gd"][1], e["dd"][1]) for r in d2["d2"].values() for e in r.values())),
          "bound of the errors of d2, N = 0..4, both gauges")
    # the free energy (free_energy, X3 from the ledger): d_2, d_3 at N = 1 in the text, every N in the table of the free energy; the
    # gauge tests
    fe = free_energy(d2, nd3)
    M.add("FreeDTwoNone", with_err(*fe[1]["d2"]), "d_2 of the free energy (three loops), N = 1, delta gauge")
    M.add("FreeDThreeNone", with_err(*fe[1]["d3"]), "d_3 of the free energy (four loops), N = 1, delta gauge")
    M.add("FreeDTwoGaugeSigma", upto(max(fe[N]["sig2"] for N in range(5)), 1),
          "|d_2(dd) - d_2(gd)| of the free energy in units of its error, N = 0..4, largest")
    M.add("FreeDThreeGaugeSigma", upto(max(fe[N]["sig3"] for N in range(5)), 1),
          "|X3(dd) - X3(gd)| in units of its error, N = 0..4, largest")
    gdiff = [e["gauge_diff"] for r in d2["d2"].values() for e in r.values()]
    M.add("dTwoGaugeDiff", span([-g[0] for g in gdiff], 4), "d2(dd) - d2(gd), N = 0..4, five functions")
    M.add("dTwoGaugeSigma", upto(max(abs(g[0]) / g[1] for g in gdiff), 1),
          "|d2(dd) - d2(gd)| in units of its error (the replica scatter of the differences), largest")
    eq = [d2["N"][str(N)][g]["d"][k]["d2_err_quad"] for N in range(5) for g in ("gd", "dd") for k in d2["N"]["0"]["gd"]["d"]]
    em = [d2["N"][str(N)][g]["d"][k]["d2_err_mc"] for N in range(5) for g in ("gd", "dd") for k in d2["N"]["0"]["gd"]["d"]]
    M.add("errdTwoQuad", bound(max(eq)), "d2: bound of the error from the quadrature, N = 0..4, both gauges")
    M.add("errdTwoMC", "%s%s%s" % (fixed(min(em), 4), DASH, fixed(max(em), 4)),
          "d2: the error from the 11 multi-point integrals, range over N = 0..4, both gauges and the functions")
    gc = [nd3["N"][str(N)]["gauge_check"][f] for N in range(5) for f, _ in FN]
    M.add("dThreeGaugeSigma", upto(max(abs(g["value"]) / g["error"] for g in gc), 1),
          "d3(dd) - d3(gd) in units of its error, largest over the functions and N")
    gc1 = [d3["N"][str(N)]["gauge_check"][f] for N in range(5) for f, _ in FN]
    M.add("dThreeFirstGaugeSigma", upto(max(abs(g["value"]) / g["error"] for g in gc1), 1),
          "the same for the first computation of d3 (every integral sampled whole)")
    sh = [abs(nd3["N"][str(N)]["dd"]["d3"][f]["parts"][p][0] - nd3["N"][str(N)]["gd"]["d3"][f]["parts"][p][0])
          for N in range(5) for f, _ in FN for p in ("multipoint", "low")]
    M.add("dThreePartShift", fixed(max(sh), 0), "the largest change of a part of d3 between the two gauges")
    ge = [nd3["N"][str(N)]["gauge_check"]["eta"] for N in range(5)]
    # the text: consistent with zero at every N (check L8)
    assert all(abs(g["value"]) < 2 * g["error"] for g in ge)
    M.add("etaGaugeDiffs", ", ".join(with_err_sig(g["value"], g["error"], 2) for g in ge),
          "d3(eta): dd - gd with its error (two digits), N = 0..4 (all within two errors of zero: check L8)")
    M.add("etaGaugeSigma", upto(max(abs(g["value"]) / g["error"] for g in ge), 1),
          "the same in units of its error, largest over N = 0..4, rounded up")
    for g in ("dd", "gd"):
        M.add("dThreeEta%sAll" % (g.upper()[0] + g[1]),
              ", ".join(with_err(nd3["N"][str(N)][g]["d3"]["eta"]["value"],
                                 nd3["N"][str(N)][g]["d3"]["eta"]["error_total"]) for N in range(5)),
              "d3(eta) in the %s gauge with its error, N = 0..4" % ("delta" if g == "dd" else "Gaussian"))
    # the bound on the order of the quadrature of the radial tables (the leaf tables, ledger-assemble.py's
    # leaf_systematic: the one-point integrals against a second variant and rel_leaf times sum |c I| of the units with
    # tables, as d4's term "leaf"), which the errors of d3 leave out and those of d4 (d4of) include: in units of the
    # error of d3 (d3of), delta gauge, every function and N; for eta also by how much it would add in quadrature
    LS = nd3["d3asm"]["leaf_systematic"]
    lr = {(f, N): (LS["onept"][f]["dd"][N] + LS["units"][f]["dd"][N]) / d3of(nd3, N, f)[1] for f, _ in FN
          for N in range(5)}
    assert all(d4["d4"][f]["dd"][N]["leaf"] > 0 for f, _ in FN for N in range(5))
    M.add("dThreeLeafLow", fixed(100 * min(lr.values()), 0),
          "the leaf-table bound left out of the errors of d3, over the error of d3, smallest over the functions and N "
          "(dd), per cent")
    M.add("dThreeLeafHigh", fixed(100 * max(lr.values()), 0), "the same, largest")
    qe = [100 * (math.hypot(1, lr["eta", N]) - 1) for N in range(5)]
    M.add("dThreeLeafEtaLow", fixed(min(qe), 0), "for eta: by how much it would raise the error of d3 in quadrature, "
          "smallest over N (dd), per cent")
    M.add("dThreeLeafEtaHigh", fixed(max(qe), 0), "the same, largest")
    pb = nd3["N"]["1"]
    for g in ("dd", "gd"):
        for p, tag in (("multipoint", "Multi"), ("low", "Low"), ("det", "Det")):
            M.add("partBeta%s%s" % (tag, g.upper()[0] + g[1]), signed(pb[g]["d3"]["beta"]["parts"][p][0], 0),
                  "the %s part of d3(beta), N = 1, %s gauge" % (p, g))
    M.add("partBetaOffset", signed(pb["offset"]["beta"], 0),
          "d3(beta) at the third-order pieces = 0 (the offset), N = 1, the same in both gauges")
    # the same in both gauges to far below the unit in which the text quotes it; the parts and each gauge's offset add
    # up to d3 (the rest, about 1e-4: the correction of the table in the offset and the rounding of the sensitivities)
    assert abs(pb["dd"]["offset"]["beta"] - pb["gd"]["offset"]["beta"]) < 1e-2
    assert all(abs(pb[g]["d3"]["beta"]["value"] - pb[g]["offset"]["beta"]
                   - sum(pb[g]["d3"]["beta"]["parts"][p][0] for p in ("multipoint", "low", "det"))) < 1e-2
               for g in ("dd", "gd"))
    for f, tag in FN:
        v, e = d2of(d2, 1, f + "_paper")
        M.add("dTwo%sNone" % tag, with_err(v, e), "d2(%s), N = 1" % f)
        v, e = d3of(nd3, 1, f)
        M.add("dThree%sNone" % tag, with_err(v, e), "d3(%s), N = 1" % f)
    # the recomputed d3 against the first computation (independent samples, the same kernel-table corrections)
    pulls = [(d3of(nd3, N, f)[0] - d3of(d3, N, f)[0]) / (d3of(nd3, N, f)[1] ** 2 + d3of(d3, N, f)[1] ** 2) ** 0.5
             for f, _ in FN for N in range(5)]
    M.add("dThreeFirstPull", upto(max(abs(p) for p in pulls), 1),
          "|d3 - d3(first computation)| in units of the error of the difference, largest, delta-delta gauge")
    eg = lambda d, N, f: (d["N"][str(N)]["gd"]["d3"][f]["value"], d["N"][str(N)]["gd"]["d3"][f]["error_total"])
    pulls = [(eg(nd3, N, f)[0] - eg(d3, N, f)[0]) / math.hypot(eg(nd3, N, f)[1], eg(d3, N, f)[1])
             for f, _ in FN for N in range(5)]
    M.add("dThreeFirstPullGd", upto(max(abs(p) for p in pulls), 1), "the same in the Gaussian gauge")
    gain = [d3of(d3, N, f)[1] / d3of(nd3, N, f)[1] for f, _ in FN for N in range(5)]
    M.add("dThreeGain", "%s%s%s" % (fixed(min(gain), 1), DASH, fixed(max(gain), 1)),
          "the error of the first computation of d3 over that of the recomputed one, range")
    # the production with the leaf tables (data/d34-leaf-runs.json, d3-leaf-d3.json, d4-d3.json)
    P3, P4 = runs["parts"]["d3"], runs["parts"]["d4"]
    M.add("leafThreeOnept", "%d" % P3["integrals"]["onept"], "d3, leaf route: the integrals reduced to one point")
    M.add("leafThreeReduced", "%d" % P3["integrals"]["reduced"], "d3, leaf route: the integrals with a smaller MPF")
    M.add("leafThreeUnchanged", "%d" % P3["integrals"]["unchanged"], "d3, leaf route: the integrals without a leaf")
    M.add("leafThreeUnits", "%d" % P3["units"], "d3, leaf route: the distinct MPFs sampled on the GPUs")
    M.add("leafFourInt", "%d" % P4["integrals"]["all"], "d4: the integrals of the regrouped list")
    M.add("leafFourUnits", "%d" % P4["integrals"]["units"], "d4: the distinct MPFs sampled on the GPUs")
    M.add("leafFourOnept", "%d" % P4["integrals"]["onept"], "d4: the one-point integrals (leaf tables)")
    M.add("leafFourProducts", "%d" % P4["integrals"]["products"], "d4: the integrals that are products of two factors")
    # the instanton ledger (generated/instanton-runs.json, by ledger-assemble.py --runs: per part its contributions as
    # the manifest records them and every pair of contributions compared on the MPFs they share)
    LP = lruns["parts"]
    CS = [(part, c) for part in sorted(LP) for c in LP[part]["contributions"]]
    assert all(c["complete"] and j["selftest_fail"] == 0 and j["refcheck_fail"] == 0 and j["exit"] == 0
               for part, c in CS for j in c["jobs"])
    M.add("ledgerContribs", "%d" % len(CS), "the ledger: its contributions, every part")
    M.add("ledgerSamples", sci(sum(c["samples"] for part, c in CS)), "the ledger: the samples of all its contributions")
    M.add("ledgerHours", fixed(sum(c["device_s"] for part, c in CS) / 3600, 0),
          "the ledger: the device hours of all its contributions (H200)")
    # the MPFs of the cured parts (instanton/ledger/README.md, 'Cured parts') have the replicas of their contributions
    CP = [c for P in orders_parts().values() if P["kind"] == "cured" for c in P["contributions"]]
    M.add("ledgerRepMin", "%d" % min([sum(c["reps"] for c in LP[p]["contributions"] if c["coverage"] == "all")
                                      for p in LP] + [c["reps"] for c in CP]),
          "the ledger: the replicas every MPF has at least (from the contributions that cover a whole part, those of "
          "the cured parts included)")
    M.add("ledgerMultiUnits", "%d" % sum(LP[p]["units_multi"] for p in LP),
          "the ledger: the MPFs covered by more than one contribution")
    M.add("ledgerSelftest", "%d" % sum(j["selftest_pass"] for part, c in CS for j in c["jobs"]),
          "the classes of the start-up self-tests of all the contributions, all passed")
    chi = [x["chi2"] / x["n"] for p in LP for c in LP[p]["compare"].values() for x in c["pulls"].values()]
    M.add("ledgerChi", "%s%s%s" % (fixed(min(chi), 2), DASH, fixed(max(chi), 2)),
          "the pairs of contributions on the MPFs they share: chi^2 / n of the pulls of their estimates, both gauges")
    R4 = LP["d4"]
    # (a difference with error 0 is one of a function that does not depend on the MPFs the pair shares: value 0)
    M.add("ledgerDiffSigma", upto(max(abs(v) / e for c in R4["compare"].values() for f, _ in FN for g in ("dd", "gd")
                                     for v, e in c["diff"][f][g] if e > 0 or v != 0), 1),
          "the pairs of contributions of d4: |the gradient-weighted difference of d4 on the MPFs they share| over its "
          "error, largest over the three functions, N = 0..4 and both gauges")
    # d4, with the measured correction of the kernel table
    for f, tag in FN:
        v, e = d4of(d4, 1, f)
        u = 10 ** D4EXP[f]
        M.add("dFour%sNone" % tag, with_err_int(v / u, e / u),
              "d4(%s) / %d, N = 1 (the units of the table of d1 to d4)" % (f, u))
    err = [d4of(d4, N, "eta")[1] for N in range(5)]
    M.add("dFourEtaErr", "%s%s%s" % (fixed(min(err), 0), DASH, fixed(max(err), 0)),
          "the error of d4(eta), N = 0..4")
    # the perturbative input (the RG functions from the vertex functions): two more orders change nothing, and its errors move d4 by little
    ps = pert_sensitivity(d4)
    if ps["more"] != 0.0:
        raise SystemExit("paper.py: two more orders of the perturbative input change d3 or d4 by %.1e: the paper says "
                         "they do not change" % ps["more"])
    M.add("dFourPertErr", sci(ps["err"], 1, ROUND_CEILING),
          "d4: its largest change, N = 0..4 and the three functions, when each coefficient of the RG functions that "
          "enters moves by its error (in quadrature), rounded up")
    M.add("dFourPertRatio", pow10_above(ps["ratio"]),
          "the same over the error of d4: the smallest power of ten above its largest value")
    # the error budget of d4 at N = 1 according to the ledger (the split of the statistical variance by class of MPF,
    # its points and the factors (x_i - x_j)^2 or weights x^2, delta gauge, in ledger-assemble.py --runs) against the
    # total error of d4of()
    SP = R4["split"]["var"]
    for f, tag in FN:
        v, e = d4of(d4, 1, f)
        share = lambda cond: 100 * sum(x[1] for c, x in SP[f]["dd"].items() if cond(c)) / e ** 2
        M.add("dFourRelErr%sNone" % tag, fixed(100 * e / abs(v), 1 if f != "eta" else 0),
              "the relative error of d4(%s), N = 1, per cent" % f)
        M.add("splitLarge%sNone" % tag, fixed(share(lambda c: int(c[0]) >= 6), 0),
              "d4(%s), N = 1, delta gauge: the share of its variance (the total error squared) from the sampled MPFs "
              "of six to eight points, per cent" % f)
        M.add("splitEight%sNone" % tag, fixed(share(lambda c: c[0] == "8"), 0), "the same for those of eight points")
        M.add("splitSmall%sNone" % tag, fixed(share(lambda c: int(c[0]) < 6), 0),
              "the same for those of two to five points")
        if f == "eta":
            M.add("splitSpecialEtaNone", upto(share(lambda c: c[-1] in "rx"), 1),
                  "the same for those with factors (x_i - x_j)^2 or weights x^2 (among the above), per cent, rounded up")
            M.add("splitWthreeEtaNone", upto(100 * d4["d4"][f]["dd"][1]["err_w3"] ** 2 / e ** 2, 1),
                  "the same for the lower orders of the part fixed by them (err_w3: the third-order pieces through the "
                  "w^(3) and the products of the w^(4), X2, the quadrature), per cent, rounded up")
    g4 = [x for f, _ in FN for x in d4["gauge_check"][f]]
    M.add("dFourGaugeSigma", upto(max(abs(x["value"]) / x["error"] for x in g4), 1),
          "d4(dd) - d4(gd) in units of its error, largest over the functions and N")
    # d3 in the four Gaussian gauges of the translations (higher/gauges3.py, generated/d3-gauges.json; check L27)
    t = gauges["tests"]["products"]
    M.add("gaugeFourUnits", "%d" % sum(v for k, v in gauges["reduction"]["replayed"].items()),
          "d3, four gauges: the MPFs of degree >= 2 in lambda sampled again on the samples of the production")
    M.add("gaugeFourReduced", "%d" % gauges["reduced_units"]["units"],
          "d3, four gauges: the MPFs taken from their reduced forms, as in d3 (dd and gd from their cores)")
    M.add("gaugeFourPull", upto(t["max_pull"], 1), "d3, four gauges: the largest |pull| of the 45 differences")
    M.add("gaugeFourChi", fixed(t["chi2"], 1), "d3, four gauges: chi^2 of the 45 differences")
    M.add("gaugeFourDof", "%d" % t["dof"], "d3, four gauges: the independent directions of their covariance")
    M.add("gaugeFourDirPull", upto(t["max_pull_directions"], 1),
          "d3, four gauges: the largest |pull| of the precise directions (N-polynomial coefficients and others)")
    assert t["chi2"] <= t["chi2_95"]
    # the measured correction of the kernel table of d4 (data/d4-tab-run.json; applied in data/d4-d3.json)
    T4 = [d4["d4"][f][g][N] for f in ("beta", "eta_phi2") for g in ("dd", "gd") for N in range(5)]
    M.add("dFourTabMax", upto(max(abs(e["table"]) for e in T4), 1),
          "|the change of d4 by the correction of the kernel table|, largest, beta and eta_phi2, both gauges, rounded up")
    M.add("dFourTabErr", upto(max(e["table_err"] for e in T4), 1), "its error, largest, rounded up")
    M.add("dFourTabErrFrac", upto(100 * max(e["table_err"] / e["stat"] for e in T4), 1),
          "its error over the statistical error of d4, largest, per cent")
    M.add("dFourTabOrderFour", bound(max(abs(e["order4"]) for e in T4)),
          "the change that Richardson at order 4 (for alpha' h^4 alone) would make: bound")
    T4e = [d4["d4"]["eta"][g][N] for g in ("dd", "gd") for N in range(5)]
    M.add("dFourTabMaxEta", upto(max(abs(e["table"]) for e in T4e), 0), "the same for eta, both gauges, rounded up")
    M.add("dFourTabErrFracEta", upto(100 * max(e["table_err"] / e["stat"] for e in T4e), 1),
          "its error over the statistical error of d4(eta), largest, per cent")
    M.add("dFourTabOrderFourEta", bound(max(abs(e["order4"]) for e in T4e)), "the same as dFourTabOrderFour for eta")
    M.add("dFourTabOrderFourFrac", bound(max(abs(e["order4"]) / (e["stat"] ** 2 + e["err_w3"] ** 2 + e["leaf"] ** 2 +
                                                                  e["table_err"] ** 2) ** 0.5
                                             for f, _ in FN for g in ("dd", "gd") for e in d4["d4"][f][g])),
          "the same in units of the error of d4 (as d4of forms it, in each gauge), largest over the functions, N and "
          "gauges: bound")
    Gr = tabrun["groups"]
    M.add("dFourTabOrder", span([Gr["other|dd"]["p"], Gr["other|gd"]["p"]], 2),
          "the measured order of the table error, units without (x_i - x_j)^2 or x^2, both gauges")
    M.add("dFourTabOrderRtwo", span([Gr["r2/x2|dd"]["p"], Gr["r2/x2|gd"]["p"]], 2), "the same for those with them")
    M.add("dFourTabAngular", bound(max(abs(g["angular"]) for g in Gr.values())), "Da/D1 of the groups: bound")
    M.add("dFourTabRep", "%d" % tabrun["replicas"], "the replicas of the kernel-table run of d4")
    M.add("dFourTabSamples", sci(tabrun["samples_per_variant"]), "its samples per kernel table")
    M.add("dFourTabFlagged", "%d" % len(tabrun["flagged_classes"]),
          "the classes of MPFs whose measured order is not 4")
    err = [d4of(d4, N, f)[1] for f in ("beta", "eta_phi2") for N in range(5)]
    M.add("dFourErr", "%s%s%s" % (fixed(min(err), 0), DASH, fixed(max(err), 0)),
          "the error of d4, beta and eta_phi2, N = 0..4")
    off = [d4["d4"]["beta"]["dd"][N]["offset"] for N in range(5)]
    M.add("dFourOffsetBetaNthree", signed(off[3] / 10 ** D4EXP["beta"], 0),
          "d4(beta) at the fourth-order pieces = 0 (the part fixed by the lower orders) / 10, N = 3")
    M.add("dFourOffsetBetaNfour", signed(off[4] / 10 ** D4EXP["beta"], 0),
          "d4(beta) at the fourth-order pieces = 0 (the part fixed by the lower orders) / 10, N = 4")
    # the text: d4(eta) < 0 at N = 0..3 by dFourEtaSigmaMin to dFourEtaSigma standard deviations, compatible with
    # zero at N = 4 (check L8)
    z4 = [d4of(d4, N, "eta")[0] / d4of(d4, N, "eta")[1] for N in range(5)]
    assert [N for N in range(5) if z4[N] < -2.5] == [0, 1, 2, 3] and abs(z4[4]) < 1.5
    M.add("dFourEtaSigma", fixed(math.floor(10 * max(-z4[N] for N in (0, 1, 2, 3))) / 10, 1),
          "|d4(eta)| / its error, largest over N = 0..3, where d4(eta) < 0, rounded down")
    M.add("dFourEtaSigmaMin", fixed(math.floor(10 * min(-z4[N] for N in (0, 1, 2, 3))) / 10, 1),
          "|d4(eta)| / its error, smallest over N = 0..3, where d4(eta) < 0, rounded down")
    # the MPFs that vanish by symmetry, taken as zero (assembly.symmetry_zero; check L19)
    zr = d4["symmetry_zero"]
    M.add("zeroUnits", "%d" % zr["units"], "d4: the MPFs taken as zero by symmetry")
    M.add("zeroCores", "%d" % zr["cores"], "d4: the smaller MPFs of the rewritten ones taken as zero by symmetry")
    M.add("zeroChi", span([zr[g]["chi2_n"] for g in ("dd", "gd")], 2),
          "chi^2 / n of their sampled estimates against zero, the two gauges")
    M.add("zeroMaxPull", upto(max(zr[g]["max_z"] for g in ("dd", "gd")), 1),
          "the largest |pull| of their sampled estimates against zero, rounded up")
    M.add("dFourErrEtaNone", fixed(d4of(d4, 1, "eta")[1], 0), "the error of d4(eta), N = 1")
    M.add("dFourGaugeErr", "%d%s%d" % (round(min(x["error"] for f, _ in FN for x in d4["gauge_check"][f]), -1), DASH,
                                       round(max(x["error"] for f, _ in FN for x in d4["gauge_check"][f]), -1)),
          "the errors of d4(dd) - d4(gd), range over the functions and N, to tens")
    # the size of the corrections at k = 10, d = 3 and d = 1, beta, N = 1
    ds = [d2["d2"]["1"]["beta_paper"]["d1"], d2of(d2, 1, "beta_paper")[0], d3of(nd3, 1, "beta")[0], d4of(d4, 1, "beta")[0]]
    dx = refit["d1"]["beta N=1"]["d"]
    for j, w in enumerate(("One", "Two", "Three", "Four")):
        M.add("kTen%s" % w, signed(ds[j] / 10 ** (j + 1), 2), "d%d(beta)/k^%d at k = 10, d = 3, N = 1" % (j + 1, j + 1))
        M.add("kTenDone%s" % w, sig(dx[j] / 10 ** (j + 1)), "the same in d = 1 (exact)")
    t1 = [abs(refit["d1"]["%s N=%d" % (f, N)]["d"][2]) / 1000 for f, _ in FN for N in range(1, 5)]
    t3 = [abs(d3of(nd3, N, f)[0]) / 1000 for f, _ in FN for N in range(5)]
    M.add("kTenDoneThreeRange", "%s%s%s" % (sig(min(t1), 1)[1:], DASH, sig(max(t1), 2)[1:]),
          "|d3|/k^3 at k = 10 in d = 1 (exact), N = 1..4, beta, eta_phi2, eta: range")
    M.add("kTenThreeRange", "%s%s%s" % (sig(min(t3), 2)[1:], DASH, sig(max(t3), 2)[1:]),
          "|d3|/k^3 at k = 10 in d = 3, N = 0..4, beta, eta_phi2, eta: range")
    t4 = [abs(d4of(d4, N, f)[0]) / 1e4 for f, _ in FN for N in range(5)]
    M.add("kTenFourRange", "%s%s%s" % (sig(min(t4), 2)[1:], DASH, sig(max(t4), 2)[1:]),
          "|d4|/k^4 at k = 10 in d = 3, N = 0..4, beta, eta_phi2, eta: range")
    M.add("errKtenThree", bound(max(d3of(nd3, N, f)[1] / 1000 for f in ("beta", "eta_phi2") for N in range(5))),
          "the error of d3/k^3 at k = 10, beta and eta_phi2, N = 0..4: bound")
    M.add("errKtenThreeEta", bound(max(d3of(nd3, N, "eta")[1] / 1000 for N in range(5))), "the same for eta")
    M.add("errKtenFour", bound(max(d4of(d4, N, f)[1] / 1e4 for f in ("beta", "eta_phi2") for N in range(5))),
          "the error of d4/k^4 at k = 10, beta and eta_phi2, N = 0..4: bound")
    M.add("errKtenFourEta", bound(max(d4of(d4, N, "eta")[1] / 1e4 for N in range(5))), "the same for eta")
    M.add("errKtenRatio", upto(max((d3of(nd3, N, f)[1] / 1e3) / (d4of(d4, N, f)[1] / 1e4) for f, _ in FN
                                   for N in range(5)), 2),
          "the error of d3/k^3 over that of d4/k^4 at k = 10, largest over the functions and N = 0..4, rounded up")
    # the continuations (the continuations)
    R = lambda f, N, s: refit["d3"]["%s N=%d" % (f, N)][s]["envelope"]
    M.add("contKBetaNone", kspan(R("beta", 1, "d1d2d3")["max_k"]), "the maxima of beta, N = 1, d1..d3: orders")
    M.add("contRBetaNone", span(R("beta", 1, "d1d2d3")["max_r"], 3), "the maxima of beta, N = 1, d1..d3: ratios")
    M.add("contOneKBetaNone", kspan(R("beta", 1, "d1")["max_k"]), "the maxima of beta, N = 1, d1 alone: orders")
    M.add("contOneRBetaNone", span(R("beta", 1, "d1")["max_r"], 3), "the maxima of beta, N = 1, d1 alone: ratios")
    M.add("contWithBetaNfour", of_six(R("beta", 4, "d1d2d3")), "beta, N = 4, d1..d3: fits with a maximum (text)")
    # (none of them has one, check L8: no orders of the maxima to quote)
    assert R("beta", 4, "d1d2d3")["with_max"] == 0
    M.add("contKEtaphiNone", kspan(R("eta_phi2", 1, "d1d2d3")["max_k"]), "the maxima of eta_phi2, N = 1, d1..d3: orders")
    M.add("contREtaphiNone", span(R("eta_phi2", 1, "d1d2d3")["max_r"], 3), "the maxima of eta_phi2, N = 1: ratios")
    S4 = "d1d2d3d4"
    M.add("contFourKBetaNone", kspan(R("beta", 1, S4)["max_k"]), "the maxima of beta, N = 1, d1..d4: orders")
    M.add("contFourRBetaNone", span(R("beta", 1, S4)["max_r"], 3), "the maxima of beta, N = 1, d1..d4: ratios")
    # the abstract: every continuation has the maximum
    assert R("beta", 1, S4)["with_max"] == R("beta", 1, S4)["total"] == 6
    M.add("contFourWithBetaNfour", of_six(R("beta", 4, S4)), "beta, N = 4, d1..d4: fits with a maximum (text)")
    M.add("contFourKBetaNfour", kspan(R("beta", 4, S4)["max_k"]), "beta, N = 4, d1..d4: orders of the maxima")
    M.add("contFourKEtaphiNone", kspan(R("eta_phi2", 1, S4)["max_k"]), "the maxima of eta_phi2, N = 1, d1..d4: orders")
    M.add("contFourREtaphiNone", span(R("eta_phi2", 1, S4)["max_r"], 3), "the maxima of eta_phi2, N = 1, d1..d4: ratios")
    # the continuation of the figures (continuation.py, the same as in the Letter): its maxima, beta and eta_phi2 at
    # N = 1; beta has one at N = 0..3 and none at N = 4, eta_phi2 one at every N, and for N = 0..2, where the last known
    # ratio is below 1, it crosses 1 before it
    R3 = lambda f, N: refit["d3"]["%s N=%d" % (f, N)]
    pk = {(f, N): CO.peak(R3(f, N), f) for f in ("beta", "eta_phi2") for N in range(5)}
    assert all(pk[("beta", N)] for N in range(4)) and pk[("beta", 4)] is None and all(pk[("eta_phi2", N)] for N in range(5))
    assert all(R3("eta_phi2", N)["ratios"][str(R3("eta_phi2", N)["kmax"])] < 1 < pk[("eta_phi2", N)][1] for N in range(3))
    M.add("contPeakKBetaNone", "%d" % round(pk[("beta", 1)][0]),
          "the continuation of the figures, beta, N = 1: the order of its maximum")
    M.add("contPeakRBetaNone", fixed(pk[("beta", 1)][1], 3), "the same: the ratio there")
    M.add("contPeakRBetaNoneTwo", fixed(pk[("beta", 1)][1], 2), "the same, two decimals (abstract)")
    M.add("contPeakKEtaphiNone", "%d" % round(pk[("eta_phi2", 1)][0]), "the same for eta_phi2, N = 1: the order")
    M.add("contPeakREtaphiNone", fixed(pk[("eta_phi2", 1)][1], 3), "the same: the ratio")
    M.add("contFallback", "%d" % CO.FALLBACK, "the fitted terms of the continuation where the predictions do not settle")
    # the errors of d4 propagated: the continuations with d4 moved by -+ its error (refit.py's d4_sigma)
    sh = lambda f, N: refit["d3"]["%s N=%d" % (f, N)]["d4_sigma"]
    wd = lambda f, N: R(f, N, S4)["at"]["20"][1] - R(f, N, S4)["at"]["20"][0]
    BE = [(f, N) for f in ("beta", "eta_phi2") for N in range(5)]
    M.add("contFourShift", bound(max(max(sh(f, N)["shift_at20"], sh(f, N)["shift_max_r"] or 0) for f, N in BE)),
          "d4 moved by -+ its error: the largest shift of the continued ratios at k = 20 and of their maxima, beta and "
          "eta_phi2: bound")
    M.add("contFourShiftFrac", upto(max(100 * sh(f, N)["shift_at20"] / wd(f, N) for f, N in BE), 0),
          "the same at k = 20 over the width of the envelope there, largest, beta and eta_phi2, per cent")
    M.add("contFourShiftEta", bound(max(max(sh("eta", N)["shift_at20"], sh("eta", N)["shift_max_r"] or 0)
                                        for N in range(5))), "the same as contFourShift for eta")
    M.add("contFourShiftFracEta", upto(100 * sh("eta", 0)["shift_at20"] / wd("eta", 0), 0),
          "the same as contFourShiftFrac for eta, N = 0, where its envelope is narrowest")
    M.add("contKEtaNfour", kspan(R("eta", 4, "d1d2d3")["max_k"]), "the maxima of eta, N = 4, d1..d3: orders")
    M.add("contREtaNfour", span(R("eta", 4, "d1d2d3")["max_r"], 2), "the maxima of eta, N = 4, d1..d3: ratios")
    M.add("contFourKEtaNfour", kspan(R("eta", 4, S4)["max_k"]), "the maxima of eta, N = 4, d1..d4: orders")
    M.add("contFourREtaNfour", span(R("eta", 4, S4)["max_r"], 2), "the maxima of eta, N = 4, d1..d4: ratios")
    w = lambda s: R("beta", 1, s)["at"]["20"][1] - R("beta", 1, s)["at"]["20"][0]
    M.add("widthTwoBetaNone", fixed(w("d1d2"), 4), "width of the envelope of beta at k = 20, N = 1, d1 d2")
    M.add("widthThreeBetaNone", fixed(w("d1d2d3"), 4), "the same with d1..d3")
    M.add("widthFourBetaNone", fixed(w(S4), 4), "the same with d1..d4")
    M.add("lsqFourRes", fixed(max(abs(v) for r in refit["d3"].values() for v in r["lsq"]["lsq4 pow"]["resid"].values()), 2),
          "least squares with two terms on the last four orders, inverse powers: largest |known - fit| there")
    cal = refit["d1"].values()
    M.add("calTwenty", bound(max(c["d1d2d3"]["envelope"]["worst_error"]["20"] for c in cal)),
          "d = 1: worst relative error of the six continuations with d1..d3 at k = 20, N = 1..4, three functions")
    M.add("calSixty", bound(max(c["d1d2d3"]["envelope"]["worst_error"]["60"] for c in cal)), "the same at k = 60")
    one = [c["d1"]["envelope"]["worst_error"]["60"] for c in cal]
    M.add("calOneSixty", "%s%s%s" % (fixed(100 * min(one), 1), DASH, fixed(100 * max(one), 1)),
          "the same with d1 alone, range, per cent")
    M.add("calTwelve", bound(max(c["d1d2d3"]["envelope"]["worst_error"]["12"] for c in cal)),
          "d = 1: worst relative error of the six continuations with d1..d3 at k = 12")
    for k, w in (("12", "Twelve"), ("15", "Fifteen"), ("20", "Twenty"), ("60", "Sixty")):
        M.add("calFour%s" % w, bound(max(c[S4]["envelope"]["worst_error"][k] for c in cal)),
              "d = 1: worst relative error of the six continuations with d1..d4 at k = %s" % k)
    # the continuations by the number of fitted terms (refit.py's 'ordered'; the order of the continuations)
    O = lambda f, N: refit["d3"]["%s N=%d" % (f, N)]["ordered"]
    for m, w in zip(range(2, 7), ("Two", "Three", "Four", "Five", "Six")):
        M.add("ordNext%s" % w, fixed(O("beta", 1)["next"][str(m)], 5),
              "beta, N = 1: the next order predicted with %d fitted terms" % m)
    BE5 = [(f, N) for f in ("beta", "eta_phi2") for N in range(5)]
    w2 = [v for f, N in BE5 for s in "123" for v in O(f, N)["withheld"][s]["2"]]
    assert all(v > 0 for v in w2) and len(w2) == 60
    M.add("ordWithTwoMin", fixed(min(w2), 3), "two fitted terms, built without the last 1, 2, 3 known orders: the least "
          "excess over the ratios left out, beta and eta_phi2, N = 0..4")
    M.add("ordWithTwoMax", fixed(max(w2), 3), "the same, the largest")
    assert all(O("beta", N)["m"] == O("beta", 0)["m"] for N in range(5))
    assert O("eta_phi2", 4)["m"] is None and all(O("eta", N)["m"] is None for N in range(5))
    M.add("ordLongBeta", "%d" % O("beta", 0)["m"], "the fitted terms of the long continuation of beta, every N")
    ml = ["%d" % O("eta_phi2", N)["m"] for N in range(4)]
    M.add("ordLongEtaphi", ", ".join(ml[:-1]) + " and " + ml[-1], "the same for eta_phi2, N = 0..3")
    wl = lambda f, N: abs(O(f, N)["withheld"]["1"]["6"][0])
    M.add("ordWithLong", bound(max([wl("beta", N) for N in range(5)] + [wl("eta_phi2", N) for N in range(3)])),
          "six fitted terms, built without the last known order: its largest distance from that order, beta at "
          "N = 0..4 and eta_phi2 at N = 0..2: bound")
    M.add("ordWithLongEtaphiThree", fixed(wl("eta_phi2", 3), 4), "the same distance for eta_phi2 at N = 3")
    ex1 = [c["ordered"]["exact"] for c in refit["d1"].values()]
    assert len(ex1) == 12 and all(e[m]["below"] for e in ex1 for m in ("5", "6"))
    M.add("ordAboveMin", "%d" % min(e["2"]["above_to"] for e in ex1),
          "d = 1, two fitted terms: the order up to which it is above the exact ratios, least of the 12 series")
    M.add("ordAboveMaxPct", upto(100 * max(e["2"]["range"][1] for e in ex1), 2), "the same: its largest excess, per cent")
    M.add("ordAboveAfter", bound(max(-e["2"]["range"][0] for e in ex1)), "the same: its largest deficit beyond: bound")
    M.add("ordBelowMaxPct", upto(100 * max(-e[m]["range"][0] for e in ex1 for m in ("5", "6")), 2),
          "d = 1, five and six fitted terms: the largest deficit from the exact ratios, k = 12..60, per cent")
    M.add("ordThreeMaxPct", upto(100 * max(abs(x) for e in ex1 for x in e["3"]["range"]), 2),
          "d = 1, three fitted terms: the largest distance from the exact ratios, k = 12..60, per cent")
    # the long continuation against the six of the table of the continuations: below them at the orders KP where the text says so
    low = lambda f, N: all(O(f, N)["at"][k] < refit["d3"]["%s N=%d" % (f, N)][S4]["envelope"]["at"][k][0] for k in KP)
    assert all(low("beta", N) for N in range(3)) and all(low("eta_phi2", N) for N in range(4))
    assert not low("beta", 3) and not low("beta", 4)
    # the predictions of the next order (the table of the next coefficients): the uncertainty is the half-width of the band of the figures
    # at that order (continuation.py, as in the Letter)
    rows, rel = [], {"beta": [], "eta_phi2": []}
    for f, sym in (("beta", "$\\beta$"), ("eta_phi2", "$\\eta_{\\phi^2}$")):
        for N in range(5):
            o = O(f, N)
            if o["m"] is None:
                continue
            m, nx = o["m"], o["next"]
            assert abs(CO.central(R3(f, N), f)(R3(f, N)["kmax"] + 1) - nx[str(m)]) < 1e-9
            u = CO.halfwidth(R3(f, N), f)(R3(f, N)["kmax"] + 1)
            rel[f].append(u / abs(nx[str(m)]))
            rows.append("%s & %d & %d & %d & %s & %s & %s\\\\" % (
                sym if N == 0 else "", N, refit["d3"]["%s N=%d" % (f, N)]["kmax"] + 1, m, fixed(nx["2"], 4),
                with_err(nx[str(m)], u), with_err(nx[str(m)] * o["estimate"], u * abs(o["estimate"]))))
            if (f, N) == ("beta", 1):
                M.add("ordPredBetaNone", with_err(nx[str(m)], u), "beta, N = 1: the predicted ratio of the next order")
                M.add("ordCoefBetaNone", with_err(nx[str(m)] * o["estimate"], u * abs(o["estimate"])),
                      "beta, N = 1: the predicted coefficient of the next order")
                M.add("ordLeadOffPct", fixed(100 * abs(nx[str(m)] - 1), 0),
                      "beta, N = 1: the distance of the leading estimate from the predicted coefficient, per cent")
    M.add("ordNextRows", " ".join(rows), "the rows of the table of the next coefficients")
    M.add("ordPredRelBeta", bound(max(rel["beta"])), "the largest relative uncertainty of the predictions, beta: bound")
    M.add("ordPredRelEtaphi", bound(max(rel["eta_phi2"])), "the same for eta_phi2")
    # the band of the figures where it is widest, and its tests (continuation.py, as in the Letter; the table of the bands)
    FUN3 = (("beta", "$\\beta$"), ("eta_phi2", "$\\eta_{\\phi^2}$"), ("eta", "$\\eta$"))
    Wd = {(f, N): CO.widest(R3(f, N), f) for f, _ in FUN3 for N in range(5)}
    brows = []
    for f, sym in FUN3:
        for N in range(5):
            brows.append("%s & %d & %d & %s\\\\" % (sym if N == 0 else "", N, round(Wd[(f, N)][1]),
                                                fixed(100 * Wd[(f, N)][0], 2)))
    M.add("ordBandRows", " ".join(brows), "the rows of the table of the bands")
    wide = lambda f: [100 * Wd[(f, N)][0] for N in range(5)]
    for f, w in (("beta", "Beta"), ("eta", "Eta")):
        M.add("ordWide%s" % w, "%s%s%s" % (fixed(min(wide(f)), 2 if f != "eta" else 0), DASH, fixed(max(wide(f)), 2 if f != "eta" else 0)),
              "the largest relative width of the band of %s, N = 0..4: range, per cent" % f)
    assert max(wide("beta")) < 1
    M.add("ordWideKBeta", kspan([min(Wd[("beta", N)][1] for N in range(5)), max(Wd[("beta", N)][1] for N in range(5))]),
          "the order at which the band of beta is widest, N = 0..4")
    # beta and eta_phi2: widest just beyond the known orders; eta: where the band starts, at the last known orders
    assert all(R3(f, N)["kmax"] < Wd[(f, N)][1] < 16 for f in ("beta", "eta_phi2") for N in range(5))
    assert all(Wd[("eta", N)][1] < R3("eta", N)["kmax"] - CO.BACK + 0.5 for N in range(5))
    # the tests on the known orders: built without the last one or two of them, the band contains them for every
    # function and N; without the last three (not possible for eta: too few orders for its means), it contains those of
    # beta, and those of eta_phi2 at N = 0, 1 only
    miss = lambda f, N, s: max(CO.distance(CO.truncated(R3(f, N), R3(f, N)["kmax"] - s), f, k, R3(f, N)["ratios"][str(k)])
                               for k in range(R3(f, N)["kmax"] - s + 1, R3(f, N)["kmax"] + 1))
    assert all(miss(f, N, s) == 0 for f, _ in FUN3 for N in range(5) for s in (1, 2))
    assert all(miss("beta", N, 3) == 0 for N in range(5)) and all(miss("eta_phi2", N, 3) == 0 for N in (0, 1))
    assert all(miss("eta_phi2", N, 3) > 0 for N in (2, 3, 4))
    M.add("ordBandMissThreeEtaphi", upto(100 * max(miss("eta_phi2", N, 3) for N in range(5)), 1),
          "eta_phi2: built without the last three known orders, the largest distance of those from the band, per cent")
    # the test in d = 1 (12 series): the continuation and its band built on the exact orders up to 11 (continuation.py's
    # oscillator), against the exact ratios up to K1BAND
    K1BAND = 80
    b1 = []
    for key, c in refit["d1"].items():
        f, N = key.split()[0], key.split("=")[1]
        ex = {int(k): v for k, v in fits["d1_ratios"][N][f].items()}
        r1 = CO.oscillator(c, ex, f)
        ds = [(CO.distance(r1, f, k, ex[k]), k) for k in range(r1["kmax"] + 1, K1BAND + 1)]
        b1.append((next((k - 1 for d, k in ds if d > 0), K1BAND), max(ds)[0], CO.widest(r1, f)[0]))
    assert len(b1) == 12
    M.add("ordWideOne", "%s%s%s" % (fixed(100 * min(b[2] for b in b1), 2), DASH, fixed(100 * max(b[2] for b in b1), 2)),
          "d = 1, 12 series: the largest relative width of the band: range, per cent")
    M.add("ordBandInsideMin", "%d" % min(b[0] for b in b1), "d = 1: the exact ratios are inside the band up to this order at least")
    M.add("ordBandMiss", bound(max(b[1] for b in b1)), "d = 1: their largest relative distance from the band beyond, up to k = %d: bound" % K1BAND)
    assert all(O("eta", N)["m"] is None for N in range(5)) and O("eta_phi2", 4)["m"] is None
    M.add("ordWideEtaphiFour", fixed(100 * Wd[("eta_phi2", 4)][0], 1), "eta_phi2, N = 4, where the predictions do not settle: the width of the band")
    M.add("ordWideEtaphiSettled", "%s%s%s" % (fixed(min(wide("eta_phi2")[:4]), 2), DASH, fixed(max(wide("eta_phi2")[:4]), 2)),
          "the largest relative width of the band of eta_phi2, N = 0..3: range, per cent")
    # the predictions of beta after their lowest value: the largest rise up to the last number of terms, N = 0..4
    rise = []
    for N in range(5):
        nx = [O("beta", N)["next"][m] for m in sorted(O("beta", N)["next"], key=int)]
        i = nx.index(min(nx))
        assert 3 <= i + 2 <= 6 and i < len(nx) - 1, (N, i)
        rise.append(max(nx[i:]) - nx[i])
    M.add("ordSettle", bound(max(rise)), "beta, N = 0..4: the largest rise of the predicted next ratio after its lowest value "
          "(reached with five or six terms), up to the nine terms that the known orders allow: bound")
    # (less than the uncertainty of the table of the next coefficients, the half-width of the band at the next order)
    assert all(r < CO.halfwidth(R3("beta", N), "beta")(R3("beta", N)["kmax"] + 1) for N, r in enumerate(rise))
    # the constants of the leading behaviour (the table of the amplitudes): a and the amplitudes c of c (-a)^k Gamma(k+b+1),
    # from the leading estimate of series/largeorder.py at two orders (the two must give the same constants)
    if IN.SERIES not in sys.path:
        sys.path.insert(0, IN.SERIES)
    import largeorder as LO
    arows = []
    for N in range(5):
        cells = []
        for f, _ in FN:
            b = refit["d3"]["%s N=%d" % (f, N)]["b"]
            est = {k: LO.asymptotic(k, f, N) for k in (10, 11, 20, 21)}
            av = [-est[k + 1] / est[k] / (k + b + 1) for k in (10, 20)]
            cv = [est[k] / ((-av[0]) ** k * math.gamma(k + b + 1)) for k in (10, 20)]
            assert abs(av[1] / av[0] - 1) < 1e-12 and abs(cv[1] / cv[0] - 1) < 1e-10 and cv[0] > 0, (f, N, av, cv)
            cells.append((av[0], cv[0]))
        assert max(abs(x[0] / cells[0][0] - 1) for x in cells) < 1e-12
        arows.append("%d & %s & %s\\\\" % (N, fixed(cells[0][0], 7), " & ".join(
            "$%s$" % ("%.6g" % c if c >= 1e-3 else sci(c, 6)) for _, c in cells)))
    M.add("ampRows", " ".join(arows), "the rows of the table of the amplitudes: N, a, c of beta, eta_phi2, eta (6 significant digits)")
    return M.text()


# ---------------------------------------------------------------------------------- the tests of the radial integrals
RT_D4 = "d4_full"    # the change of d4 quoted: with the change of d3's w^(3), which its offset reads ("d4": its own only)


def grouped(n):
    """an integer of five digits or more with thin spaces between its groups of three"""
    s = "%d" % n
    return s if len(s) < 5 else "{:,}".format(n).replace(",", "\\,")


def pm(v, e):
    """v\\pm u: u = e rounded to one significant digit, v to its position (both to the nearest)"""
    e = dec(e)
    ex = e.adjusted()
    u = e.quantize(Dd(1).scaleb(ex), ROUND_HALF_EVEN)
    if u.adjusted() > ex:
        ex += 1
        u = e.quantize(Dd(1).scaleb(ex), ROUND_HALF_EVEN)
    q = dec(v).quantize(Dd(1).scaleb(ex), ROUND_HALF_EVEN)
    return "%s\\pm%s" % (format(abs(q) if q == 0 else q, "f"), format(u, "f"))


def pm_sci(v, e):
    """(v\\pm u)\\times10^{k}: k the exponent of the larger of |v| and e, both mantissas to one decimal (nearest)"""
    k = max(dec(v).adjusted(), dec(e).adjusted())
    m = lambda x: fixed(dec(x).scaleb(-k), 1)
    return "(%s\\pm%s)\\times10^{%d}" % (m(v), m(e), k)


def pm_sci_at(v, e, k, n):
    """(v\\pm u)\\times10^{k} at the given exponent k, both mantissas to n decimals (nearest)"""
    m = lambda x: fixed(dec(x).scaleb(-k), n)
    return "(%s\\pm%s)\\times10^{%d}" % (m(v), m(e), k)


def pow10_above(x):
    """the smallest power of ten above x > 0"""
    return "10^{%d}" % (math.floor(math.log10(x)) + 1)


def pow10_below(x):
    """the largest power of ten not above x > 0"""
    return "10^{%d}" % math.floor(math.log10(x))


def reduced(gen, orders):
    """the reduced units of d3 and d4 (the substitutions): their numbers from the parts of kind w1 of
    the instanton ledger (ledger/orders.json; generated/w1.json, w1s.json and the comparisons w1-h025.json,
    w1s-h025.json, written by tools/ledger-assemble.py --part P --json)"""
    M = Macros()
    M.comment("the substitutions: the units of d3 and d4 with points held by one line integrated out (the parts w1, w1s of the")
    M.comment("instanton ledger and their runs on the production's table w1-h025, w1s-h025)")
    parts = orders["parts"]
    cmps = [IN.load_json(os.path.join(gen, "%s-h025.json" % p)) for p in ("w1s", "w1")]
    rep = parts["d4"]["assembly"]["replace"]
    assert rep == parts["d3"]["assembly"]["replace"] == ["w1s", "w1"]
    # the units each part supersedes: those of w1 that w1s also holds count once, from w1s (the replace order)
    forms = {}
    for p in rep:
        P = parts[p]
        with lzma.open(os.path.join(IN.HERE, "ledger", p, P["inputs"]["reduction"]["file"]), "rt") as fh:
            for line in fh:
                x = line.split()
                if x and not x[0].startswith("#"):
                    u = (x[0], int(x[1]))
                    if forms.get(u, (p,))[0] == p:
                        core = any(f[0] == "S" for f in x[3:])
                        forms[u] = (p, forms.get(u, (p, False))[1] or core)
    for t, tag in (("d3", "Three"), ("d4", "Four")):
        us = [v for u, v in forms.items() if u[0] == t]
        M.add("wUnits%s" % tag, "%d" % len(us), "%s: the units taken from their reduced forms" % t)
        M.add("wOnept%s" % tag, "%d" % sum(1 for v in us if not v[1]),
              "%s: of those, the units reduced to one-point integrals alone" % t)
        M.add("wCore%s" % tag, "%d" % sum(1 for v in us if v[1]), "%s: of those, the units with sampled cores" % t)
    M.add("wCores", "%d" % sum(parts[p]["list"]["units"] for p in rep),
          "the smaller MPFs (cores) of the two reductions, sampled")
    M.add("wTables", "%d" % sum(
        sum(1 for line in lzma.open(os.path.join(IN.HERE, "ledger", p, parts[p]["inputs"]["plan"]["file"]), "rt")
            if line.startswith("T ")) for p in rep), "the radial tables of the two reductions' plans")
    M.add("wOneptInt", "%d" % sum(parts[p]["onept"]["r24"]["ids"] for p in rep),
          "the one-point integrals of the two reductions")
    C = [c for p in rep for c in parts[p]["contributions"]]
    M.add("wReps", "%d" % min(c["reps"] for c in C), "the replicas of the cores")
    M.add("wSamples", sci(sum(c["samples"] for c in C)), "the samples of the cores on the extended table")
    M.add("wHours", fixed(sum(c["device_s"] for p in parts if parts[p]["kind"] == "w1"
                              for c in parts[p]["contributions"]) / 3600, 1),
          "the device hours of the cores on both tables (H200)")
    # the comparison with the stored units on the production's table, both reductions (each form of each part)
    g4 = [g for c in cmps for k, g in c["comparison"].items() if k.startswith("d4|") and not k.endswith("dd-gd")]
    # chi^2 / n per target, form and gauge, the two reductions pooled: n, chi^2 and the expectation of chi^2 summed over
    # them
    pooled = collections.OrderedDict()
    for c in cmps:
        for k, g in c["comparison"].items():
            if not k.endswith("dd-gd"):
                p = pooled.setdefault(k, [0, 0.0, 0.0])
                p[0] += g["n"]
                p[1] += g["chi2_n"] * g["n"]
                p[2] += g["expected_chi2_n"] * g["n"]
    assert sorted(pooled) == ["%s|%s|%s" % (t, f, g) for t in ("d3", "d4") for f in ("core", "onept")
                              for g in ("dd", "gd")]
    p4, p3 = [[{"n": n, "chi2_n": x / n, "expected_chi2_n": e / n} for k, (n, x, e) in pooled.items()
               if k.startswith(t + "|")] for t in ("d4", "d3")]
    M.add("wChiFour", "%s%s%s" % (fixed(min(g["chi2_n"] for g in p4), 2), DASH, fixed(max(g["chi2_n"] for g in p4), 2)),
          "d4: chi^2 / n of the pulls of the reduced forms against the stored units, per form and gauge (the two "
          "reductions pooled)")
    M.add("wChiFourExp", "%s%s%s" % (fixed(min(g["expected_chi2_n"] for g in p4), 2), DASH,
                                     fixed(max(g["expected_chi2_n"] for g in p4), 2)),
          "the same expected of unbiased estimates with errors estimated from their replicas (Student's t)")
    M.add("wBeyondFour", "%d" % sum(g["beyond4"] for g in g4),
          "d4: the pulls beyond 4 errors (dd and gd counted separately, both reductions)")
    M.add("wBeyondFourExp", fixed(sum(g["expected_beyond4"] for g in g4), 0), "the same expected")
    M.add("wBeyondThree", "%d" % sum(g["beyond3"] for g in g4), "d4: the pulls beyond 3 errors (the same)")
    M.add("wBeyondThreeExp", fixed(sum(g["expected_beyond3"] for g in g4), 0), "the same expected")
    M.add("wChiThree", "%s%s%s" % (fixed(min(g["chi2_n"] for g in p3), 2), DASH,
                                   fixed(max(g["chi2_n"] for g in p3), 2)),
          "d3: the same chi^2 / n, per form and gauge (the two reductions pooled)")
    # the change between the two tables against the edge part of the stored correction, over the reduced integrals
    # with weight beyond the edge (ledger-assemble.py, edge_ratio)
    med = [x["median"] for p in rep for x in IN.load_json(os.path.join(gen, "%s.json" % p))["edge"].values()]
    lo, hi = fixed(min(med), 1), fixed(max(med), 1)
    M.add("wEdgeRatio", lo if lo == hi else "%s%s%s" % (lo, DASH, hi),
          "the change of the reduced integrals with weight beyond the edge between the two tables over the anchor's "
          "part of their stored correction, 2 alpha_1: medians per reduction, d3 and d4")
    return M.text()


class Plan:
    """a plan of radial tables (integrators/radial: 'T id kappa weight selfloops lines nr2 ndot children', 'D id weight
    selfloops') with the recipe of its combined tables ('C<k> = c [r^p] T<a> ... + ...', the tables T<n>, T<n + 1>, ...
    after the n tables of the plan in the order of the recipe); a table or one-point integral is identified by its
    definition, its children and components by theirs, numbered in the dictionary defs that the plans share, so that
    equal tables of different plans count once"""

    def __init__(self, path, recipe, defs):
        self.T, self.D, self.C, self.defs, self.memo = {}, {}, {}, defs, {}
        with (lzma.open if path.endswith(".xz") else open)(path, "rt") as fh:
            for line in fh:
                p = line.split()
                if p and p[0] == "T":
                    self.T[int(p[1])] = tuple(p[3:9])
                elif p and p[0] == "D":
                    self.D[int(p[1])] = (p[2], p[3] if len(p) > 3 else "-")
        if recipe:
            with lzma.open(recipe, "rt") as fh:
                for line in fh:
                    p = line.split("=", 1)
                    if len(p) == 2 and re.match(r"C\d+$", p[0].strip()):
                        self.C[len(self.T) + len(self.C)] = p[1].split()

    def number(self, d):
        return self.defs.setdefault(d, len(self.defs))

    def table(self, k):
        if k not in self.memo:
            if k in self.T:
                w, loops, lines, nr2, nd, kids = self.T[k]
                d = ("T", w, loops, lines, nr2, nd,
                     tuple(sorted(self.table(int(x)) for x in kids.split(",") if x != "-")))
            else:
                d = ("C",) + tuple(self.table(int(x[1:])) if re.match(r"T\d+$", x) else x for x in self.C[k])
            self.memo[k] = self.number(d)
        return self.memo[k]

    def tables_of(self, weights):
        """the tables T<k> of a weight ('*'-separated) or of the weights of a key (';'-separated)"""
        return [self.table(int(x[1:])) for x in re.split(r"[;*]", weights) if re.match(r"T\d+$", x)]

    def onept(self, w, loops):
        return self.number(("D", tuple(sorted(self.tables_of(w))),
                            tuple(sorted(x for x in w.split("*") if not re.match(r"T\d+$", x))), loops))


def orders_parts():
    """the parts of the instanton ledger (ledger/orders.json)"""
    return IN.load_json(os.path.join(IN.HERE, "ledger", "orders.json"))["parts"]


def exact_units(orders):
    """{part: {id: exact value}} of the parts whose assembly takes units or cores from their exact values (the
    ledger's input exact, ledger_exact.of_part), every part of kind d3, d4 or w1"""
    import ledger_exact as EX  # noqa: E402
    led = os.path.join(IN.HERE, "ledger")
    return {p: EX.of_part(led, p, P) for p, P in orders["parts"].items() if P["kind"] in ("d3", "d4", "w1")}


# the keys of the units that use each smaller MPF, by (part, id): filled by subst_counts
SUBST_USERS = {}


def bare_two_point(key):
    """whether an MPF (its key) has a point without the instanton that only two lines reach: a two-point vertex of
    the mass counterterm (a line R counts as the three of its sunset, Y as three, W as four)"""
    n, facs, edges = key.split("|")[:3]
    v = [0] * int(n)
    for e in edges.split(","):
        m = re.match(r"(\d+)-(\d+)(.*)", e)
        if m:
            w = 3 if m.group(3) == "R" or m.group(3).startswith("Y") else 4 if m.group(3).startswith("W") else 1
            v[int(m.group(1))] += w
            v[int(m.group(2))] += w
    return any(f == "1" and x == 2 for f, x in zip(facs.split(";"), v))


def subst_counts(orders):
    """the substituted functions of d3 and d4 as assembled: the MPFs that are sampled (the units that no reduction
    replaces, and the cores of those replaced), the distinct radial tables that they and the one-point integrals use
    (children and the components of combined tables included) and the distinct one-point integrals; for d3 and d4 the
    sets (mpf keys by (part, id), table definitions, one-point definitions) and the dictionary of the definitions"""
    import ledger_w1 as W1  # noqa: E402
    led = os.path.join(IN.HERE, "ledger")
    parts = orders["parts"]
    defs = {}
    pfile = lambda p, what: os.path.join(led, p, parts[p]["inputs"][what]["file"])
    prod = Plan(pfile("d4", "plan"), None, defs)
    d3d = Plan(os.path.join(os.path.dirname(IN.HERE), "integrators", "radial", "plans", "leafplan-d3.txt"), None,
               defs).D
    with lzma.open(pfile("d3", "units"), "rt") as fh:
        U = json.load(fh)
    red = {}
    out = {}
    exact = exact_units(orders)
    for t in ("d3", "d4"):
        src = W1.sources(led, t, parts[t]["assembly"]["replace"])
        if t == "d4":
            ones = {prod.onept(*prod.D[k]) for k in prod.D}
        else:
            ones = {prod.onept(*d3d[r["det_id"]]) for r in U["integrals"].values() if r["key"] == "det"}
        mpfs, tabs = {}, set()
        for u in IL.read_units(led, t, parts[t]["files"]):
            if u[0] in exact[t]:
                # taken from its exact value (in partial waves): neither sampled nor on the radial tables
                continue
            if u[0] not in src:
                mpfs[(t, u[0])] = u[4]
                tabs.update(prod.tables_of(u[4].split("|")[1]))
                continue
            r = src[u[0]]
            if r.part not in red:
                terms = collections.defaultdict(list)
                with lzma.open(pfile(r.part, "reduction"), "rt") as fh:
                    for line in fh:
                        p = line.split()
                        if p and not p[0].startswith("#"):
                            terms[(p[0], int(p[1]))].append(p[3:])
                red[r.part] = (Plan(pfile(r.part, "plan"), pfile(r.part, "recipe"), defs), terms)
            pl, terms = red[r.part]
            for fac in terms[(t, u[0])]:
                for f in fac:
                    if f[0] == "Q":
                        ones.add(pl.onept(*pl.D[int(f[1:])]))
                    else:
                        k = int(f[1:])
                        if k in exact.get(r.part, {}):
                            continue
                        mpfs[(r.part, k)] = r.ktext[k]
                        SUBST_USERS.setdefault((r.part, k), set()).add(u[4])
                        tabs.update(pl.tables_of(r.ktext[k].split("|")[1]))
        out[t] = (mpfs, tabs, ones)
    inv = {v: k for k, v in defs.items()}
    for t, (mpfs, tabs, ones) in out.items():
        todo = list(tabs) + [x for o in ones for x in inv[o][1]]
        tabs.update(todo)
        while todo:
            d = inv[todo.pop()]
            for x in (d[6] if d[0] == "T" else [y for y in d[1:] if isinstance(y, int)]):
                if x not in tabs:
                    tabs.add(x)
                    todo.append(x)
    return out, inv


def substitutions(orders):
    """the table of the substitutions (the substitutions): the substituted functions of d3 and d4 as assembled (subst_counts), the MPFs with
    each kernel and the radial tables of each kind"""
    out, inv = subst_counts(orders)
    M = Macros()
    M.comment("the substitutions, the table of the substitutions: the substituted functions of d3 and d4 as assembled")
    loops = lambda key: [e for e in key.split("|")[2].split(",") if re.match(r"(\d+)-\1\D", e)]
    KIN = (("Hl", "MPFs with a self-loop H", lambda key: any(e.endswith("H") for e in loops(key))),
           ("HTl", "MPFs with a self-loop H_T", lambda key: any(e.endswith("HT") for e in loops(key))),
           ("Yl", "MPFs with a subtracted product of lines Y", lambda key: re.search(r"\d-\d+Y", key) is not None),
           ("Rl", "MPFs with a sunset R", lambda key: re.search(r"\d-\d+R(,|\|)", key) is not None),
           ("Subl", "MPFs with the G0 subtraction of all their lines", lambda key: key.split("|")[4] == "1"))
    TAB = (("Tab", "radial tables", lambda d: d[0] == "T"),
           ("Nest", "tables with tables of their own", lambda d: d[0] == "T" and d[6]),
           ("Dotone", "tables with one product x_hat . y_hat", lambda d: d[0] == "T" and d[5] == "1"),
           ("Dottwo", "tables with two or more products x_hat . y_hat", lambda d: d[0] == "T" and int(d[5]) >= 2),
           ("Rw", "tables with the weight factor r = |y|", lambda d: d[0] == "T" and "r" in d[1].split("*")),
           ("R", "tables with the line R", lambda d: d[0] == "T" and d[3] == "R"),
           ("H", "difference tables (lines H = K - G0)",
            lambda d: d[0] == "T" and any(x in ("HL", "HLT") for x in d[3].split(","))),
           ("G", "free tables (lines G0)", lambda d: d[0] == "T" and set(d[3].split(",")) == {"G"}),
           ("Comb", "combined tables", lambda d: d[0] == "C"))
    for t in ("d3", "d4"):
        mpfs, tabs, ones = out[t]
        T = "Three" if t == "d3" else "Four"
        M.add("subMpf%s" % T, "%d" % len(mpfs), "the table of the substitutions: %s, the sampled MPFs" % t)
        for name, what, f in KIN:
            M.add("sub%s%s" % (name, T), "%d" % sum(1 for k in mpfs.values() if f(k)), "the table of the substitutions: %s, %s" % (
                t, what))
        for name, what, f in TAB:
            M.add("sub%s%s" % (name, T), "%d" % sum(1 for k in tabs if f(inv[k])), "the table of the substitutions: %s, %s" % (
                t, what))
        M.add("subOnept%s" % T, "%d" % len(ones), "the table of the substitutions: %s, the one-point integrals" % t)
    sun = sunset_counts(orders)
    if sun:
        for t in ("d3", "d4"):
            T = "Three" if t == "d3" else "Four"
            M.add("subSun%s" % T, "%d" % sun[t]["exact"], "the table of the substitutions: %s, the MPFs taken from their exact "
                  "values (the triangles with a sunset, row 14), the cores of its reduced units included" % t)
    return M.text()


def waves(orders, nd3, d4, lruns):
    """the triangles with a sunset computed in partial waves (the substitutions, row 14 of the table of the substitutions; integrators/waves):
    their counts, the resolutions and the accuracy of the exact values (the ledger's inputs exact), the error of an
    exact value against that of the sampled estimate it replaces (the assemblies' records), the largest share of the
    statistical variance that the MPFs with a sunset left sampled hold (d3asm.variance_r, the split var_r of the runs
    of d4: with the cured parts, the MPFs sampled with the cured surrogate), and the validation of the sampler on the
    triangles of single lines without a sunset (data/waves-rings.txt against the ledger's registers)"""
    import ledger_exact as EX  # noqa: E402
    M = Macros()
    sun = sunset_counts(orders)
    if not sun:
        return ""
    M.comment("the substitutions: the triangles with a sunset computed in partial waves (integrators/waves; check L30)")
    led = os.path.join(IN.HERE, "ledger")
    ex = exact_units(orders)
    M.add("sunUnitsThree", "%d" % len(ex["d3"]), "d3: the MPFs taken from their exact values")
    M.add("sunUnitsFour", "%d" % len(ex["d4"]), "d4: the MPFs taken from their exact values")
    M.add("sunCoresFour", "%d" % (sun["d4"]["exact"] - len(ex["d4"])),
          "d4: the smaller MPFs of its rewritten ones taken from their exact values")
    M.add("sunSampledFour", "%d" % sun["d4"]["sampled"], "d4: the MPFs of that form left sampled (cores included)")
    rel, heads = [], []
    for p, P in orders["parts"].items():
        rec = P.get("inputs", {}).get("exact")
        if not rec or not P.get("assembly", {}).get("exact"):
            continue
        vals, head = EX.read(os.path.join(IL.part_dir(led, p), rec["file"]))
        heads += head
        for x in vals.values():
            for g in (0, 1):
                rel.append(abs(x["A"][g] - x["B"][g]) / abs(x["A"][g]))
    rel.sort()
    res = {}
    for tag in ("A", "B"):
        h = [x for x in heads if x.startswith("# %s" % tag)][0]
        res[tag] = (re.search(r", P (\d+),", h).group(1), re.search(r"l <= (\d+) p \+ 40", h).group(1))
    M.add("sunPA", res["A"][0], "the largest momentum of the p integral of D, the values")
    M.add("sunLA", res["A"][1], "l <= this times p + 40, the values")
    M.add("sunPB", res["B"][0], "the same, the second resolution")
    M.add("sunLB", res["B"][1], "the same, the second resolution")
    M.add("sunAccMed", sci(rel[len(rel) // 2], 1), "the two resolutions: |A - B| / |A|, median over the values")
    big = [r for r in rel]
    M.add("sunAccMax", bound(big[-1]), "the same, largest: bound")
    r3, r4 = nd3["d3asm"]["exact"], d4["exact"]
    M.add("sunErrFrac", upto(100 * max(r3["err_ratio_max"], r4["err_ratio_max"]), 1),
          "the error of an exact value over that of the sampled estimate it replaces, largest, per cent, rounded up")
    vr4 = lruns["parts"]["d4"]["split"]["var_r"]
    share4 = lambda f, N: vr4[f]["dd"]["R"][N] / sum(v[N] for v in vr4[f]["dd"].values())
    vr3 = nd3["d3asm"]["variance_r"]
    share3 = lambda f, N: vr3[f][N].get("R", 0.0) / sum(vr3[f][N].values())
    top = 100 * max([share4(f, N) for f, _ in FN for N in range(5)] + [share3(f, N) for f, _ in FN for N in ("1", "4")])
    M.add("sunVarMax", upto(top, max(0, -math.floor(math.log10(top)))) if top > 0 else "0",
          "the share of the statistical variance held by the sampled MPFs with a sunset R (the cured keys), largest over "
          "d4 (dd, every function, N = 0..4) and d3 (dd, N = 1 and 4), per cent, rounded up to one significant digit "
          "(\"at most\")")
    # the sampler on the triangles without a sunset
    val = {}
    with open(IN.data_path("waves-rings.txt")) as fh:
        for line in fh:
            q = line.split()
            if q and not q[0].startswith("#"):
                val.setdefault(q[0], [None, None])[int(q[1])] = float(q[2])
    z = {"dd": [], "gd": [], "diff": []}
    for part in ("d3", "d4"):
        P = orders["parts"][part]
        units = IL.read_units(led, part, P["files"])
        stats = IL.Stats.read(led, part, P["files"], len(units))
        for pos, u in enumerate(units):
            m = val.get("%s:%d" % (part, u[0]))
            if m is None:
                continue
            e = IL.estimate(stats.regs(pos))
            for g, gn in enumerate(("dd", "gd")):
                z[gn].append((e["I"][g] - m[g]) / math.sqrt(e["C"][g][g]))
            if m[0] != m[1] and e["ediff2"] > 0:
                z["diff"].append(((e["I"][0] - e["I"][1]) - (m[0] - m[1])) / math.sqrt(e["ediff2"]))
    M.add("ringN", "%d" % len(z["dd"]), "the triangles of single lines without a sunset computed in partial waves")
    M.add("ringChi", span([sum(t * t for t in z[g]) / len(z[g]) for g in ("dd", "gd")], 2),
          "their sampled estimates against them: chi^2 / n, the two gauges")
    M.add("ringChiDiff", fixed(sum(t * t for t in z["diff"]) / len(z["diff"]), 2),
          "the same of the gauge difference, over the %d whose two gauges differ" % len(z["diff"]))
    M.add("ringMaxPull", upto(max(abs(t) for g in ("dd", "gd") for t in z[g]), 1), "their largest |pull|")
    return M.text()


def cured(orders, nd3, d4):
    """the MPFs with a sunset sampled with the cured surrogate of the R lines (the sampled integrals; the
    ledger's cured parts, instanton/ledger/README.md 'Cured parts'): their replicas, contributions, samples and device
    time (orders.json), the numbers taken from them by d3 and d4 and the validated ones against their exact values (the
    assemblies' records cured, d3 and d4 together); "" without cured parts"""
    parts = orders["parts"]
    names = [n for n, P in parts.items() if P["kind"] == "cured"]
    r4, r3 = d4.get("cured"), nd3.get("d3asm", {}).get("cured")
    if not names or not r4 or not r3:
        return ""
    M = Macros()
    M.comment("the sampled integrals: the MPFs with a sunset sampled with the cured surrogate of the R lines (the ledger's cured")
    M.comment("parts; check L31)")
    C_ = [c for n in names for c in parts[n]["contributions"]]
    M.add("curRep", "%d" % min(c["reps"] for c in C_), "the replicas of every MPF of the cured parts")
    M.add("curContribs", "%d" % len(C_), "the contributions of the cured parts")
    M.add("curSamples", sci(sum(c["samples"] for c in C_)), "their samples")
    M.add("curHours", fixed(sum(c["device_s"] for c in C_) / 3600, 1), "their device hours (H200)")
    M.add("curUnitsThree", "%d" % r3["replaced"]["units"], "d3: the MPFs taken from the cured parts")
    M.add("curUnitsFour", "%d" % r4["replaced"]["units"], "d4: the MPFs taken from the cured parts")
    M.add("curCoresFour", "%d" % r4["replaced"]["cores"],
          "d4: the smaller MPFs of its rewritten ones taken from the cured parts")
    # The MPFs of d4 with a sunset (row 4 of the table of the substitutions) that are not taken from the cured parts: neither d3 nor
    # d4 depends on them (check L31 (b)).  Its units among them have a two-point vertex of the mass counterterm,
    # whose coefficient is what the counterterm has beyond the tadpole and the sunset, zero in d = 3 (in the stored
    # lists of the second order, data/d2-terms-d3.json.xz, every such term has a coefficient made of cb1, cb2 and cb3
    # only); the others are smaller MPFs that only such units use.  paper.py stops if one of them is not so
    mp = subst_counts(orders)[0]["d4"][0]
    taken = set(k if isinstance(k, str) else "%s:%s" % tuple(k) for k in r4["keys"]["replaced"])
    rest = {k: v for k, v in mp.items() if re.search(r"\d-\d+R(,|\|)", v) and "%s:%d" % k not in taken}
    runits = [k for k in rest if k[0] == "d4"]
    rcores = [k for k in rest if k[0] != "d4"]
    bad = [k for k in runits if not bare_two_point(rest[k])] + [
        k for k in rcores if not all(bare_two_point(u) for u in SUBST_USERS.get(k, [""]))]
    if bad or len(runits) + len(rcores) != len(rest):
        raise SystemExit("paper.py: MPFs of d4 with a sunset that are not taken from the cured parts and have no "
                         "two-point vertex of the counterterm (or are used by a unit without one): %s" % bad[:5])
    M.add("curRestFour", "%d" % len(rest), "d4: the MPFs with a sunset not taken from the cured parts")
    M.add("curRestUnitsFour", "%d" % len(runits), "of them, the MPFs of d4 with a two-point vertex of the counterterm")
    M.add("curRestCoresFour", "%d" % len(rcores), "of them, the smaller MPFs that only such MPFs use")
    # the validated keys of the two assemblies, once each (a core may serve both): their pulls and values by label
    pulls, vals = collections.OrderedDict(), collections.OrderedDict()
    for r in (r3, r4):
        pulls.update(r["validation"]["pulls"])
        vals.update(r["validation"]["values"])
    M.add("curValN", "%d" % len(pulls),
          "the MPFs with exact values sampled with the cured surrogate as well (d3 and d4)")
    z = [[(p[g], 1.0 if vals[k][g] >= 0 else -1.0) for k, p in pulls.items() if p[g] is not None] for g in (0, 1)]
    M.add("curValChi", span([sum(t * t for t, s in x) / len(x) for x in z], 2),
          "their cured estimates against the exact values: chi^2 / n, the two gauges")
    R_ = min(c["reps"] for c in C_)
    M.add("curValChiExp", fixed((R_ - 1) / (R_ - 3), 2),
          "its expectation for errors estimated from curRep replicas, (R - 1) / (R - 3) (Student's t)")
    M.add("curValMean", fixed(max([sum(t * s for t, s in x) / len(x) for x in z], key=abs), 2),
          "their mean pull signed by the value (negative: low in magnitude), the larger in magnitude of the two gauges")
    M.add("curValMax", upto(max(abs(t) for x in z for t, s in x), 1), "their largest |pull|, rounded up")
    rel = sorted(v[4 + g] / abs(v[g]) for v in vals.values() for g in (0, 1) if v[g] != 0)
    M.add("curValErr", sci(rel[len(rel) // 2], 1),
          "their errors relative to the values, median over the keys and gauges")
    return M.text()


def sunset_counts(orders):
    """the triangles with a sunset of d3 and d4 as assembled (integrators/waves/tools/waveslib.py's rule): per target
    the MPFs of that form that are sampled (units that no reduction replaces, and cores of its reduced units) and how
    many of them are taken from their exact values; {} without exact values"""
    import ledger_w1 as W1  # noqa: E402
    sys.path.insert(0, os.path.join(os.path.dirname(IN.HERE), "integrators", "waves", "tools"))
    import waveslib as WL  # noqa: E402
    exact = exact_units(orders)
    if not any(exact.values()):
        return {}
    led = os.path.join(IN.HERE, "ledger")
    parts = orders["parts"]
    out = {}
    for t in ("d3", "d4"):
        src = W1.sources(led, t, parts[t]["assembly"]["replace"])
        form, ex = set(), set()
        for u in IL.read_units(led, t, parts[t]["files"]):
            if u[0] in src:
                r = src[u[0]]
                for k in r.forms[(t, u[0])][1]:
                    if WL.sunset(r.ktext[k]):
                        form.add((r.part, k))
                        if k in exact.get(r.part, {}):
                            ex.add((r.part, k))
            elif WL.sunset(u[4]):
                form.add((t, u[0]))
                if u[0] in exact[t]:
                    ex.add((t, u[0]))
        out[t] = dict(form=len(form), exact=len(ex), sampled=len(form) - len(ex))
    return out


def dims(orders, nd3, lruns):
    """the table of the points left to sample (the substitutions): the integrals of d3 and the MPFs of d3 and d4 by the number of points left to
    sample, 1 for quadratures only, as generated (d3's integrals), after the leaf rule of the production and after all
    the substitutions (the reduced units of the ledger, each with its largest core), with the share of the statistical
    variance of d3 (data/d3-leaf-d3.json, d3asm.variance_by_points) and of d4 (generated/instanton-runs.json, the split
    of d4 by class of unit, the cores of the reduced units in their own classes) that each holds, dd, N = 1; the macros
    of what limits the computation.  Returns the body of the table and the macros"""
    import ledger_w1 as W1  # noqa: E402
    led = os.path.join(IN.HERE, "ledger")
    parts = orders["parts"]
    cnt = collections.defaultdict(collections.Counter)
    now = {}
    exact = exact_units(orders)
    for t in ("d3", "d4"):
        src = W1.sources(led, t, parts[t]["assembly"]["replace"])
        units = IL.read_units(led, t, parts[t]["files"])
        for u in units:
            n = u[6]
            if u[0] in exact[t]:
                # taken from its exact value: no point left to sample
                n = 1
            elif u[0] in src:
                r = src[u[0]]
                ks = [k for k in r.forms[(t, u[0])][1] if k not in exact.get(r.part, {})]
                n = max([IL.points(r.ktext[k]) for k in ks] or [1])
            now[t, u[0]] = n
            cnt["mpf%s" % t[1]][u[6]] += 1
            cnt["mnow%s" % t[1]][n] += 1
    with lzma.open(os.path.join(led, "d3", parts["d3"]["inputs"]["units"]["file"]), "rt") as fh:
        U = json.load(fh)
    for r in U["integrals"].values():
        cnt["gen3"][r["points"]] += 1
        if r["key"] == "det":
            cnt["prod3"][1] += 1
            cnt["now3"][1] += 1
        else:
            cnt["prod3"][r["core"]] += 1
            cnt["now3"][now["d3", r["unit"]]] += 1
    FN = ("beta", "eta_phi2", "eta")

    def shares(var):
        """{f: {N: {points: share}}} from {f: {N: {class: variance}}}, the class led by its points"""
        out = {}
        for f in FN:
            out[f] = {}
            for N, v in var[f].items():
                tot = sum(v.values())
                out[f][N] = collections.Counter()
                for c, x in v.items():
                    out[f][N][int(re.match(r"\d+", c).group(0))] += x / tot
        return out
    d4var = lambda key: {f: {str(N): {c: x[N] for c, x in lruns["parts"]["d4"]["split"][key][f]["dd"].items()}
                             for N in range(5)} for f in FN}
    s3 = shares(nd3["d3asm"]["variance_by_points"])
    s4 = shares(d4var("var"))
    pc = lambda x: "%.0f" % (100 * x) if x >= 0.005 else ("0" if x == 0 else "$<1$")
    v = lambda k, n: "%d" % cnt[k][n]
    rows = []
    for n in range(1, 9):
        rows.append(" & ".join(["%d" % n, "%d" % (1 if n == 1 else 3 * n)] +
                               [v(k, n) for k in ("gen3", "prod3", "now3", "mpf3", "mnow3")] +
                               [pc(s3[f]["1"].get(n, 0)) for f in FN] + [v("mpf4", n), v("mnow4", n)] +
                               [pc(s4[f]["1"].get(n, 0)) for f in FN]) + "\\\\")
    tot = lambda k: "%d" % sum(cnt[k].values())
    rows += ["\\hline", " & ".join(["all", ""] + [tot(k) for k in ("gen3", "prod3", "now3", "mpf3", "mnow3")] +
                                   [""] * 3 + [tot("mpf4"), tot("mnow4")] + [""] * 3) + "\\\\"]
    M = Macros()
    M.comment("the substitutions, the table of the points left to sample: the points left to sample and the shares of the statistical variance (dd) they hold")
    M.add("dimsOneptThree", "%d" % cnt["now3"][1], "d3: the integrals left to quadratures only, after the full rule")
    M.add("dimsMpfOneFour", "%d" % cnt["mnow4"][1], "d4: the MPFs left to quadratures only, after the full rule")
    head = lambda name, what: [
        "%% generated/%s -- body of Table %s (%s; the shares of the statistical variance, dd, N = 1, per cent)." % (
            name, "the table of the points left to sample", what),
        "% WRITTEN BY instanton/paper.py (make -C instanton) from the instanton ledger, data/d3-leaf-d3.json and "
        "generated/instanton-runs.json: do not edit by hand."]
    return ("\n".join(head("dimstable.tex", "the integrals of d3 and the MPFs of d3 and d4 by the points left to "
                           "sample") + rows) + "\n", M.text())


def radial(rt):
    """the tests of the radial integrals of d3 and d4 (data/radial-tests.json, written by tools/radial-tests.py): the
    table of the propagators extended to r = 24, the whole sampling of radial integrals of d4, the order of their
    quadrature (the independent evaluations, "An independent sample of the radial integrals of d4" and "The radial tables against the
    quadrature")"""
    M = Macros()
    M.comment("the independent evaluations: the tests of the radial integrals of d3 and d4 (data/radial-tests.json, written by")
    M.comment("tools/radial-tests.py): the table of the propagators extended to r = 24, the whole sampling of radial")
    M.comment("integrals of d4, the order of the quadrature; changes of d3 and d4 in units of their errors (those of")
    M.comment("d3of, d4of), N = 0..4, both gauges")
    A, P, W, Q, O = rt["assembly"], rt["mpf"], rt["whole"], rt["quadrature"], rt["onept"]
    big = lambda t, fs: max(abs(x[0] if isinstance(x, list) else x) for f in fs for g in ("dd", "gd") for x in t[f][g])
    M.add("extDThreeEta", upto(big(A["r24"]["d3"], ("eta",)), 3),
          "every one-point integral on the table extended to r = 24: |change of d3(eta)| / its error, rounded up")
    M.add("extDFourEta", upto(big(A["r24"][RT_D4], ("eta",)), 3), "the same for d4(eta)")
    M.add("extOther", upto(max(big(A["r24"][x], ("beta", "eta_phi2")) for x in ("d3", RT_D4)), 3),
          "the same for beta and eta_phi2, d3 and d4")
    M.add("extMpfThree", grouped(P["units"]["d3"]), "the MPFs of d3 sampled again on the two tables")
    M.add("extMpfFour", grouped(P["units"]["d4"]), "the MPFs of d4 sampled again on the two tables")
    L3, L4 = P["largest_d3"], P["largest_" + RT_D4]
    M.add("extShiftDThree", pm(L3["value"], L3["error"]),
          "their change of d3(eta) / its error, where it is largest (%s gauge)" % L3["gauge"])
    M.add("extShiftN", "%d" % L3["N"], "the N of extShiftDThree")
    M.add("extShiftDFour", pm(L4["value"], L4["error"]),
          "their change of d4(eta) / its error, where it is largest (%s gauge, N = %d)" % (L4["gauge"], L4["N"]))
    SR = P["single_rel"]
    M.add("extSingleMed", sci(SR["r2_median"], 1),
          "single MPFs: |dI/I| between the two tables, median over those with (x_i - x_j)^2 (significant changes)")
    M.add("extSingleMax", sci(SR["max"], 1), "the same, largest")
    s1 = abs(P["single_d3_eta"]["value"])
    fifths = int(round(5 * s1))
    assert 1 <= fifths <= 4 and abs(5 * s1 - fifths) < 0.5
    M.add("extSingleFrac", "%s fifth%s" % (DIGITS[fifths], "" if fifths == 1 else "s"),
          "the change of d3(eta) by one MPF alone in units of its error (%.3f), to the nearest fifth (text)" % s1)
    H = W["h025"]["all"]
    M.add("wholeLines", grouped(W["lines"]), "the radial integrals of d4 sampled whole")
    M.add("wholeOf", grouped(W["of"]), "the radial integrals of d4")
    M.add("wholeTop", "%d" % W["top"], "of those sampled whole, the ones that weigh most in d4 (largest |a D| / stat)")
    M.add("wholePoints", "%s to %s" % (DIGITS[W["points"][0]], DIGITS[W["points"][1]]), "their points")
    M.add("wholeSamples", sci(W["samples_per_table"], 1), "their samples per table of the propagators")
    M.add("wholeHours", fixed(W["device_hours"], 1), "the device hours of the run (H200, both tables)")
    M.add("wholeValues", grouped(H["n"]), "the values compared: integrals times gauges")
    M.add("wholeChi", fixed(H["chi2"] / H["n"], 2), "chi^2 / n of the pulls (whole - tabulated) / error")
    assert len(W["replicas"]) == 1
    M.add("wholeReps", "%d" % W["replicas"][0], "the replicas of every integral, from which its error is estimated")
    M.add("wholeChiExp", fixed(W["expected"]["chi2_n"], 2),
          "the expected chi^2 / n for errors from that many replicas, (R - 1) / (R - 3) (Student's t)")
    M.add("wholeRobust", fixed(H["robust_scale"], 2), "the robust scale of the pulls, 1.4826 median |pull|")
    M.add("wholeRobustExp", fixed(W["expected"]["robust_scale"], 2), "its expectation for errors from that many replicas")
    S2 = rt["second"]
    gf = S2["gauge_error_factor"]
    M.add("wholeMean", pm_sci(H["mean_rel"], H["err"] * gf), "the weighted mean relative difference (whole - "
          "tabulated); its error as if the two gauges, which share their samples, were fully correlated (times sqrt 2)")
    for tag, key in (("Low", "points 2-3"), ("Six", "points 6-6"), ("High", "points 7-8")):
        M.add("wholeMeanErr%s" % tag, sci(W["h025"][key]["err"] * gf, 1),
              "the error of the same mean for the integrals of %s (times sqrt 2)" % key)
    P23 = W["h025"]["points 2-3"]
    M.add("wholeLowMaxPull", fixed(P23["max_pull"], 1), "the largest |pull| of the integrals of two and three points")
    M.add("wholeLowChi", fixed(P23["chi2"] / P23["n"], 2), "chi^2 / n of their pulls, both gauges")
    assert P23["max_pull"] == H["max_pull"] and P23["chi2"] / P23["n"] == max(
        x["chi2"] / x["n"] for k, x in W["h025"].items() if k.startswith("points "))
    T = W["h025"]["kind t44"]
    assert T["mean_rel"] < 0
    M.add("wholeTfour", pm_sci(-T["mean_rel"], T["err"] * gf),
          "the same for the integrals with the radial table of x^2, in absolute value (they are lower)")
    M.add("wholeTfourBias", pow10_above(W["t44"]["bias_eta"]),
          "the change of d4(eta) / its error from that bias on all of them, largest over N and gauges: bound")
    A4, B4, D3 = S2["t44"], S2["pt23"], S2["d3"]
    assert A4["replicas"] == B4["replicas"] == D3["replicas"] and len(D3["replicas"]) == 1
    M.add("secondReps", "%d" % D3["replicas"][0], "the replicas of the second whole sampling")
    M.add("secondTfourLines", "%d" % A4["lines"], "the integrals with the radial table of x^2 sampled again")
    M.add("secondTfourGain", "%d" % round(A4["samples"] / A4["first_samples"]), "their samples / those of the first")
    M.add("secondTfour", pm_sci(A4["new"]["mean_rel"], A4["new"]["err"] * gf),
          "their weighted mean relative difference (whole - tabulated), error times sqrt 2 as for wholeMean")
    M.add("secondLowLines", "%d" % B4["lines"], "the integrals of two and three points of the sample sampled again")
    M.add("secondLow", pm_sci(B4["new"]["mean_rel"], B4["new"]["err"] * gf), "the same mean for them")
    M.add("secondLowMaxPull", upto(B4["new"]["max_pull"], 1), "their largest |pull|, rounded up")
    M.add("secondDThreeLines", "%d" % D3["lines"], "the radial integrals of d3 sampled whole again")
    M.add("secondDThreeSamples", sci(D3["samples"], 1), "their samples per table of the propagators")
    # the 72 of d3: the second sampling, the third (four times the samples) and the two combined, at one exponent
    TH = rt["third"]
    k3 = dec(D3["new"]["mean_rel"]).adjusted()
    M.add("secondDThree", pm_sci_at(D3["new"]["mean_rel"], D3["new"]["err"] * gf, k3, 2), "the same mean for them")
    M.add("thirdGain", "%d" % round(TH["gain"]), "the third whole sampling of the 72: its samples / the second's")
    M.add("thirdDThree", pm_sci_at(TH["new"]["mean_rel"], TH["new"]["err"] * gf, k3, 2),
          "the same mean in the third whole sampling")
    M.add("thirdPairChi", fixed(TH["pairs"]["chi2"] / TH["pairs"]["values"], 2),
          "chi^2 / n of the pulls of the third - the second, integral by integral, both gauges")
    M.add("thirdPairValues", "%d" % TH["pairs"]["values"], "their values")
    M.add("thirdPairMaxPull", upto(TH["pairs"]["max_pull"], 1), "their largest |pull|, rounded up")
    # the means of the two samplings: on opposite sides of the tabulated values, their difference in units of its
    # error, each error with the factor gf (sqrt 2: the two gauges share their samples) as printed; the combination's
    # error is scaled by that factor (the scale factor of discordant measurements), and a common bias as large as the
    # second's mean bounds its effect on d3
    m2, m3 = D3["new"]["mean_rel"], TH["new"]["mean_rel"]
    assert m2 * m3 < 0, "the two samplings are no longer on opposite sides of the tabulated values"
    sdiff = abs(m2 - m3) / (gf * math.hypot(D3["new"]["err"], TH["new"]["err"]))
    scale = max(1.0, sdiff)
    M.add("thirdMeanSigma", fixed(sdiff, 1),
          "|the mean of the second - that of the third| / the error of their difference (the scale factor)")
    ecomb = TH["combined"]["err"] * gf * scale
    M.add("combDThree", pm_sci_at(TH["combined"]["mean_rel"], ecomb, k3, 2),
          "the same mean of the two combined, integral by integral by inverse variance (replica errors), its error "
          "times thirdMeanSigma")
    assert abs(TH["combined"]["mean_rel"]) < 2 * ecomb
    B3 = D3["bias"]
    assert B3["mean_rel"] == m2 and abs(TH["combined"]["mean_rel"]) + ecomb <= abs(m2)
    M.add("secondDThreeBias", upto(B3["largest"], 2),
          "the change of d3 / its error from a common relative bias of all its %d radial integrals as large as the "
          "mean of the second sampling of the 72, largest over N, functions and gauges, rounded up" % B3["lines"])
    M.add("secondDThreeBiasLines", grouped(B3["lines"]), "the radial integrals of d3")
    # the paired changes r24 - h025 of the whole sampling against those of the radial tables, and the order of the
    # quadrature on the five integrals examined
    PR = W["paired"]
    near10 = lambda x: "10^{%d}" % round(math.log10(x))
    M.add("pairedPrec", near10(PR["precision"]["median"]),
          "the relative error of the paired change of the whole sampling, median: the nearest power of ten")
    M.add("pairedChi", fixed(PR["chi2"], 0), "chi^2 of the paired changes, whole sampling - radial tables")
    M.add("pairedValues", "%d" % PR["values"], "their values: integrals times gauges")
    M.add("pairedMaxPull", fixed(PR["max_pull"], 0), "their largest |pull|")
    M.add("pairedPrecPulled", near10(PR["pulled"]["median"]),
          "the relative error of the paired change where |pull| > 5, median: the nearest power of ten")
    M.add("quadLines", DIGITS[len(Q["lines"])], "the radial integrals of d4 examined at the orders 24, 48, 96")
    q24 = [abs(x) for p in Q["pulls"].values() for x in p["q24"]]
    M.add("quadPullMin", fixed(min(q24), 0), "the smallest |pull| of their paired changes at q 24")
    M.add("quadPullMax", fixed(max(q24), 0), "the largest")
    M.add("quadPullTwice", upto(Q["q48_largest"], 1), "the largest |pull| at q 48, rounded up")
    M.add("quadFourLines", DIGITS[Q["q96_lines"]], "the integrals examined at q 96")
    M.add("quadPullFour", upto(Q["q96_largest"], 1), "the largest |pull| at q 96, rounded up")
    med = sorted(O[p]["q48"]["median"] for p in ("d3", "d4"))
    lo, hi = sci(med[0], 1), sci(med[1], 1)
    same = "\\times" in lo and "\\times" in hi and lo.split("\\times")[1] == hi.split("\\times")[1]
    M.add("quadMedLow", lo.split("\\times")[0] if same else lo, "|I(q 48) / I(q 24) - 1| of the radial integrals, "
          "median, d3 and d4: the smaller (without the power of ten when it is that of the larger)")
    M.add("quadMedHigh", sci(med[1], 1), "the larger")
    M.add("quadTenth", pow10_below(min(O[p]["q48"]["p90"] for p in ("d3", "d4"))),
          "the same, 90%: a power of ten below both")
    M.add("quadDThree", upto(big(A["q48"]["d3"], ("beta", "eta_phi2", "eta")), 3),
          "every one-point integral at twice the order: |change of d3| / its error, rounded up")
    M.add("quadDFour", bound(big(A["q48"][RT_D4], ("beta", "eta_phi2", "eta"))), "the same for d4: bound")
    return M.text()


# ------------------------------------------------------------------------------------------- the worked example
EXAMPLE = 1020               # the integral of the multi-point list of d3 followed in the worked example (panel (a) of the figure of the reductions)
EXAMPLE_SPEC = "4|1;1;Phi;Phi|0-1L,0-1L,0-2L,0-2L,1-2L,1-3L,3-3H||0"   # its key in the manifests of d3
# its neutral identifier (theories/IDENTIFIER.md), the name the text and the figure of the worked example use: the text
# types the integrand in this labelling (x_0 .. x_3 the vertices of the identifier), so it is held fixed here
EXAMPLE_ID = "[V=1,1,Phi,Phi;E=0-1:L,0-1:L,0-2:L,0-3:L,1-2:L,1-2:L,3-3:H]"
EXAMPLE_SCALE = -5           # the MPF and its first computation are quoted in units of 10^EXAMPLE_SCALE
EXAMPLE_TAB_SCALE = -10      # the correction of the table in units of 10^EXAMPLE_TAB_SCALE


def breakable(key):
    "a key or identifier of an integral for \\texttt in the text: a line may break after each of its separators"
    return "".join(ch + ("\\allowbreak " if ch in ",;" and i < len(key) - 1 else "") for i, ch in enumerate(key))


def spec_graph(spec):
    """the key of an integral of the manifests of d3 (n|weights|lines|r2|sub, higher/d2.py spec(); the leaf plan's
    keys add a trailing field) as an identifier.Graph, through the Wick key it abbreviates"""
    n, ws, ls, r2, sub = spec.split("|")[:5]
    pts = tuple(() if w == "1" else (w,) for w in ws.split(";"))
    assert len(pts) == int(n)
    eds = []
    for e in ls.split(","):
        m = re.match(r"(\d+)-(\d+)([A-Za-z][A-Za-z0-9:.]*)$", e)
        eds.append((int(m.group(1)), int(m.group(2)), m.group(3)))
    pairs = tuple(tuple(int(t) for t in p.split("-")) for p in r2.split(",") if p)
    return ID.from_wick_key((pts, tuple(eds), pairs, ()), sub == "1")


def example_figure(g, leaf, partner, figures):
    """Panel (a) of the figure of the reductions written by theories/drawgraph.py from the identifier: page 1 the integral in the labelling of
    its identifier, page 2 the MPF after the leaf rule, the same graph without the leaf, in the names of page 1, the
    partner of the leaf marked f (the radial table it carries)"""
    rules = DG.load_rules()
    keep = [i for i in range(len(g.vertices)) if i != leaf]
    new = {old: k for k, old in enumerate(keep)}
    mpf = ID.Graph([g.vertices[i] for i in keep], [(new[i], new[j], c) for i, j, c in g.edges if leaf not in (i, j)])
    pages = [DG.page(1, g, rules, discs=[leaf], radius=RED_RADIUS,
                     comment="1 (panel a, left): the integral %d of the multi-point list of d3, %s; its leaf on a disc"
                     % (EXAMPLE, ID.identifier(g))),
             DG.page(2, mpf, rules, names=["x_%d" % i for i in keep], marks={new[partner]: "f"}, as_given=True,
                     radius=RED_RADIUS,
                     comment="2 (panel a, right): the MPF after the leaf rule (x_%d integrated out into the radial "
                             "table f carried by x_%d), in the names of the first graph" % (leaf, partner))]
    head = ("example.mp -- WRITTEN BY instanton/paper.py (example_figure, through theories/drawgraph.py) from the "
            "identifier of the\nworked example and the glyphs table of theories/instanton-ON.json: do not edit by hand.\n"
            "Panel (a) of the figure of the reductions of the large-order paper (the worked example): the integral %d of the "
            "multi-point list of d_3\nas the generator names it (page 1) and the multi-point factor it reduces to by "
            "the leaf rule (page 2), in the symbols of\nthe table of the elements.  Glyph k is written to example-k.eps; the "
            "paper's Makefile converts them and merges them into the\npages of example.pdf: MPINPUTS=../../feyncad: "
            "mpost -tex=latex example.mp" % EXAMPLE)
    IN.write_text(os.path.join(figures, "example.mp"), DG.document(pages, rules, head))
    return mpf


# the figure of the reductions: three MPFs of the ledger reduced by the substitutions of the table of the substitutions: a star whose leaves
# all go, a ring that the expansion of (x - y)^2 opens, and an MPF of which a triangle with the sunset is left
REDUCTIONS = (("d3", 3007384), ("d4", 13622), ("d4", 13486))
RED_RADIUS = 9.5                    # the radius of the polygons of that figure, mm


def key_graph(key):
    """the Graph of an MPF key of the ledger ('n|weights|lines|r2|sub|...') whose points all have the weight 1, in
    the labelling of the key: its lines, a link X2 for every factor (x_i - x_j)^2 and the decoration sub for a G_0
    subtraction"""
    f = key.split("|")
    n = int(f[0])
    assert f[1].split(";") == ["1"] * n, key
    edges = []
    for e in f[2].split(","):
        a, b = e.split("-")
        j = len(b.rstrip("ABCDEFGHIJKLMNOPQRSTUVWXYZ"))
        edges.append(tuple(sorted((int(a), int(b[:j]))) + [ID._legacy_line(b[j:])]))
    for e in f[3].split(","):
        if e:
            edges.append(tuple(sorted(map(int, e.split("-"))) + ["X2"]))
    return ID.from_text("[V=%s;E=%s%s]" % (",".join(["1"] * n), ",".join("%d-%d:%s" % e for e in sorted(edges)),
                                           ";D=sub" if f[4] == "1" else ""))


def placed(g, order):
    """the Graph g with its vertices in the order given (vertex order[k] of g becomes vertex k): the order of the
    points on the polygon of a drawing, which theories/drawgraph.py takes from the labelling (as_given)"""
    new = {old: k for k, old in enumerate(order)}
    assert sorted(order) == list(range(len(g.vertices)))
    return ID.Graph([g.vertices[i] for i in order],
                    sorted(tuple(sorted((new[i], new[j]))) + (c,) for i, j, c in g.edges), g.decorations)


def reductions(orders, figures):
    """the figure of the reductions written by theories/drawgraph.py from the MPFs REDUCTIONS of the ledger, with the macros
    of its caption: the numbers of one-point integrals and of MPFs that their reduced forms hold (the reduction files
    of the parts that reduce them, ledger_w1).  The points are placed on the polygons by hand (placed()): the point
    that carries the tables at the top and no two lines crossing; the factor (x - y)^2 is a side of the polygon,
    labelled outside it; the points that are integrated out sit on grey discs and the point that carries the result is marked
    x, as in the table of the substitutions."""
    import ledger_w1 as W1  # noqa: E402
    led = os.path.join(IN.HERE, "ledger")
    parts = orders["parts"]
    rules = DG.load_rules()
    src = {t: W1.sources(led, t, parts[t]["assembly"]["replace"]) for t in ("d3", "d4")}
    keys = {t: {u[0]: u[4] for u in IL.read_units(led, t, parts[t]["files"])} for t in ("d3", "d4")}

    def form(t, uid):
        """(the one-point terms, the cores' key texts) of the reduced form of unit uid of part t"""
        r = src[t][uid]
        ones, cores = 0, []
        with IL.openf(os.path.join(IL.part_dir(led, r.part), r.P["inputs"]["reduction"]["file"])) as fh:
            for line in fh:
                p = line.split()
                if p and p[0] == t and int(p[1]) == uid:
                    s = [f for f in p[3:] if f[0] == "S"]
                    ones += not s
                    cores += [r.ktext[int(f[1:])] for f in s]
        return ones, cores

    nb = lambda g, i, link=False: sorted({(set(e[:2]) - {i}).pop() for e in g.edges
                                          if i in e[:2] and e[0] != e[1] and (e[2] == "X2") == link})
    star, ring, tri = [key_graph(keys[t][uid]) for t, uid in REDUCTIONS]
    forms = [form(t, uid) for t, uid in REDUCTIONS]
    ids = [ID.identifier(g) for g in (star, ring, tri)]
    # (a) the star: every point but one hangs from it by one line, and nothing is left to sample; the centre on top
    n = len(star.vertices)
    centre, = [i for i in range(n) if len(nb(star, i)) > 1]
    leaves = [i for i in range(n) if i != centre]
    assert all(nb(star, i) == [centre] for i in leaves) and forms[0][0] > 0 and not forms[0][1]
    order = leaves[:n // 2] + [centre] + leaves[n // 2:]
    star = placed(star, order)
    pa = dict(discs=[k for k, i in enumerate(order) if i != centre], marks={order.index(centre): "x"})
    # (b) the ring: without its link X2 it is a chain, drawn from one end of the link to the other, the link on the
    # bottom side; nothing is left to sample, and the chain is integrated towards its last point
    (a, b), = [e[:2] for e in ring.edges if e[2] == "X2"]
    order = [a]
    while order[-1] != b:
        order += [i for i in nb(ring, order[-1]) if i not in order]
        assert len(order) <= len(ring.vertices)
    assert len(order) == len(ring.vertices) and forms[1][0] > 0 and not forms[1][1]
    ring = placed(ring, order)
    chain = ID.Graph(ring.vertices, [e for e in ring.edges if e[2] != "X2"], ring.decorations)
    last = len(order) - 1
    # (c) the points of the link X2 go; the MPFs left hold the sunset between two points tied to the third, on top
    gone = sorted({i for e in tri.edges if e[2] == "X2" for i in e[:2]})
    (r1, r2), = [e[:2] for e in tri.edges if e[2] == "R"]
    held, = [i for i in range(len(tri.vertices)) if i not in gone and i not in (r1, r2)]
    assert all(nb(tri, i) == [held] for i in gone) and len(gone) == 2 and not forms[2][0] and forms[2][1]
    for k in forms[2][1]:
        f = k.split("|")
        assert int(f[0]) == 3 and sorted(f[2].split(",")) == ["0-1L", "0-2L", "1-2R"], k
    order = [r1, r2, held, gone[0], gone[1]]            # the sunset on the left side, the factor on the right
    tri = placed(tri, order)
    at = {0: 0, 2: 1, 1: 2}                             # the MPFs left: x at the top, the sunset on the bottom side
    core = ID.Graph([tri.vertices[0], tri.vertices[2], tri.vertices[1]],
                    sorted(tuple(sorted((at[i], at[j]))) + (c,) for i, j, c in tri.edges if i in at and j in at))
    kw = dict(names=False, as_given=True, radius=RED_RADIUS, outside=("X2",))
    pages = [DG.page(1, star, rules, comment="1 (panel a): MPF %d of %s, %s; its leaves on discs, x carries their "
                     "tables" % (REDUCTIONS[0][1], REDUCTIONS[0][0], ids[0]), **pa, **kw),
             DG.page(2, ring, rules, comment="2 (panel b, left): MPF %d of %s, %s"
                     % (REDUCTIONS[1][1], REDUCTIONS[1][0], ids[1]), **kw),
             DG.page(3, chain, rules, discs=list(range(last)), marks={last: "x"},
                     comment="3 (panel b, right): the same without its factor (x - y)^2, a chain integrated towards "
                             "x", **kw),
             DG.page(4, tri, rules, discs=[3, 4], marks={2: "x"}, comment="4 (panel c, left): MPF %d of %s, %s; the "
                     "points of its factor (x - y)^2 on discs, x carries their tables"
                     % (REDUCTIONS[2][1], REDUCTIONS[2][0], ids[2]), **kw),
             DG.page(5, core, rules, marks={1: "x,\\ T(|x|)"},
                     comment="5 (panel c, right): the MPFs left of it, with the tables T on x", **kw)]
    head = ("reductions.mp -- WRITTEN BY instanton/paper.py (reductions, through theories/drawgraph.py) from three "
            "MPFs of the\ninstanton ledger and the glyphs table of theories/instanton-ON.json: do not edit by hand.\n"
            "the figure of the reductions of the large-order paper (the substitutions): MPFs reduced by the substitutions of Table "
            "the table of the substitutions, in the\nsymbols of the table of the elements and of that table (the points integrated out on grey "
            "discs, x the point that carries the\nresult), their points on regular polygons in an order chosen for "
            "the figure.  Glyph k is written to\nreductions-k.eps; the paper's Makefile converts them and merges "
            "them into the pages of reductions.pdf:\nMPINPUTS=../../feyncad: mpost -tex=latex reductions.mp")
    IN.write_text(os.path.join(figures, "reductions.mp"), DG.document(pages, rules, head))
    M = Macros()
    M.comment("the figure of the reductions (instanton/paper.py reductions(): MPFs %s of the ledger and their reduced forms in the"
              % ", ".join("%d of %s" % (uid, t) for t, uid in REDUCTIONS))
    M.comment("parts that reduce them)")
    M.add("redStarOnept", "%d" % forms[0][0], "panel a: the one-point integrals that the star becomes")
    M.add("redStarPoints", "%d" % n, "panel a: its points")
    M.add("redRingOnept", "%d" % forms[1][0], "panel b: the one-point integrals that the ring becomes")
    M.add("redTriMpfs", "%d" % len(forms[2][1]), "panel c: the MPFs left")
    M.add("redTriPoints", "3", "panel c: their points")
    return M.text()


def example(nd3, figures):
    """the macros of the worked example of the worked example: integral EXAMPLE of d3 from the generator (the multi-point
    manifest, data/d3-manifest-multipoint.json.xz) through the leaf rule (ledger/d3/inputs/d3-units.json.xz) to its
    MPF in the instanton ledger (ledger/d3), with the correction of its table (data/d3-gpu-table.txt.xz) and its first
    computation, sampled whole (data/d3-gpu-multipoint.txt.xz); nd3 is the recomputed d3 (data/d3-leaf-d3.json).
    Writes the figure of the worked example (figures/example.mp) from the identifier of the integral on the way."""
    M = Macros()
    M.comment("the worked example: the worked example, integral %d of the multi-point list of d3 (instanton/paper.py example(): the"
              % EXAMPLE)
    M.comment("manifest, the leaf plan and the registers of the instanton ledger, the correction of the table and the")
    M.comment("first computation; \\exKey is its neutral identifier, \\exMpfKey the neutral identifier of its MPF: text, for")
    M.comment("\\texttt)")
    man = D3.manifest("multipoint")
    x = [y for y in man["integrals"] if y["id"] == EXAMPLE][0]
    assert x["spec"] == EXAMPLE_SPEC and not x["sub"]
    g = spec_graph(x["spec"])
    ident = ID.identifier(g)
    assert ident == EXAMPLE_ID, ident
    g = ID.from_text(ident)                  # the graph in the labelling of its identifier: the names x_k of the text
    M.add("exKey", breakable(ident), "its neutral identifier, the name the generator gives it (text, breakable)")
    M.add("exPoints", "%d" % len(g.vertices), "its points")
    assert len(g.vertices) == x["points"]
    (piece, pc), = x["pieces"].items()
    assert len(set(pc)) == 1
    frac = Fraction(pc[0]).limit_denominator(1000)
    assert frac == pc[0] and piece == "X3"
    M.add("exPieceCoef",
          "%d" % frac if frac.denominator == 1 else "\\frac{%d}{%d}" % (frac.numerator, frac.denominator),
          "its coefficient in the piece %s, as the generator writes it" % piece)
    c = x["coef"]["beta"][1]
    assert all(abs(x["coef"][f][N] - c) <= 1e-9 * abs(c) for f, _ in FN for N in range(5))
    A3 = c / float(frac)             # the manifests multiply by A^3 rounded to two decimals
    assert abs(A3 - man["constants"]["A"] ** 3) <= 1e-5 * A3
    M.add("exCoef", sci(c, 3),
          "its coefficient in d3, every function and N: A^3 times the above, with the A^3 of the manifests (%s)"
          % ("%.2f" % A3))
    # the leaf rule, in the labelling of the identifier
    nb = collections.defaultdict(set)
    for i, j, _ in g.edges:
        if i != j:
            nb[i].add(j)
            nb[j].add(i)
    leaves = [i for i in range(len(g.vertices)) if len(nb[i]) == 1]
    assert len(leaves) == 1
    leaf, partner = leaves[0], min(nb[leaves[0]])
    M.add("exLeaf", "%d" % leaf, "the leaf: the point all of whose lines go to one other point")
    M.add("exLeafPartner", "%d" % partner, "that point")
    mpf = example_figure(g, leaf, partner, figures)
    orders = IL.load_orders(IL.LEDGER)
    P = orders["parts"]["d3"]
    with lzma.open(os.path.join(IL.part_dir(IL.LEDGER, "d3"), P["inputs"]["units"]["file"]), "rt") as fh:
        U = json.load(fh)
    r = U["integrals"][str(EXAMPLE)]
    uid = U["idbase"] + EXAMPLE
    assert r["spec"] == x["spec"] and r["unit"] == uid and r["core"] == x["points"] - 1 and len(r["tables"]) == 1
    # the MPF of the leaf plan (its table point T<k> a weight-1 point) is the graph of panel b
    assert ID.identifier(spec_graph(re.sub(r"T\d+", "1", r["key"]))) == ID.identifier(mpf)
    M.add("exMpfKey", breakable(ID.identifier(mpf)), "the MPF after the leaf rule, its neutral identifier (the graph of "
          "panel (a) of the figure of the reductions, the point that carries the table a weight-1 point; text, breakable)")
    M.add("exMpfPoints", "%d" % r["core"], "its points")
    M.add("exMpfDim", "%d" % (3 * r["core"]), "its sampled coordinates, 3n (the rotations included)")
    # the ledger
    units = IL.read_units(IL.LEDGER, "d3", P["files"])
    stats = IL.Stats.read(IL.LEDGER, "d3", P["files"], len(units))
    pos = [k for k, u in enumerate(units) if u[0] == uid][0]
    assert units[pos][4] == r["key"] and units[pos][5] == 1 and units[pos][6] == r["core"]
    M.add("exMpfComponents", "%d" % units[pos][5], "its mixture components")
    e = IL.estimate(stats.regs(pos))
    # the production and the run added for eta's gauge difference (the text: "contributions", plural)
    assert len(e["runs"]) == 2 and e["runs"][0]["seed"] == P["contributions"][0]["seed"]
    M.add("exMpfContribs", "%d" % len(e["runs"]), "the contributions of the ledger that sampled it")
    M.add("exReplicas", "%d" % e["R"], "its replicas in the ledger")
    M.add("exSamples", sci(e["N"]), "its samples in the ledger")
    M.add("exScale", "10^{%d}" % EXAMPLE_SCALE, "the unit of the values of the MPF below")
    sc = 10.0 ** -EXAMPLE_SCALE
    I, eI = e["I"][0], math.sqrt(e["C"][0][0])
    M.add("exIdd", with_err(I * sc, eI * sc), "the MPF in the delta gauge, from the ledger, in that unit")
    M.add("exIgd", with_err(e["I"][1] * sc, math.sqrt(e["C"][1][1]) * sc), "the same in the Gaussian gauge")
    # the correction of the table of the propagators, measured on the integral itself
    t = TC.read()["integrals"][EXAMPLE]
    assert t["list"] == "multipoint"
    ts = 10.0 ** -EXAMPLE_TAB_SCALE
    M.add("exTabScale", "10^{%d}" % EXAMPLE_TAB_SCALE, "the unit of the corrections of the table below")
    C, eC = t["dd"]["C"]
    M.add("exTabC", with_err(C * ts, eC * ts),
          "the correction of the table of the propagators, delta gauge, in that unit")
    M.add("exTabOrder", fixed(t["dd"]["p"], 1), "its measured order p (D2/D1 = 2^-p), delta gauge")
    M.add("exTabCgd", with_err(t["gd"]["C"][0] * ts, t["gd"]["C"][1] * ts), "the same in the Gaussian gauge")
    M.add("exTabOrderGd", fixed(t["gd"]["p"], 1), "the same in the Gaussian gauge")
    # its contribution to d3(beta) at N = 1
    v = c * (I + C)
    ev = math.hypot(c * eI, c * eC)
    M.add("exContribBeta", with_err(v, ev), "coefficient x (MPF + correction): its contribution to d3(beta), N = 1, "
          "delta gauge, with its error")
    d3b = nd3["N"]["1"]["dd"]["d3"]["beta"]
    M.add("exFracVar", sci((c * eI) ** 2 / d3b["error_total"] ** 2, 1),
          "the square of its statistical error over the variance (error_total^2) of d3(beta), N = 1")
    # the first computation of d3: the same integral sampled whole
    cls, runs, dup = D3.load_runs("multipoint")
    old = D3.combine(cls, {y["id"]: y["spec"] for y in man["integrals"]})[EXAMPLE]
    M.add("exFirstRep", "%d" % old["R"], "the first computation of d3: the replicas of the integral, sampled whole")
    M.add("exFirstSamples", sci(old["N"]), "its samples there")
    M.add("exFirst", with_err(old["dd"][0] * sc, old["dd"][1] * sc), "its value there, delta gauge, in the unit above")
    pulls = {g: (e["I"][k] - old[g][0]) / math.hypot(math.sqrt(e["C"][k][k]), old[g][1])
             for k, g in enumerate(("dd", "gd"))}
    M.add("exPullDd", fixed(pulls["dd"], 1), "(ledger - first computation) / the error of the difference, delta gauge")
    M.add("exPullGd", fixed(pulls["gd"], 1), "the same in the Gaussian gauge")
    chi = nd3["d3asm"]["per_integral_chi2"]
    M.add("exReducedChi", span([chi["reduced|%s" % g][0] / chi["reduced|%s" % g][1] for g in ("dd", "gd")], 2),
          "chi^2 / n of the same pulls over the integrals reduced to a smaller MPF, both gauges")
    M.add("dThreeIntChi", span([v[0] / v[1] for v in chi.values()], 2),
          "chi^2 / n of the pulls between the two computations of d3, integral by integral: the range over the "
          "three kinds of integrals and the two gauges")
    M.add("dThreeIntMaxPull", fixed(max(v[2] for v in chi.values()), 1), "the largest of those pulls")
    # their expectation: errors from the replicas of the two computations (the radial integrals of the recomputation
    # exact), Student's t with the Welch-Satterthwaite degrees of freedom of each pull, R - 1 on each side
    old = {}
    for name, key in (("multipoint", "integrals"), ("low", "specs")):
        cl, _, _ = D3.load_runs(name)
        old.update(D3.combine(cl, {y["id"]: y["spec"] for y in D3.manifest(name)[key]}))
    upos = {u[0]: k for k, u in enumerate(units)}
    exp = collections.defaultdict(lambda: [0, 0.0, 0.0])        # n, sum of E z^2, sum of Var z^2
    for i, r in U["integrals"].items():
        o = old[int(i)]
        if r["key"] == "det":
            kind, eu = "onept", None
        else:
            kind, eu = ("unchanged" if r["core"] == r["points"] else "reduced"), IL.estimate(stats.regs(upos[r["unit"]]))
        for k, g in enumerate(("dd", "gd")):
            a2, nu = o[g][1] ** 2, o["R"] - 1.0
            if eu is not None:
                b2 = eu["C"][k][k]
                nu = (a2 + b2) ** 2 / (a2 ** 2 / nu + b2 ** 2 / (eu["R"] - 1.0))
            ez2 = nu / (nu - 2)
            x = exp["%s|%s" % (kind, g)]
            x[0] += 1
            x[1] += ez2
            x[2] += 3 * nu * nu / ((nu - 2) * (nu - 4)) - ez2 * ez2
    assert sorted(exp) == sorted(chi) and all(exp[k][0] == chi[k][1] for k in chi)
    M.add("dThreeIntExp", span([x[1] / x[0] for x in exp.values()], 2),
          "the expectation of chi^2 / n of those pulls (Student's t, Welch-Satterthwaite), range over the kinds of "
          "integrals and the gauges")
    M.add("exReducedExp", span([exp["reduced|%s" % g][1] / exp["reduced|%s" % g][0] for g in ("dd", "gd")], 2),
          "the same for the integrals reduced to a smaller MPF")
    dev = {k: abs(chi[k][0] / chi[k][1] - x[1] / x[0]) / (math.sqrt(x[2]) / x[0]) for k, x in exp.items()}
    assert max(dev, key=dev.get).startswith("reduced|")          # the text: the largest departure is theirs
    M.add("dThreeIntDev", upto(max(dev.values()), 1),
          "|chi^2 / n - its expectation| over the standard deviation of chi^2 / n, largest over the kinds and gauges "
          "(that of the integrals reduced to a smaller MPF)")
    return M.text()


def ruled(groups, rows):
    """a tabular* as wide as its float, framed by double rules like REVTeX's ruledtabular, with the columns spread
    by fill glue and the groups of columns (the column specifiers in groups) separated by vertical rules that join
    the horizontal ones (ruledtabular leaves a gap there).  A vertical rule is an empty column of its own, so that
    the fill glue centres it, with 3pt on either side so that the entries do not touch it; in rows, the cells of a
    group are separated by & and the groups by &&."""
    return (["\\begin{tabular*}{\\hsize}{@{\\extracolsep{\\fill}}%s}" % "@{\\hspace{3pt}}c@{\\vline\\hspace{3pt}}".join(groups),
             "\\hline\\hline"]
            + rows + ["\\hline\\hline", "\\end{tabular*}"])


def row(*groups):
    """a row of a ruled table: its groups of cells"""
    return " && ".join(" & ".join(g) for g in groups) + "\\\\"


def d123table(d2, d3, d4):
    L = ["% generated/d123table.tex -- the table of d1 to d4 (d1 to d4 in d = 3, N = 0..4, main and test schemes).",
         "% WRITTEN BY instanton/paper.py (make -C instanton) from instanton/generated/d2-d3.json, data/d3-leaf-d3.json",
         "% and data/d4-d3.json: do not edit by hand.  d2, d3, d4: the delta-delta gauge; d4 in the main scheme only,",
         "% divided by 10 (beta, eta_phi2) or 100 (eta).",
         "% The functions are separated by vertical rules; each scheme has a centred title between horizontal rules."]
    rows = [row([""], *[["\\multicolumn{4}{c}{%s}" % h] for h in ("$\\beta$", "$\\eta_{\\phi^2}$", "$\\eta$")]),
            row(["$N$"], *[["$d_1$", "$d_2$", "$d_3$", "$d_4/%d$" % 10 ** D4EXP[f]] for f, _ in FN]), "\\hline"]
    for test in (False, True):
        if test:
            rows.append("\\hline")
        rows.append("\\multicolumn{16}{c}{%s scheme}\\\\" % ("Test" if test else "Main"))
        rows.append("\\hline")
        for N in range(5):
            groups = [["%d" % N]]
            for f, _ in FN:
                if test and f == "eta":
                    groups.append(["", "", "", ""])
                    continue
                key = f + ("_test" if test else "_paper")
                four = "" if test else "$%s$" % with_err_int(*(x / 10 ** D4EXP[f] for x in d4of(d4, N, f)))
                groups.append(["$%s$" % fixed(d2["d2"][str(N)][key]["d1"], 4), "$%s$" % with_err(*d2of(d2, N, key)),
                               "$%s$" % with_err(*d3of(d3, N, f, test)), four])
            rows.append(row(*groups))
    return "\n".join(L + ruled(["r", "rrrr", "rrrr", "rrrr"], rows)) + "\n"


# ----------------------------------------------------------------------------- 1/nu, nu and omega; d1 as a polynomial
DERIVED = (("inverse_nu", "InvNu", "$\\nu^{-1}$"), ("nu", "Nu", "$\\nu$"), ("omega", "Omega", "$\\omega$"))
DPOLY = 6                   # the decimals of the coefficients of d1 = p0 + p1 N + p2 N^2


def amplitude(f, N, a, b):
    """c of the large-order formula in d = 3, f_k ~ c (-a)^k Gamma(k+b+1): series/largeorder.py's estimate (the formula of the amplitude),
    whose k dependence is (-a)^k Gamma(k+b+1) exactly (asserted at two orders)"""
    if IN.SERIES not in sys.path:
        sys.path.insert(0, IN.SERIES)
    import largeorder as LO
    c = [LO.asymptotic(k, f, N) / ((-a) ** k * math.gamma(k + b + 1)) for k in (10, 20)]
    assert abs(c[1] / c[0] - 1) < 1e-12, (f, N, c)
    return c[0]


def derived(d1d3, d2, nd3, d4):
    """the large-order constants of 1/nu = 2 - eta + eta_phi2, nu and omega = d beta/d ubar in d = 3, main scheme, N =
    0..4 (instanton/derived.py), from those of beta, eta_phi2 and eta: d1 of the two-loop assembly
    (generated/d1-d3.json, its numerical error), d2, d3 and d4 of the delta gauge as the table of d1 to d4 gives them (d2of,
    d3of, d4of), the amplitudes of amplitude(), and the coefficients of 1/nu to ubar^4
    (series/generated/coefficients.json).  Errors: the changes of the derived d_n when each d_n of beta, eta_phi2 and
    eta moves by its error, added in quadrature (the errors taken as independent, as in known()), and, separately, the
    same for each coefficient of 1/nu (that of eta_phi2 and that of eta in quadrature).  {N: {f: dict(c, b, d, err,
    pert)}}"""
    import derived as DV
    co = IN.coefficients()["coefficients"]
    out = {}
    for N in range(5):
        R = d1d3["N"][str(N)]
        a, b = R["a"], R["b"]
        assert R["b_eta"] == b - 1
        base, berr = {}, {}
        for f, _ in FN:
            v2, e2 = d2of(d2, N, f + "_paper")
            v3, e3 = d3of(nd3, N, f)
            v4, e4 = d4of(d4, N, f)
            base[f], berr[f] = [R["d1"][f], v2, v3, v4], [R["err_lin"][f], e2, e3, e4]
            # the d1 of the table of d1 to d4 (d2-d3.json) and this one (d1-d3.json) agree at the precision printed
            assert fixed(d2["d2"][str(N)][f + "_paper"]["d1"], 4) == fixed(R["d1"][f], 4), (f, N)
        V, EV = [2.0], [0.0]
        for k in range(1, 5):
            p, e = (co[f][str(k)]["N"][str(N)][:2] for f in ("eta_phi2", "eta"))
            V.append(p[0] - e[0])
            EV.append(math.hypot(p[1], e[1]))
        c = {f: amplitude(f, N, a, b - (1 if f == "eta" else 0)) for f, _ in FN}
        ratio = c["eta"] / c["eta_phi2"]
        # c_eta/c_phi = 2 H3/(d (4 - d) I1), the formula of the amplitude
        assert abs(ratio / (2 * float(d1d3["constants"]["H3"]) / (3 * float(d1d3["constants"]["I1"]))) - 1) < 1e-12
        run = lambda B, V: DV.all_d(a, float(b), ratio, B["beta"], B["eta_phi2"], B["eta"], V)
        val = run(base, V)
        var = {g: [0.0] * 4 for g in val}
        for f, _ in FN:
            for n in range(4):
                B = {g: list(x) for g, x in base.items()}
                B[f][n] += berr[f][n]
                for g, x in run(B, V).items():
                    var[g] = [s + (y - y0) ** 2 for s, y, y0 in zip(var[g], x, val[g])]
        pvar = {g: [0.0] * 4 for g in val}
        for k in range(1, 5):
            Vp = list(V)
            Vp[k] += EV[k]
            for g, x in run(base, Vp).items():
                pvar[g] = [s + (y - y0) ** 2 for s, y, y0 in zip(pvar[g], x, val[g])]
        amp = DV.amplitudes(a, b, c["beta"], c["eta_phi2"], DV.inverse_square(V)[0])
        assert abs(amp["nu"][0] + c["eta_phi2"] / 4) < 1e-15 and amp["omega"][1] == b + 2
        # the closed forms of d1: d1(1/nu) = d1(eta_phi2) - c_eta/c_phi, d1(omega) = d1(beta) - (b + 1), d1(nu) =
        # d1(1/nu) + V_1/a, V_1 = -(N+2)/(N+8) the one-loop coefficient of eta_phi2
        assert abs(val["inverse_nu"][0] - R["d1"]["eta_phi2"] + ratio) < 1e-12
        assert abs(val["omega"][0] - R["d1"]["beta"] + b + 1) < 1e-12
        assert abs(V[1] + (N + 2) / (N + 8)) < 1e-15 and abs(val["nu"][0] - val["inverse_nu"][0] - V[1] / a) < 1e-12
        out[N] = {g: dict(c=amp[g][0], b=amp[g][1], d=val[g], err=[math.sqrt(x) for x in var[g]],
                          pert=[math.sqrt(x) for x in pvar[g]]) for g in val}
    return out


def d1_polynomials(d1d3, dv):
    """d1 = p0 + p1 N + p2 N^2 in the main scheme for beta, eta_phi2, eta (d1-d3.json) and 1/nu, nu, omega (derived()):
    the polynomial through N = 0, 1, 2, which must reproduce N = 3, 4 to 1e-9 (d1 is built from integrals that do not
    depend on N, with coefficients polynomial in N, and from a and b, the closed forms of d1); with its coefficients rounded to
    DPOLY decimals it must reproduce the d1 printed (four decimals) to their rounding, 5e-5.  {f: (p0, p1, p2)}"""
    out = {}
    for f in [f for f, _ in FN] + [f for f, _, _ in DERIVED]:
        y = [d1d3["N"][str(N)]["d1"][f] if f in d1d3["N"]["0"]["d1"] else dv[N][f]["d"][0] for N in range(5)]
        p2 = (y[2] - 2 * y[1] + y[0]) / 2
        p = (y[0], y[1] - y[0] - p2, p2)
        assert all(abs(p[0] + p[1] * N + p[2] * N * N - y[N]) < 1e-9 for N in range(5)), (f, p, y)
        q = [float(fixed(x, DPOLY)) for x in p]
        assert all(abs(q[0] + q[1] * N + q[2] * N * N - y[N]) < 5e-5 for N in range(5)), (f, q, y)
        out[f] = p
    return out


def derived_macros(dv, poly):
    """the macros of the text on 1/nu, nu, omega and on the polynomials in N of d1 (the results on d1 to d4)"""
    M = Macros()
    M.comment("the results on d1 to d4: d1 as a polynomial in N, d1 = p0 + p1 N + p2 N^2 (paper.py's d1_polynomials), and the")
    M.comment("large-order constants of 1/nu, nu and omega (derived(), instanton/derived.py; the table of the derived constants)")
    p2 = [p[2] for p in poly.values()]
    # the coefficient of N^2 is the same for the six functions (it comes from the vacuum part and from (b + 1) Atilde)
    assert max(p2) - min(p2) < 1e-9
    M.add("dOnePtwo", fixed(p2[0], DPOLY), "the coefficient of N^2 of d1, the same for the six functions")
    for f, tag in list(FN) + [(f, t) for f, t, _ in DERIVED]:
        M.add("dOnePoly%s" % tag, "%s,%s" % (fixed(poly[f][0], DPOLY), fixed(poly[f][1], DPOLY)),
              "d1(%s) = p0 + p1 N + p2 N^2: p0, p1" % f)
    M.add("derivedPert", bound(max(x for N in dv for g in dv[N].values() for x in g["pert"])),
          "the largest change of the d_n of 1/nu, nu, omega from the errors of the coefficients of 1/nu, N = 0..4: "
          "bound")
    return M.text()


def derivedtable(dv):
    L = ["% generated/derivedtable.tex -- body of the table of the derived constants (the large-order constants of 1/nu, nu and omega,",
         "% d = 3, main scheme, N = 0..4).  WRITTEN BY instanton/paper.py (make -C instanton) from",
         "% instanton/generated/d1-d3.json, d2-d3.json, data/d3-leaf-d3.json, data/d4-d3.json and the coefficients of",
         "% 1/nu (derived()): do not edit by hand.  10^3 c; d2, d3, d4 of the delta gauge; d4 divided by 10."]
    for f, _, title in DERIVED:
        L.append("\\hline")
        L.append("\\multicolumn{6}{c}{%s}\\\\" % title)
        L.append("\\hline")
        for N in range(5):
            x = dv[N][f]
            L.append("%d & $%s$ & $%s$ & $%s$ & $%s$ & $%s$\\\\" % (
                N, fixed(1000 * x["c"], 4), fixed(x["d"][0], 4), with_err(x["d"][1], x["err"][1]),
                with_err(x["d"][2], x["err"][2]), with_err_int(x["d"][3] / 10, x["err"][3] / 10)))
    return "\n".join(L) + "\n"


def known(fits, d2, d3, d4):
    """how well 1 + d1/k + ... + dn/k^n reproduces the known ratios r_k (the results on d1 to d4, the table of the known ratios): per function and
    N, at the last three known orders, the deviations r_k - (1 + sum_{j<=n} d_j/k^j), n = 0..4, with their errors
    (those of the ratio, of d2, d3 and d4, taken as independent; d1 has numerical errors only)"""
    out = {}
    for f, _ in FN:
        for N in range(5):
            F = fits["d3"]["%s N=%d" % (f, N)]
            v2, e2 = d2of(d2, N, f + "_paper")
            ds = [d2["d2"][str(N)][f + "_paper"]["d1"], v2, d3of(d3, N, f)[0], d4of(d4, N, f)[0]]
            es = [0.0, e2, d3of(d3, N, f)[1], d4of(d4, N, f)[1]]
            rows = {}
            for k in range(F["kmax"] - 2, F["kmax"] + 1):
                r, er = F["ratios"][str(k)][:2]
                rows[k] = dict(r=r, dev=[r - 1 - sum(ds[j] / k ** (j + 1) for j in range(n)) for n in range(5)],
                               err=[math.sqrt(er ** 2 + sum((es[j] / k ** (j + 1)) ** 2 for j in range(n)))
                                    for n in range(5)])
            out[f, N] = dict(kmax=F["kmax"], rows=rows)
    return out


def known_macros(kn):
    """the macros of the text on the table of the known ratios"""
    M = Macros()
    M.comment("the results on d1 to d4: how well the truncated expansion reproduces the known ratios (the table of the known ratios; paper.py's known()),")
    M.comment("in per cent of the leading estimate (r_k and the differences Delta_n are in its units)")
    last = lambda f, N: kn[f, N]["rows"][kn[f, N]["kmax"]]
    for f, w in FN:
        M.add("knownLead%sNone" % w, fixed(100 * abs(last(f, 1)["r"] - 1), 0),
              "|r_k - 1| at the last known order, %s, N = 1, per cent" % f)
        M.add("knownLeadMax%s" % w, fixed(100 * max(abs(last(f, N)["r"] - 1) for N in range(5)), 0),
              "|r_k - 1| at the last known order, %s, largest over N = 0..4, per cent" % f)
    four = lambda f: [abs(last(f, N)["dev"][4]) for N in range(5)]
    M.add("knownFourBeta", upto(100 * max(four("beta")), 1),
          "|Delta_4| = |r_k - (1 + d1/k + ... + d4/k^4)| at the last known order, beta, N = 0..4, per cent, rounded up")
    M.add("knownFourEtaphi", upto(100 * max(four("eta_phi2")), 1), "the same for eta_phi2")
    M.add("knownFourEta", span([100 * x for x in four("eta")], 0), "the same for eta: range")
    pull = lambda f, N: abs(last(f, N)["dev"][4]) / last(f, N)["err"][4]
    M.add("knownFourEtaPull", upto(max(pull("eta", N) for N in range(5)), 1),
          "|Delta_4| for eta in units of its error (that of d4 mostly), largest over N, rounded up")
    M.add("knownFourPull", upto(max(pull(f, N) for f in ("beta", "eta_phi2") for N in range(5)), 1),
          "the same for beta and eta_phi2")
    # results.tex: "larger than their errors ... in all fifteen cases"
    assert all(pull(f, N) > 1 for f in ("beta", "eta_phi2", "eta") for N in range(5)), "a |Delta_4| within its error"
    M.add("knownLeadBetaNzero", fixed(100 * abs(last("beta", 0)["r"] - 1), 1),
          "|r_k - 1| at the last known order, beta, N = 0, per cent")
    M.add("knownLeadEtaphiNthree", fixed(100 * abs(last("eta_phi2", 3)["r"] - 1), 1),
          "|r_k - 1| at the last known order, eta_phi2, N = 3, per cent")
    M.add("knownLeadEtaNfour", fixed(100 * abs(last("eta", 4)["r"] - 1), 0),
          "|r_k - 1| at the last known order, eta, N = 4, per cent")
    # the three cases in which |Delta_4| is not below |r_k - 1| (the text names them)
    assert sorted((f, N) for f, _ in FN for N in range(5)
                  if not abs(last(f, N)["dev"][4]) < abs(last(f, N)["r"] - 1)) == [("beta", 0), ("eta", 4),
                                                                                   ("eta_phi2", 3)]
    M.add("knownThreeLow", upto(100 * max(abs(last(f, N)["dev"][3]) for f, N in (
        ("beta", 0), ("beta", 1), ("eta_phi2", 0), ("eta_phi2", 1), ("eta_phi2", 2))), 1),
          "|Delta_3| at the last known order, beta at N = 0, 1 and eta_phi2 at N = 0..2, per cent, rounded up")
    M.add("knownThreeBetaNfour", fixed(100 * last("beta", 4)["dev"][3], 0), "Delta_3 of beta at N = 4, per cent")
    dec3 = sum(1 for f, _ in FN for N in range(5)
               if all(abs(kn[f, N]["rows"][k]["dev"][4]) > abs(kn[f, N]["rows"][k + 1]["dev"][4])
                      for k in range(kn[f, N]["kmax"] - 2, kn[f, N]["kmax"])))
    M.add("knownDecrease", "%d" % dec3, "of the 15 functions and N, those whose deviation with d1..d4 decreases in "
          "absolute value monotonically over the last three known orders")
    return M.text()


def knowntable(kn):
    L = ["% generated/knowntable.tex -- the table of the known ratios (the known ratios at their last order and their deviations from",
         "% the expansion truncated after d3 and after d4, d = 3, main scheme). WRITTEN BY instanton/paper.py (make -C",
         "% instanton) from instanton/generated/fits.json, d2-d3.json, data/d3-leaf-d3.json and data/d4-d3.json: do not",
         "% edit by hand."]
    rows = [row([""], *[["\\multicolumn{3}{c}{%s, $k=%d$}" % (h, kn[f, 1]["kmax"])] for f, h in
                        (("beta", "$\\beta$"), ("eta_phi2", "$\\eta_{\\phi^2}$"), ("eta", "$\\eta$"))]),
            row(["$N$"], *[["$r_k$", "$\\Delta_3$", "$\\Delta_4$"] for _ in FN]), "\\hline"]
    for N in range(5):
        groups = [["%d" % N]]
        for f, _ in FN:
            x = kn[f, N]["rows"][kn[f, N]["kmax"]]
            # three decimals throughout, the error in units of the third, rounded up
            th = lambda n: "%s(%d)" % (fixed(x["dev"][n], 3), int(dec(x["err"][n] * 1000).to_integral_value(ROUND_CEILING)))
            groups.append(["$%s$" % fixed(x["r"], 3), "$%s$" % th(3), "$%s$" % th(4)])
        rows.append(row(*groups))
    return "\n".join(L + ruled(["r", "rrr", "rrr", "rrr"], rows)) + "\n"


def contributions(lruns):
    """instanton/ledger/CONTRIBUTIONS.md: the contributions of the parts d3 and d4 of the instanton ledger, in manifest
    order"""
    L = ["# The contributions of the instanton ledger", "",
         "Written by `instanton/paper.py` from `instanton/generated/instanton-runs.json`",
         "(`tools/ledger-assemble.py --runs`): do not edit by hand. Check L19 recomputes every number in it from the",
         "registers.", "",
         "Per contribution to the parts d3 and d4 (those of the parts derived from them, the reduced units and the cured",
         "parts, are in `orders.json`): the part, the multi-point factors (MPFs) it covers, its replicas per MPF, its",
         "samples, its device time on H200 GPUs, and the merge test against the contributions before it on the MPFs they",
         "share, the chi^2 per MPF of the pulls of the two estimates, in the delta and in the Gaussian gauge of the",
         "translations.", "",
         "| Contribution | Part | MPFs | Replicas | Samples | Hours | chi^2/n (delta, Gaussian) |",
         "|---|---|---:|---:|---:|---:|---|"]
    tot = {}
    for part in sorted(lruns["parts"]):
        for c in lruns["parts"][part]["contributions"]:
            reps = sorted({r for r, n in c["replicas"]})
            assert len(reps) == 1 and c["complete"]
            chk = c["check"]
            L.append("| `%s` | %s | %d%s | %d | %.2e | %s | %s |" % (
                c["id"], part, c["units"], " (all)" if c["coverage"] == "all" else "", reps[0], c["samples"],
                fixed(c["device_s"] / 3600, 1),
                "-" if not chk else ", ".join(fixed(chk[g]["chi2"] / chk[g]["dof"], 2) for g in ("dd", "gd"))))
            t = tot.setdefault(part, [0, 0.0, 0.0])
            t[0], t[1], t[2] = t[0] + 1, t[1] + c["samples"], t[2] + c["device_s"]
    L += ["", "Totals: " + "; ".join("%s, %d contribution%s, %.2e samples, %s hours" % (
        p, t[0], "" if t[0] == 1 else "s", t[1], fixed(t[2] / 3600, 1)) for p, t in sorted(tot.items())) + "."]
    return "\n".join(L) + "\n"


def refittable(refit):
    L = ["% generated/refittable.tex -- the table of the continuations (the maxima of the continued ratios, d = 3).",
         "% WRITTEN BY instanton/paper.py (make -C instanton) from instanton/generated/refit-d3.json: do not edit by hand.",
         "% Ranges over the six continuations (through the last two, three and four known orders, two forms); in brackets:",
         "% the number of them with a maximum after the known orders, when not all.  The functions are separated by",
         "% horizontal rules, the sets of corrections imposed by vertical ones."]
    rows = [row(["", ""], ["\\multicolumn{2}{c}{$d_1$}"], ["\\multicolumn{2}{c}{$d_1,d_2$}"],
                ["\\multicolumn{2}{c}{$d_1,d_2,d_3$}"], ["\\multicolumn{3}{c}{$d_1,\\dots,d_4$}"]),
            row(["", "$N$"], ["$k_{\\max}$", "$r_{\\max}$"], ["$k_{\\max}$", "$r_{\\max}$"], ["$k_{\\max}$", "$r_{\\max}$"],
                ["$k_{\\max}$", "$r_{\\max}$", "$r_{20}$"])]
    names = {"beta": "$\\beta$", "eta_phi2": "$\\eta_{\\phi^2}$", "eta": "$\\eta$"}
    for f, _ in FN:
        rows.append("\\hline")
        for N in range(5):
            rec = refit["d3"]["%s N=%d" % (f, N)]
            groups = [[names[f] if N == 0 else "", "%d" % N]]
            for s in ("d1", "d1d2", "d1d2d3", "d1d2d3d4"):
                e = rec[s]["envelope"]
                if not e["with_max"]:
                    groups.append(["---", "---"])
                else:
                    sup = "\\,[%d]" % e["with_max"] if e["with_max"] < e["total"] else ""
                    groups.append(["$%s$%s" % (kspan(e["max_k"]), sup), "$%s$" % span(e["max_r"], 3)])
            groups[-1].append("$%s$" % span(rec["d1d2d3d4"]["envelope"]["at"]["20"], 3))
            rows.append(row(*groups))
    return "\n".join(L + ruled(["ll", "cc", "cc", "cc", "ccc"], rows)) + "\n"


def main(argv):
    gen, out, figures = IN.GENERATED, os.path.join(IN.PAPER, "generated"), os.path.join(IN.PAPER, "figures")
    ledger = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ledger")
    it = iter(argv)
    for x in it:
        if x == "--generated":
            gen = next(it)
        elif x == "--out":
            out = next(it)
        elif x == "--figures":
            figures = next(it)
        elif x == "--ledger":
            ledger = next(it)
        else:
            raise SystemExit(__doc__)
    d3 = IN.load_json(os.path.join(gen, "d1-d3.json"))
    fits = IN.load_json(os.path.join(gen, "fits.json"))
    d1 = IN.load_json(os.path.join(gen, "onedim.json"))
    hd2 = IN.load_json(os.path.join(gen, "d2-d3.json"))
    hd3 = IN.load_json(os.path.join(gen, "d3-d3.json"))
    nd3 = IN.load_json(IN.data_path("d3-leaf-d3.json"))
    d4 = IN.load_json(IN.data_path("d4-d3.json"))
    runs = IN.load_json(IN.data_path("d34-leaf-runs.json"))
    tabrun = IN.load_json(IN.data_path("d4-tab-run.json"))
    lruns = IN.load_json(os.path.join(gen, "instanton-runs.json"))
    refit = IN.load_json(os.path.join(gen, "refit-d3.json"))
    with lzma.open(IN.data_path("d2-terms-d3.json.xz"), "rt") as fh:
        terms = json.load(fh)
    ncomp = (len(terms["components"]) - len(terms["black_boxes"]), len(terms["black_boxes"]))
    orders = IN.load_json(os.path.join(IN.HERE, "ledger", "orders.json"))
    dtab, dmac = dims(orders, nd3, lruns)
    IN.write_text(os.path.join(out, "values.tex"), values(d3, fits, d1, IN.integrals_d3()) +
                  higher(hd2, hd3, nd3, d4, runs, tabrun, lruns, refit, gpu_runs(), ncomp, TC.read(),
                         IN.load_json(os.path.join(gen, "d3-gauges.json")), fits) +
                  example(nd3, figures) + radial(IN.load_json(IN.data_path("radial-tests.json"))) +
                  reduced(gen, orders) + substitutions(orders) + waves(orders, nd3, d4, lruns) +
                  cured(orders, nd3, d4) + reductions(orders, figures) + dmac)
    cmac, ctab = combination(gauge_combination(d4, nd3), d4)
    with open(os.path.join(out, "values.tex"), "a") as fh:
        fh.write(cmac)
    IN.write_text(os.path.join(out, "combtable.tex"), ctab)
    IN.write_text(os.path.join(out, "dimstable.tex"), dtab)
    kn = known(fits, hd2, nd3, d4)
    with open(os.path.join(out, "values.tex"), "a") as fh:
        fh.write(known_macros(kn))
    IN.write_text(os.path.join(out, "knowntable.tex"), knowntable(kn))
    IN.write_text(os.path.join(out, "constantstable.tex"),
                  constants_table(IN.load_json(os.path.join(IN.SERIES, "data", "instanton-d3.json"))))
    IN.write_text(os.path.join(out, "d123table.tex"), d123table(hd2, nd3, d4))
    dv = derived(d3, hd2, nd3, d4)
    with open(os.path.join(out, "values.tex"), "a") as fh:
        fh.write(derived_macros(dv, d1_polynomials(d3, dv)))
    IN.write_text(os.path.join(out, "derivedtable.tex"), derivedtable(dv))
    IN.write_text(os.path.join(out, "refittable.tex"), refittable(refit))
    IN.write_text(os.path.join(out, "freetable.tex"), freetable(free_energy(hd2, nd3), d3))
    IN.write_text(os.path.join(ledger, "CONTRIBUTIONS.md"), contributions(lruns))
    body, ntab2 = diagrams_table(terms, figures)
    IN.write_text(os.path.join(out, "diagramstable.tex"), body)
    with open(os.path.join(out, "values.tex"), "a") as fh:
        fh.write("\\newcommand*{\\tabTwoRows}{%d}%% the integrals of relative order t in the table of the integrals of d1 (generated)\n" % ntab2)


if __name__ == "__main__":
    main(sys.argv[1:])
