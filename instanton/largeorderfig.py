#!/usr/bin/env python3
# largeorderfig.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# Writes papers/large-order/generated/largeorderfig.tex, the pgfplots bodies of the three large-order figures of the
# paper (the figure of beta, the figure of eta_phi2 and the figure of eta) and the curves of the figure of the test in d = 1: the coefficient of ubar^k in beta, eta_phi2 and eta divided by its leading large-order estimate,
# against 1/k, for the ten-loop series in d = 3 and the exact series in d = 0 and d = 1, with the continuation of the
# d = 3 series by the computed d1 to d4, its band and its maxima (continuation.py, the same as in the Letter); on
# request also the copy of the first of them (beta) for fig:largeorder of the ten-loop paper, with the numbers
# its caption quotes.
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
"""largeorderfig.py -- the bodies of the large-order figures of papers/large-order.

usage: largeorderfig.py [--fits generated/fits.json] [--refit generated/refit-d3.json] [--tex OUT] [--ten-loop OUT2]
                        (default OUT: ../papers/large-order/generated/largeorderfig.tex; OUT2, if given: the copy
                        for the ten-loop paper, ../papers/ten-loop/generated/largeorderfig.tex in the Makefile)

For each function X (beta, etaphi, eta) it defines
  \\largeorderfitsX    drawn first: the d = 3 series continued to the limit with c0 = 1 and the computed d1 to d4 by
                      continuation.py, as the Letter does: dashed, the continuation with the number p of fitted inverse
                      powers at which the prediction of the next order settles (refit.py's 'ordered', or
                      continuation.FALLBACK where it does not; for eta, fixed by the means of consecutive known ratios),
                      from the last known order on; shaded, its band, the continuation plus or minus the largest change
                      it undergoes when the last one or two known orders are withheld, from the last known order but
                      continuation.BACK on;
  \\largeordercurvesX  the exact series and ours (d = 3), alternating so that each row of the two-column legend has
                      the exact series (d = 0; d = 1 for eta, which vanishes in d = 0) and ours of one N, the exact
                      one in a tint of the same colour;
  \\largeordermarksX   drawn last: the limit (0, 1) and the maxima of the dashed continuations (none for the functions
                      of continuation.NO_STAR, eta, nor beyond the order STAR_KMAX, as in the Letter);
  \\ordereddevX       (the large-order paper only) the continuations in inverse powers with m = 2 .. 6 fitted terms on
                      the exact series of the O(N) oscillator at N = 1, built on the orders up to 11 (refit.py's
                      'ordered'): their deviations from the exact ratios, in per cent, against 1/k.
Inputs, all in the main scheme: generated/fits.json (fits.py: the d = 3 ratios to the leading estimate, whose amplitudes contain the determinants
computed here, and the exact d = 1 ratios), generated/refit-d3.json (refit.py: the known ratios, d1 to d4 and the settled numbers of
fitted terms) and data/exact-d0-K100.json (d = 0 ratios).
The copy for the ten-loop paper (fig:largeorder there, which cites the large-order paper) has the three macros
of beta, the same bodies byte for byte, and the numbers of its caption:
  \\lofigkmin, \\lofigkmax      the orders of the d = 3 series shown
  \\lofigfitkmin                the first of the known orders through which the dashed continuation is fitted
  \\lofigfitterms               the number of its fitted inverse powers (the same at every N)
  \\lofigbandkmin               the first order of the bands
  \\lofigdzeroorders            the orders of the exact d = 0 series
  \\lofigdoneNone               d1 of beta at N = 1, two decimals
  \\lofigcorrections            the number of corrections imposed, in words
  \\lofigmaxkN<N>               the order of the maximum of the dashed continuation, N = 0..4 (where there is one)
"""
import os
import sys
import textwrap

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import continuation as CO  # noqa: E402
import fits as FI  # noqa: E402
import inputs as IN  # noqa: E402

KMIN = 4
NPT = 300                                   # the points of the dashed continuations and of each edge of the bands
STAR_KMAX = 250                             # no star for a maximum beyond this order (1/k < 0.004), as in the Letter
ORDERED_N = "1"                             # \ordereddevX: the N of the exact d = 1 series
ORDERED_KMAX = 60                           # \ordereddevX: the last order shown
ORDERED_STYLE = {2: "red!75!black, thick", 3: "blue, thick, dashed", 4: "gray, thin", 5: "gray, thin, densely dashed",
                 6: "green!45!black, thick"}
# (macro suffix, key, name in the comments)
FUNCS = (("beta", "beta"), ("etaphi", "eta_phi2"), ("eta", "eta"))
OURS = {0: ("green!45!black", "triangle*", "1.8pt"), 1: ("blue", "*", "1.6pt"), 2: ("magenta", "square*", "1.5pt"),
        3: ("violet", "diamond*", "2pt"), 4: ("olive", "pentagon*", "1.8pt")}
OURS_N = {"beta": (0, 1, 2, 3, 4), "eta_phi2": (0, 1, 2, 3, 4), "eta": (0, 1, 2, 3, 4)}
# the exact series shown with ours, for the same N and in a tint of the same colour: d = 0 (eta vanishes there, so
# d = 1 for eta; an N missing from the data leaves an empty legend cell)
EXACT_D = {"beta": 0, "eta_phi2": 0, "eta": 1}
EXACT_TINT = 45
# the first order drawn where it is not KMIN: eta from 5 (its ratio at k = 4 would set the scale of the figure)
KMIN_BY = {"eta": 5}
WORDS = {3: "three", 4: "four"}


def comment(text, indent=""):
    """a LaTeX comment, wrapped at 118 columns"""
    return "\n".join(textwrap.wrap(text, 118, initial_indent=indent + "% ", subsequent_indent=indent + "% "))


def coords(pts):
    return " ".join("(%.6f,%.5f)" % (x, y) for x, y in pts)


def series(r, kmin=KMIN):
    return [(1 / k, r[k]) for k in sorted(r) if k >= kmin]


def ordered(fits, refit):
    """the macros \\ordereddevX: for each function, the deviations from the exact d = 1 ratios of the continuations
    with m = 2 .. 6 fitted terms (refit.py's 'ordered', by_m), in per cent, from the last order used on"""
    out = []
    for suf, f in FUNCS:
        rec = refit["d1"]["%s N=%s" % (f, ORDERED_N)]
        ex = {int(k): v for k, v in fits["d1_ratios"][ORDERED_N][f].items()}
        km, B, by = rec["kmax"], rec["b"], rec["ordered"]["by_m"]
        out.append(comment("\\ordereddev%s: the exact series of the O(N) oscillator, N = %s, continued from its orders up to "
                           "%d with the exact d1 to d4 imposed and m = %s terms fitted through the last m of them: "
                           "100 (continuation/exact - 1) at k = %d..%d" % (suf, ORDERED_N, km, ", ".join(sorted(by, key=int)),
                                                                          km, ORDERED_KMAX)))
        out.append("\\newcommand*{\\ordereddev%s}{%%" % suf)
        out.append("  \\addplot[black, thin, forget plot] coordinates {(0,0) (0.1,0)};")
        for m in sorted(by, key=int):
            pts = [(1 / km, 0.0)] + [(1 / k, 100 * (FI.evaluate(k, "pow", by[m], B) / ex[k] - 1))
                                     for k in range(km + 1, ORDERED_KMAX + 1)]
            out.append("  \\addplot[%s] coordinates {%s};" % (ORDERED_STYLE[int(m)], coords(pts)))
        out.append("}")
    return out


def star(r, f):
    """the maximum of the dashed continuation drawn as a star, (k, ratio), or None"""
    if f in CO.NO_STAR:
        return None
    mx = CO.peak(r, f)
    return mx if mx and mx[0] < STAR_KMAX else None


def describe(r, f):
    """the continuation of one series, for the comments"""
    p = CO.fitted(r)
    return "p = %d%s%s" % (p, "" if r["ordered"]["m"] else " (the predictions do not settle)",
                           ", on the means of consecutive ratios" if f in CO.SMOOTHED else "")


def body(fits, d0, refit, funcs=FUNCS, header=True):
    out = []
    if header:
        out.append(comment("generated/largeorderfig.tex -- written by instanton/largeorderfig.py (make -C instanton): the "
                           "pgfplots bodies of the large-order figures, the coefficient of ubar^k divided by its leading "
                           "large-order estimate against 1/k, for beta, eta_phi2 and eta (ours at d = 3, N = 0 to 4; exact "
                           "series at d = 0, 1; all in the main scheme).  Do not edit by hand."))
    for suf, f in funcs:
        rr = refit["d3"]["%s N=0" % f]
        out.append(comment("\\largeorderfits%s: the d = 3 series continued with c0 = 1 and the computed d1 to d%d "
                           "(continuation.py, as in the Letter): dashed, the continuation with p fitted inverse powers, p "
                           "the number at which the prediction of the next order settles (%d where it does not%s), from "
                           "the last known order, k = %d, on; shaded, its band, the largest change of the continuation "
                           "when the last %s known orders are withheld, from k = %d on"
                           % (suf, len(rr["d"]), CO.FALLBACK,
                              "; fixed by the means of consecutive known ratios" if f in CO.SMOOTHED else "", rr["kmax"],
                              " or ".join("%d" % s for s in CO.WITHHELD), rr["kmax"] - CO.BACK)))
        out.append("\\newcommand*{\\largeorderfits%s}{%%" % suf)
        marks = []
        for N in OURS_N[f]:
            col = OURS[N][0]
            r = refit["d3"]["%s N=%d" % (f, N)]
            km = r["kmax"]
            c0, hw = CO.central(r, f), CO.halfwidth(r, f)
            xb = [i / (NPT * (km - CO.BACK)) for i in range(NPT + 1)]
            lo = [(x, c0(1 / x) - hw(1 / x) if x > 0 else 1.0) for x in xb]
            hi = [(x, c0(1 / x) + hw(1 / x) if x > 0 else 1.0) for x in xb]
            xs = [i / (NPT * km) for i in range(NPT + 1)]
            line = [(x, c0(1 / x) if x > 0 else 1.0) for x in xs]
            out.append(comment("N = %d: %s" % (N, describe(r, f)), "  "))
            out.append("  \\addplot[fill=%s, fill opacity=0.18, draw=none, forget plot] coordinates {%s};"
                       % (col, coords(lo + hi[::-1])))
            out.append("  \\addplot[color=%s, thick, dashed, forget plot] coordinates {%s};" % (col, coords(line)))
            marks.append((N, col, r))
        out.append("}")
        out.append("%% \\largeordercurves%s: the exact series and ours, alternating" % suf)
        out.append("\\newcommand*{\\largeordercurves%s}{%%" % suf)
        d = EXACT_D[f]
        kmin = KMIN_BY.get(f, KMIN)
        exact = d0["ratios"] if d == 0 else fits["d1_ratios"]
        # every exact series drawn first, under every one of ours; the legend built apart (legend images), in the
        # order that pairs, row by row, the exact series and ours of one N
        under, over, legend = [], [], []
        for N in OURS_N[f]:
            col, mark, size = OURS[N]
            if str(N) not in exact:
                # an empty cell, so that each row of the two-column legend pairs the exact series and ours of one N
                legend.append("  \\addlegendimage{empty legend}")
                legend.append("  \\addlegendentry{}")
            else:
                under.append("  \\addplot[color=%s!%d, very thick, forget plot] coordinates {%s};"
                             % (col, EXACT_TINT, coords(series({int(k): v for k, v in exact[str(N)][f].items()}, kmin))))
                legend.append("  \\addlegendimage{color=%s!%d, very thick}" % (col, EXACT_TINT))
                legend.append("  \\addlegendentry{$d=%d$, $N=%d$, exact}" % (d, N))
            r3 = {int(k): v[0] for k, v in fits["d3"]["%s N=%d" % (f, N)]["ratios"].items()}
            over.append("  \\addplot[color=%s, thick, mark=%s, mark size=%s, forget plot] coordinates {%s};"
                        % (col, mark, size, coords(series(r3, kmin))))
            legend.append("  \\addlegendimage{color=%s, thick, mark=%s, mark size=%s}" % (col, mark, size))
            legend.append("  \\addlegendentry{$d=3$, $N=%d$}" % N)
        out += under + over + legend
        out.append("}")
        out.append(comment("\\largeordermarks%s: the limit and the maxima of the dashed continuations%s"
                           % (suf, " (none drawn: the continuations do not settle)" if f in CO.NO_STAR else "")))
        out.append("\\newcommand*{\\largeordermarks%s}{%%" % suf)
        out.append("  \\addplot[black, only marks, mark=o, mark size=2pt, thick, forget plot] coordinates {(0,1)};")
        for N, col, r in marks:
            mx, ds = CO.peak(r, f), r["d"]
            what = "N = %d, d1..d%d = %s" % (N, len(ds), ", ".join("%.4g" % x for x in ds))
            if mx is None:
                out.append(comment("%s: no maximum beyond the known orders" % what, "  "))
                continue
            out.append(comment("%s: maximum at k = %.2f, ratio %.5f%s" % (what, mx[0], mx[1],
                                                                        "" if star(r, f) else " (no star)"), "  "))
            if star(r, f):
                out.append("  \\addplot[color=%s, only marks, mark=star, mark size=3pt, thick, forget plot] "
                           "coordinates {(%.6f,%.5f)};" % (col, 1 / mx[0], mx[1]))
        out.append("}")
    if header:
        out += ordered(fits, refit)
    return "\n".join(out) + "\n"


def ten_loop(fits, d0, refit):
    """the copy for the ten-loop paper: the bodies of the figure of beta and the numbers of its caption"""
    F = lambda N: fits["d3"]["beta N=%d" % N]
    R = lambda N: refit["d3"]["beta N=%d" % N]
    p = {CO.fitted(R(N)) for N in range(5)}
    assert len(p) == 1 and {R(N)["kmax"] for N in range(5)} == {R(1)["kmax"]} and "beta" not in CO.SMOOTHED, p
    p = p.pop()
    head = [comment("generated/largeorderfig.tex -- written by instanton/largeorderfig.py --ten-loop (make -C "
                    "instanton): the bodies of fig:largeorder, the figure of beta of the large-order paper, and "
                    "the numbers of its caption.  Do not edit by hand.")]
    M = [("lofigkmin", "%d" % KMIN, "first order of the d = 3 series shown"),
         ("lofigkmax", "%d" % R(1)["kmax"], "last order of the d = 3 series of beta"),
         ("lofigfitkmin", "%d" % (R(1)["kmax"] - p + 1), "first of the known orders through which the dashed "
          "continuation is fitted"),
         ("lofigfitterms", "%d" % p, "the fitted inverse powers of the dashed continuation, every N"),
         ("lofigbandkmin", "%d" % (R(1)["kmax"] - CO.BACK), "first order of the bands"),
         ("lofigdzeroorders", "%d" % max(int(k) for k in d0["ratios"]["1"]["beta"]),
          "orders of the exact d = 0 series"),
         ("lofigdoneNone", "%.2f" % F(1)["d1"], "the computed d1 of beta, N = 1"),
         ("lofigcorrections", WORDS[len(R(1)["d"])], "the corrections imposed on the continuations")]
    # a macro for every N whose dashed continuation has a maximum (the caption names those it uses: a maximum gained
    # or lost shows as a macro unused or undefined)
    none = []
    for N in range(5):
        mx = star(R(N), "beta")
        if mx is None:
            none.append(N)
            continue
        M.append(("lofigmaxkN%s" % ("zero", "one", "two", "three", "four")[N], "%d" % round(mx[0]),
                  "order of the maximum of the dashed continuation of beta, N = %d" % N))
    if none:
        head.append(comment("No maximum of the dashed continuation of beta for N = %s: no macro." %
                            ", ".join("%d" % N for N in none)))
    head += ["\\newcommand*{\\%s}{%s}%% %s" % m for m in M]
    return "\n".join(head) + "\n" + body(fits, d0, refit, FUNCS[:1], header=False)


def main(argv):
    fitpath, tex = IN.generated_path("fits.json"), os.path.join(IN.PAPER, "generated", "largeorderfig.tex")
    refitpath = IN.generated_path("refit-d3.json")
    tex10 = None
    it = iter(argv)
    for x in it:
        if x == "--fits":
            fitpath = next(it)
        elif x == "--refit":
            refitpath = next(it)
        elif x == "--tex":
            tex = next(it)
        elif x == "--ten-loop":
            tex10 = next(it)
        else:
            raise SystemExit(__doc__)
    fits, d0, refit = IN.load_json(fitpath), IN.exact_d0(), IN.load_json(refitpath)
    IN.write_text(tex, body(fits, d0, refit))
    if tex10:
        IN.write_text(tex10, ten_loop(fits, d0, refit))


if __name__ == "__main__":
    main(sys.argv[1:])
