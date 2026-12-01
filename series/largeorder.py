#!/usr/bin/env python3
"""
    largeorder.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>

    The large-order test of the series: every coefficient of beta, eta and eta_phi2 in Nickel's coupling
    gN = (N+8) g/(48 pi) (Phi4tools' ubar) is divided by its leading large-order estimate
    c (-1/A)^k Gamma(k+b) with the instanton constants of d = 3, the formula as implemented by Riccardo Guida in
    ribeta.asymptotics.m (2003-04) for the seven-loop computation, the constants ReBar's own recomputation
    (data/instanton-d3.json, every certified digit: A = 113.3835078153, the determinants DBAR1 =
    10.5457401392316 and DBAR13 = 1.45712975127611, where Brezin-Parisi's were 10.544 and 1.4571; Zinn-Justin, Quantum
    Field Theory and Critical Phenomena, 3rd ed., Eq. (28.73): a(d = 3) = 0.147774232 * 9/(N+8)), and the exponents
    b_beta = 3 + N/2, b_eta = 2 + N/2, b_eta2 = 3 + N/2 in the Gamma(k+b+1) convention (a = 48 pi/(9 A) =
    0.14777423 at N = 1). The ratios must approach 1; the test catches an error of a per cent in a new
    coefficient, not a smaller one (thesis section 6.3.2.2; the 2004 criterion: the last three ratios decrease
    towards 1).

    usage: largeorder.py [--ledger DIR] [--N 0,1,2,3,4] [--tex FILE] [--fit-tex FILE]
    --fit-tex: the ratios of beta and eta_phi2 to their leading estimates are fitted, for N = 0..4, with
    c0 (1 + d1/k + d2/k^2) from k = 6 on, each of the last three orders is predicted from the lower ones, and the
    numbers the text quotes are written as macros (papers/ten-loop/generated/largeorder-fit.tex); with them, those of
    the exact series it compares the ratios with (below).
    Reads the coefficients through coefficients.py; --tex writes the paper's table (a ruledtabular block, N = 1).

    The exact series (data/exact-d0-d1.json): beta in the paper's scheme for the d = 0 O(N) model, N = 0..4, and for
    the anharmonic oscillator, d = 1 and N = 1, divided by the same leading estimate with the instanton constants of
    their dimension (estimate(), the closed forms of the file): r_k = f_k / [C prod_(i=1..k) (-a (i + b))], C = c
    Gamma(b+1), the product in exact integer arithmetic.  Their extrapolation is Richardson's of order 4, the value at
    1/k = 0 of the polynomial of degree 4 in 1/k through the ratios of the last five orders; the text quotes |limit - 1|
    rounded up to one digit, for d = 1 and the largest over the N of d = 0, and the limit c0 of the free fit above
    applied to the ratios of the oscillator over the orders of the fit of beta (k = 6..11).

    This program was designed and developed by the author(s),
    with the assistance of the following AI tool(s):
      2026 Claude (Anthropic).
    The final logic and implementation were reviewed and verified in
    their entirety by the author(s).

    This program is free software: you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.

    This program is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU General Public License for more details.

    You should have received a copy of the GNU General Public License
    along with this program.  If not, see <https://www.gnu.org/licenses/>.
"""
import json
import os
import sys
import math
from math import exp, factorial, gamma, pi, sqrt

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import coefficients as CO  # noqa: E402

# d = 3 constants: ReBar's own recomputation, from their single source data/instanton-d3.json (the action AA and the
# integrals I1, I6, H3 (146-148 digits) and the determinants DBAR1, DBAR13 (117 digits); 48 pi/(9 AA) = a(d = 3)
# of Zinn-Justin's book, 3rd ed., Eq. (28.73)); the formula is that of ribeta.asymptotics.m, whose constants
# (Brezin-Parisi: DBAR1 = 10.544, DBAR13 = 1.4571) the file keeps as "classic"
CONSTANTS = os.path.join(HERE, "data", "instanton-d3.json")
with open(CONSTANTS) as _fh:
    _K = json.load(_fh)["constants"]
DBAR1, DBAR13, I1, AA, I6, H3 = (float(_K[k]["value"]) for k in ("DBAR1", "DBAR13", "I1", "AA", "I6", "H3"))
D = 3
PM = -1   # sign of the instanton integral from the square root of the determinant


def nickel(n): return (n + 8) / (48 * pi)


def constants():
    """the constants of the estimate in d = 3, read at each call (the checks L1 and L2 set those of d = 0 and 1 in their
    place); the exact series of d = 0 and 1 bring their own (exact_constants())"""
    return {"D": D, "AA": AA, "I1": I1, "I6": I6, "H3": H3, "DBAR1": DBAR1, "DBAR13": DBAR13, "nk": nickel}


def estimate(k, f, n, K):
    """Leading large-order estimate of the coefficient of gN^k in f = beta, eta or eta_phi2 at N = n, with the constants
    K of one dimension (D, AA, I1, I6, H3, DBAR1, DBAR13 and the coupling nk(n))."""
    d, A, nk = K["D"], K["AA"], K["nk"](n)
    bb = lambda e: (n - 1 + d + e) / 2
    kk = lambda e: pi ** (n / 2) * factorial(e) / (factorial(e // 2) * 2 ** (e - 1) * gamma((n + e) / 2))
    i4 = 2 / 3 * A
    dz = d ** (-d / 2) * (2 * A / pi) ** bb(0) * K["DBAR1"] ** -0.5 * K["DBAR13"] ** (-(n - 1) / 2) * \
        (K["I6"] / i4 - 1) ** (d / 2)
    dzscaled = lambda e: (PM / (2 * pi)) / (A ** bb(e)) * dz * kk(e)
    ff = lambda e: -(sqrt(6) * K["I1"]) ** e
    fac = lambda k, b: -(-1 / A) ** k * gamma(k + b)
    if f == "beta":
        return (-(4 - d) * exp(-nk * A)) * dzscaled(4) * ff(4) * fac(k, bb(4) + 1) * nk ** (1 - k)
    if f == "eta":
        return ((4 - d) * exp(-nk * A)) * dzscaled(2) * (6 * K["H3"] * K["I1"] / d) * fac(k, bb(2) + 1) * nk ** (-k)
    if f == "eta_phi2":
        return (-(4 - d) ** 2 / 2 * exp(-nk * A)) * dzscaled(2) * ff(2) * fac(k, bb(2) + 2) * nk ** (-k)
    raise ValueError(f)


def asymptotic(k, f, n):
    """Leading large-order estimate of the coefficient of gN^k in f = beta, eta or eta_phi2 at N = n (d = 3)."""
    return estimate(k, f, n, constants())


def ratios(res, f, n):
    """(k, coefficient, error, estimate, ratio) for every available order k >= 3 of f at N = n."""
    out = []
    for k in sorted(int(x) for x in res["coefficients"][f]):
        if k < 3:
            continue
        v, e = res["coefficients"][f][str(k)]["N"][str(n)][:2]
        a = asymptotic(k, f, n)
        out.append((k, v, e, a, v / a))
    return out


# ------------------------------------------------------------------------------------------- subleading corrections
KMIN = 6          # first order of the fits (the ratios settle from k = 6 on)


def lsq(rows, ys):
    """least squares for a few parameters (normal equations, Gaussian elimination with pivoting)"""
    k = len(rows[0])
    A = [[sum(r[i] * r[j] for r in rows) for j in range(k)] for i in range(k)]
    b = [sum(r[i] * y for r, y in zip(rows, ys)) for i in range(k)]
    for i in range(k):
        p = max(range(i, k), key=lambda q: abs(A[q][i])); A[i], A[p] = A[p], A[i]; b[i], b[p] = b[p], b[i]
        for q in range(k):
            if q != i:
                f = A[q][i] / A[i][i]; A[q] = [x - f * y for x, y in zip(A[q], A[i])]; b[q] -= f * b[i]
    return [b[i] / A[i][i] for i in range(k)]


def fit(rs, kmin=KMIN, kmax=None):
    """fit ratio_k = c0 (1 + d1/k + d2/k^2) to the orders kmin..kmax of {k: ratio}; (c0, d1, d2, max |residual|)"""
    ks = [k for k in sorted(rs) if k >= kmin and (kmax is None or k <= kmax)]
    c = lsq([[1.0, 1.0 / k, 1.0 / k ** 2] for k in ks], [rs[k] for k in ks])
    res = max(abs(rs[k] - (c[0] + c[1] / k + c[2] / k ** 2)) / abs(rs[k]) for k in ks)
    return c[0], c[1] / c[0], c[2] / c[0], res


def predictions(rs, last=3, kmin=KMIN):
    """{K: predicted/computed - 1} for the last orders K, each predicted by the fit to kmin..K-1 (at least 4 orders)"""
    out = {}
    for K in sorted(rs)[-last:]:
        if len([k for k in rs if kmin <= k < K]) < 4:
            continue
        c0, d1, d2, _ = fit(rs, kmin, K - 1)
        out[K] = c0 * (1 + d1 / K + d2 / K ** 2) / rs[K] - 1
    return out


def fit_report(res, ns=(0, 1, 2, 3, 4)):
    """per N and function (beta, eta_phi2): the fit of the ratios and the leave-out predictions of the last orders"""
    rep = {}
    for n in ns:
        for f in ("beta", "eta_phi2"):
            rs = {k: r for k, _, _, _, r in ratios(res, f, n)}
            c0, d1, d2, mres = fit(rs)
            rep[(n, f)] = {"c0": c0, "d1": d1, "d2": d2, "res": mres, "kmax": max(rs), "pred": predictions(rs)}
    return rep


# ---------------------------------------------------------------------------------- the exact series, d = 0 and 1
EXACT = os.path.join(HERE, "data", "exact-d0-d1.json")
RICHARDSON = 4        # the order of the extrapolation: the polynomial in 1/k through the ratios of the last 5 orders
SCALE = 10 ** 60      # the exact series divided by the k dependence of the estimate, as integer multiples of 1/SCALE
WORDS = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten")


def decimal(s):
    """a decimal string as the pair of integers (n, e) of its exact value n 10^e"""
    m, _, x = s.lower().partition("e")
    i, _, f = m.lstrip("+-").partition(".")
    return (-1 if m.startswith("-") else 1) * int(i + f), (int(x) if x else 0) - len(f)


def fraction(s):
    """a decimal string as the pair of integers (p, q) of its exact value p/q"""
    n, e = decimal(s)
    return (n * 10 ** e, 1) if e >= 0 else (n, 10 ** -e)


def exact_constants(c):
    """the constants of the estimate in d = 0 or 1 from their entry of data/exact-d0-d1.json, as constants() gives those
    of d = 3 (nk = (N+8) B/6, B the bubble), with the action and the bubble also as exact fractions"""
    K = {x: float(v["value"]) for x, v in c.items() if isinstance(v, dict)}
    K["D"], bubble = c["D"], K["bubble"]
    K["nk"] = lambda n: (n + 8) * bubble / 6
    K["AAq"], K["bubbleq"] = fraction(c["AA"]["value"]), fraction(c["bubble"]["value"])
    return K


def exact_terms(f, n, K, coeffs):
    """the exact series f_k (decimal strings, k = 0..kmax) divided by the k dependence of the estimate in its dimension,
    t_k = f_k / prod_(i=1..k) [-a (i + b)] for k >= 1, as the integers round(t_k SCALE), and C = c Gamma(b + 1), so that
    r_k = t_k / C: a = 6/(A (N+8) B) and 2b = N + 3 + d (N + 1 + d for eta) exactly, with A the action and B the bubble
    of the dimension, as estimate() has them (asserted: estimate() = C prod_(i=1..k) [-a (i + b)] for k = 1..12)"""
    (pa, qa), (pb, qb) = K["AAq"], K["bubbleq"]
    p, q = 6 * qa * qb, pa * pb * (n + 8)
    g = math.gcd(p, q); p, q = p // g, q // g
    b2 = n + (1 if f == "eta" else 3) + K["D"]
    C, prod = estimate(0, f, n, K), 1.0
    for k in range(1, 13):
        prod *= -p / q * (2 * k + b2) / 2
        if abs(estimate(k, f, n, K) / (C * prod) - 1) > 1e-12:
            raise SystemExit("largeorder.py: the exact k dependence of the estimate is not estimate()'s (%s, N = %d, "
                             "k = %d)" % (f, n, k))
    T, num, den = {}, 1, 1
    for k in range(1, len(coeffs)):
        num, den = num * -2 * q, den * p * (2 * k + b2)            # 1/prod_(i=1..k) [-a (i + b)] = num/den
        m, e = decimal(coeffs[k])
        x, y = m * num * SCALE * 10 ** max(e, 0), den * 10 ** max(-e, 0)
        T[k] = (2 * x + y) // (2 * y)
    return T, C


def richardson(T, kmax, m=RICHARDSON):
    """the Richardson extrapolation of order m of the orders kmax-m..kmax of T (k: round(t_k SCALE)), the value at
    1/k = 0 of the polynomial of degree m in 1/k through them: sum_j (-1)^(m-j) k_j^m binom(m, j) t_(k_j) / m!,
    k_j = kmax - m + j, in integer arithmetic"""
    binom = lambda j: factorial(m) // (factorial(j) * factorial(m - j))
    s = sum((-1) ** (m - j) * (kmax - m + j) ** m * binom(j) * T[kmax - m + j] for j in range(m + 1))
    return s / (factorial(m) * SCALE)


def exact_report(kfit, path=EXACT):
    """{(d, N): ...} for every exact series of beta: the orders, the ratios r_k, |limit - 1| of the extrapolation, and
    for d = 1 the free fit of the d = 3 ratios, fit(), applied to its own ratios on k = KMIN..kfit"""
    with open(path) as fh:
        data = json.load(fh)
    out = {}
    for d in sorted(data["series"], key=int):
        K = exact_constants(data["constants"][d])
        for n in sorted(data["series"][d], key=int):
            coeffs = data["series"][d][n]["beta"]
            T, C = exact_terms("beta", int(n), K, coeffs)
            kmax = len(coeffs) - 1
            r = {k: T[k] / SCALE / C for k in T}
            v = {"orders": kmax, "r": r, "dev": abs(richardson(T, kmax) / C - 1)}
            if int(d) == 1:
                v["fit"] = fit(r, KMIN, kfit)
            out[(int(d), int(n))] = v
    return out


def fit_tex(rep, path, ex):
    """macros for the text: \\lofit... and \\loexact... (see the comments in the file)"""
    def sci1(x, up=False):  # one digit; up: a bound, rounded up
        e = int(math.floor(math.log10(abs(x)))); m = x / 10 ** e
        m = math.ceil(m - 1e-9) if up else round(m)
        return "%.0f\\times10^{%d}" % (m, e) if m < 10 else "10^{%d}" % (e + 1)
    def sciup(x):  # a bound: two digits, rounded up
        e = int(math.floor(math.log10(abs(x)))); m = math.ceil(abs(x) / 10 ** e * 10 - 1e-9) / 10
        return "%.1f\\times10^{%d}" % (m, e) if m < 10 else "10^{%d}" % (e + 1)
    beta = [v for (n, f), v in rep.items() if f == "beta"]; phi = [v for (n, f), v in rep.items() if f == "eta_phi2"]
    pb = [abs(x) for v in beta for k, x in v["pred"].items() if k >= 9]
    pb1 = [abs(x) for (n, f), v in rep.items() if f == "beta" and n == 1 for k, x in v["pred"].items() if k >= 9]
    pp = [abs(x) for v in phi for k, x in v["pred"].items() if k >= 9]
    d0 = sorted(n for d, n in ex if d == 0); d1 = ex[(1, 1)]
    if len({ex[(0, n)]["orders"] for n in d0}) != 1:
        raise SystemExit("largeorder.py: the exact d = 0 series of %s do not have the same number of orders" % EXACT)
    nrich = RICHARDSON + 1
    L = ["% generated/largeorder-fit.tex -- the subleading fit of the large-order ratios (Sec. III C), N = 0..4.",
         "% WRITTEN BY series/largeorder.py --fit-tex (make -C series): do not edit by hand.",
         "%% ratio_k = c0 (1 + d1/k + d2/k^2) fitted to k = %d..kmax; predictions: each of the last orders from the lower ones." % KMIN,
         "\\newcommand*{\\lofitkmin}{%d}" % KMIN,
         "\\newcommand*{\\lofitkmaxbeta}{%d}\\newcommand*{\\lofitkmaxphi}{%d}" % (max(v["kmax"] for v in beta), max(v["kmax"] for v in phi)),
         "\\newcommand*{\\lofitresbeta}{%s}\\newcommand*{\\lofitresphi}{%s}" % (
             sci1(max(v["res"] for v in beta), up=True), sci1(max(v["res"] for v in phi), up=True)),
         "\\newcommand*{\\lofitdonemin}{%.1f}\\newcommand*{\\lofitdonemax}{%.1f}" % (min(v["d1"] for v in beta + phi), max(v["d1"] for v in beta + phi)),
         "\\newcommand*{\\lofitdtwomin}{%.0f}\\newcommand*{\\lofitdtwomax}{%.0f}" % (min(v["d2"] for v in beta + phi), max(v["d2"] for v in beta + phi)),
         "\\newcommand*{\\lofitcomin}{%.1f}\\newcommand*{\\lofitcomax}{%.1f}" % (min(v["c0"] for v in beta + phi), max(v["c0"] for v in beta + phi)),
         "\\newcommand*{\\lofitpredbeta}{%s}\\newcommand*{\\lofitpredbetaone}{%s}\\newcommand*{\\lofitpredphi}{%s}" % (sciup(max(pb)), sciup(max(pb1)), sciup(max(pp))),
         "% The exact series of beta (data/exact-d0-d1.json), divided by the same estimate in their dimension: the",
         "% orders of the oscillator (d = 1, N = 1) and of the d = 0 model (N = Nmin..Nmax); |limit - 1| of the",
         "%% Richardson extrapolation of order %d (the polynomial in 1/k through the last %d ratios, at 1/k = 0)," % (
             RICHARDSON, nrich),
         "% rounded up, for d = 1 and the largest over the N of d = 0; c0 of the free fit above on the oscillator's",
         "%% ratios, k = %d..%d." % (KMIN, max(v["kmax"] for v in beta)),
         "\\newcommand*{\\loexactdoneorders}{%d}" % d1["orders"],
         "\\newcommand*{\\loexactdzeroorders}{%d}" % ex[(0, d0[0])]["orders"],
         "\\newcommand*{\\loexactdzeroNmin}{%d}\\newcommand*{\\loexactdzeroNmax}{%d}" % (d0[0], d0[-1]),
         "\\newcommand*{\\loexactrichorders}{%s}" % (WORDS[nrich] if nrich < len(WORDS) else "%d" % nrich),
         "\\newcommand*{\\loexactdoneextr}{%s}" % sci1(d1["dev"], up=True),
         "\\newcommand*{\\loexactdzeroextr}{%s}" % sci1(max(ex[(0, n)]["dev"] for n in d0), up=True),
         # the first digits of the value, truncated (never rounded), since an ellipsis follows them
         "\\newcommand*{\\loexactdonefit}{%.3f\\ldots}" % (math.floor(d1["fit"][0] * 1000) / 1000.0),
         ""]
    with open(path, "w") as fh:
        fh.write("\n".join(L))


def main(argv):
    ledger = None; ns = [1]; tex = None; fitpath = None
    it = iter(argv)
    for x in it:
        if x == "--ledger": ledger = next(it)
        elif x == "--N": ns = [int(t) for t in next(it).split(",")]
        elif x == "--tex": tex = next(it)
        elif x == "--fit-tex": fitpath = next(it)
        else: raise SystemExit(__doc__)
    res = CO.compute(ledger) if ledger else CO.compute()
    rows = {}
    for n in ns:
        print("N = %d: ratio of each coefficient of gN^k to its leading large-order estimate" % n)
        print("  k   beta                 eta                  eta_phi2")
        rb, re_, r2 = (dict((r[0], r) for r in ratios(res, f, n)) for f in ("beta", "eta", "eta_phi2"))
        for k in sorted(set(rb) | set(re_) | set(r2)):
            cells = []
            for r in (rb, re_, r2):
                cells.append("%8.4f" % r[k][4] if k in r else "        ")
            print("  %d   %s" % (k, "   ".join(cells)))
        rows[n] = (rb, re_, r2)
    if tex:
        rb, re_, r2 = rows[1] if 1 in rows else rows[ns[0]]
        L = ["% generated/largeorder.tex -- body of Table tab:largeorder: coefficient / leading large-order estimate at N = 1.",
             "% WRITTEN BY series/largeorder.py (make -C series): do not edit by hand.",
             "\\begin{ruledtabular}", "\\begin{tabular}{lrrr}",
             "$k$ & $\\beta$ & $\\eta$ & $\\eta_{\\phi^2}$ \\\\", "\\hline"]
        for k in sorted(set(rb) | set(re_) | set(r2)):
            c = []
            for r in (rb, re_, r2):
                if k in r:
                    s = "%.3f" % r[k][4]
                    c.append("$%s$" % s if s.startswith("-") else s)     # a minus sign, not a hyphen
                else:
                    c.append("---")
            L.append("%d & %s \\\\" % (k, " & ".join(c)))
        L += ["\\end{tabular}", "\\end{ruledtabular}", ""]
        with open(tex, "w") as f:
            f.write("\n".join(L))
        print("wrote", os.path.relpath(tex, os.path.dirname(HERE)))
    if fitpath:
        rep = fit_report(res)
        print("subleading fit ratio = c0 (1 + d1/k + d2/k^2), k = %d..kmax; predicted/computed - 1 for the last orders" % KMIN)
        for (n, f), v in sorted(rep.items()):
            print("  N=%d %-8s c0 %.4f  d1 %+.3f  d2 %+.3f  max residual %.1e   %s" % (n, f, v["c0"], v["d1"], v["d2"], v["res"],
                  "  ".join("k=%d: %+.1e" % (k, x) for k, x in sorted(v["pred"].items()))))
        kfit = max(v["kmax"] for (n, f), v in rep.items() if f == "beta")
        ex = exact_report(kfit)
        print("exact series of beta (%s), the same estimate in their dimension: |limit - 1| of the Richardson "
              "extrapolation of order %d on the last %d orders; the free fit on k = %d..%d"
              % (os.path.relpath(EXACT, HERE), RICHARDSON, RICHARDSON + 1, KMIN, kfit))
        for (d, n), v in sorted(ex.items()):
            print("  d=%d N=%d  %3d orders  r_kmax %.8f  |limit - 1| %.2e%s" % (
                d, n, v["orders"], v["r"][v["orders"]], v["dev"],
                "  free fit c0 %.4f d1 %+.3f d2 %+.3f" % v["fit"][:3] if "fit" in v else ""))
        fit_tex(rep, fitpath, ex)
        print("wrote", os.path.relpath(fitpath, os.path.dirname(HERE)))


if __name__ == "__main__":
    main(sys.argv[1:])
