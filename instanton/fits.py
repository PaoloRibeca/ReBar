#!/usr/bin/env python3
# fits.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# The fits of the large-order ratios of the ten-loop series (the continuations): the ratios of the
# coefficients of beta, eta_phi2 and eta to their leading estimate (series/largeorder.py, with the determinants
# of series/data/instanton-d3.json), fitted with the leading amplitude imposed and d1 fixed to the computed value or free, in inverse
# powers of k and as factorial series; their continuation, maxima and brackets; the alternating component of eta;
# and the calibration of the same fits on the exact series of the d = 1 O(N) oscillator, where the answer is known.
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
"""fits.py -- constrained fits of the ten-loop large-order ratios, and their calibration in d = 1.

usage: fits.py [--d1 generated/d1-d3.json] [--json OUT] [--quiet]     (default OUT: generated/fits.json)

Ratios: series/largeorder.py on series/generated/coefficients.json (beta to k = 11, eta_phi2 and eta to k = 10), with
the constants of its single source series/data/instanton-d3.json (the recomputed determinants among them: no further
factor here).  b = (N+6)/2 for beta and eta_phi2, b_eta = (N+4)/2 for eta.  Fits on k = 6..kmax:
  free         r_k = c0 (1 + d1/k + d2/k^2)
  inverse powers   r_k = 1 + d1/k + d2/k^2 + d3/k^3 + ...             (c0 = 1)
  factorial series r_k = 1 + D1/(k+b) + D2/((k+b)(k+b-1)) + ...       (c0 = 1, D1 = d1)
with d1 fixed (one, two or three further terms) or free (bracket).  The continuation: the two forms with two
further terms ("c0=1, d1 fixed, d2 d3" and "c0=1, D1=d1 fixed, D2 D3 (fact.)"), their maxima after the last known
order (the continuations of the papers are those of continuation.py; check L8 reads these maxima).  eta: an
explicit alternating term e (-1)^k/k^p, fits to the averages of consecutive orders, and the two continuation forms
fitted on the last four known orders only (k = 7..10), past the oscillation.
Calibration: the same window (k = 6..11) on the exact d = 1 series of data/exact-d1-N<N>-K250.json.xz, N = 1..4,
with the exact amplitude and d1 of data/exact-d1.json.  The least squares are solved exactly (rational arithmetic
on the floating-point data), so that the output does not depend on the platform.
"""
import os
import sys
from decimal import Decimal as Dd, localcontext
from fractions import Fraction as Fr

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import inputs as IN  # noqa: E402

sys.path.insert(0, IN.SERIES)
import largeorder as LO  # noqa: E402

FUNCS = ("beta", "eta_phi2", "eta")
NS = (0, 1, 2, 3, 4)
NS_D1 = (1, 2, 3, 4)
# the exact d = 1 ratios shown in the figures (N = 0 by continuation); the calibration stays on NS_D1
NS_D1_RATIOS = (0, 1, 2, 3, 4)
KMIN = 6
NLAST = 4
KPRED = (12, 13, 14, 15, 20, 25, 30, 40, 50, 60)
KCAL = (12, 15, 20, 30, 40, 60)
WINDOW_D1 = (6, 11)
FORMS = ("c0=1, d1 fixed, d2 d3", "c0=1, D1=d1 fixed, D2 D3 (fact.)")
BRACKET = ("c0=1, d1 free, d2 d3", "c0=1, D1 free, D2 D3 (fact.)")
MODELS = (("pow", 1, True, "c0=1, d1 fixed, d2"), ("pow", 2, True, "c0=1, d1 fixed, d2 d3"),
          ("pow", 3, True, "c0=1, d1 fixed, d2 d3 d4"), ("fac", 1, True, "c0=1, D1=d1 fixed, D2 (fact.)"),
          ("fac", 2, True, "c0=1, D1=d1 fixed, D2 D3 (fact.)"), ("fac", 3, True, "c0=1, D1=d1 fixed, D2 D3 D4 (fact.)"),
          ("pow", 2, False, "c0=1, d1 free, d2"), ("pow", 3, False, "c0=1, d1 free, d2 d3"),
          ("fac", 2, False, "c0=1, D1 free, D2 (fact.)"), ("fac", 3, False, "c0=1, D1 free, D2 D3 (fact.)"))
SCAN = (-60, -20, -10, -5, -2, 0, 2, 4, 6, 8, 10, 12, 15, 20, 30)


def b_of(f, N, d=3):
    return (N + 3 + d) / 2 if f != "eta" else (N + 1 + d) / 2


# ------------------------------------------------------------------------------------------------ least squares
def lstsq(rows, ys):
    """the exact least-squares solution of rows c = ys (normal equations in rational arithmetic), as floats"""
    R = [[Fr(x) for x in r] for r in rows]
    Y = [Fr(y) for y in ys]
    n = len(R[0])
    M = [[sum(r[i] * r[j] for r in R) for j in range(n)] + [sum(r[i] * y for r, y in zip(R, Y))] for i in range(n)]
    for i in range(n):
        p = next(q for q in range(i, n) if M[q][i] != 0)
        M[i], M[p] = M[p], M[i]
        for q in range(n):
            if q != i and M[q][i] != 0:
                f = M[q][i] / M[i][i]
                M[q] = [x - f * y for x, y in zip(M[q], M[i])]
    return [float(M[i][n] / M[i][i]) for i in range(n)]


def terms(k, model, n, B):
    """the first n correction terms: 1/k^j (pow) or 1/((k+B)(k+B-1)...(k+B-j+1)) (fac)"""
    if model == "pow":
        return [1.0 / k ** j for j in range(1, n + 1)]
    t, p = [], 1.0
    for j in range(1, n + 1):
        p *= (k + B - j + 1)
        t.append(1.0 / p)
    return t


def evaluate(k, model, coefs, B):
    """the ratio of a c0 = 1 model at order k (any real k)"""
    if model == "pow":
        return 1.0 + sum(c / k ** (j + 1) for j, c in enumerate(coefs))
    s, p = 1.0, 1.0
    for j, c in enumerate(coefs):
        p *= (k + B - j)
        s += c / p
    return s


def fit_constrained(rs, ks, model, nfree, d1, B):
    """c0 = 1; d1 fixed (then nfree further terms) or None (d1 and nfree - 1 further terms): [d1, d2, ...]"""
    rows, ys = [], []
    for k in ks:
        t = terms(k, model, nfree + 1, B)
        if d1 is None:
            rows.append(t[:nfree])
            ys.append(rs[k] - 1.0)
        else:
            rows.append(t[1:1 + nfree])
            ys.append(rs[k] - (1.0 + d1 * t[0]))
    return ([d1] if d1 is not None else []) + lstsq(rows, ys)


def fit_free(rs, ks):
    """r_k = c0 (1 + d1/k + d2/k^2): (c0, d1, d2)"""
    c = lstsq([[1.0, 1.0 / k, 1.0 / k ** 2] for k in ks], [rs[k] for k in ks])
    return c[0], c[1] / c[0], c[2] / c[0]


def model_fn(r, B):
    if r["model"] == "free":
        c0, f1, f2 = r["c0"], r["coefs"][0], r["coefs"][1]
        return lambda k: c0 * (1 + f1 / k + f2 / k ** 2)
    return lambda k, m=r["model"], co=r["coefs"]: evaluate(k, m, co, B)


def turnaround(f, k0=11, k1=400):
    """the first integer order after k0 at which f turns: (k, f(k)), or (None, None)"""
    vals = [(k, f(k)) for k in range(k0, k1 + 1)]
    for i in range(1, len(vals) - 1):
        a, b, c = vals[i - 1][1], vals[i][1], vals[i + 1][1]
        if (b - a) * (c - b) < 0:
            return vals[i]
    return None, None


def maximum(fn, k0, k1):
    """the maximum of fn on [k0, k1] (real k): a geometric scan and a golden-section refinement; None at an end"""
    ks = [k0 * (k1 / k0) ** (i / 2000) for i in range(2001)]
    i = max(range(len(ks)), key=lambda j: fn(ks[j]))
    if i in (0, len(ks) - 1):
        return None
    lo, hi = ks[i - 1], ks[i + 1]
    g = (5 ** 0.5 - 1) / 2
    for _ in range(100):
        a, b = hi - g * (hi - lo), lo + g * (hi - lo)
        if fn(a) > fn(b):
            hi = b
        else:
            lo = a
    k = (lo + hi) / 2
    return [k, fn(k)]


def maxres(rs, ks, model, co, B):
    return max(abs(rs[k] - evaluate(k, model, co, B)) for k in ks)


# ------------------------------------------------------------------------------------------------- d = 3 fits
def fit_all(rs, ks, d1, B):
    """{model tag: {c0, coefs, model, resid}} for the free fit and every model of MODELS"""
    res = {}
    c0, f1, f2 = fit_free(rs, ks)
    res["free c0(1+d1/k+d2/k^2)"] = dict(c0=c0, coefs=[f1, f2], model="free",
                                         resid={k: rs[k] - c0 * (1 + f1 / k + f2 / k ** 2) for k in ks})
    for model, nf, fixed, tag in MODELS:
        co = fit_constrained(rs, ks, model, nf, d1 if fixed else None, B)
        res[tag] = dict(c0=1.0, coefs=co, model=model, resid={k: rs[k] - evaluate(k, model, co, B) for k in ks})
    for r in res.values():
        r["maxres"] = max(abs(v) for v in r["resid"].values())
        if r["model"] == "free" or len(r["coefs"]) > 1:
            fn = model_fn(r, B)
            r["pred"] = {k: fn(k) for k in KPRED}
            r["turn"] = list(turnaround(fn))
    return res


def scan(rs, ks, B):
    """the largest residual of the two continuation forms against the imposed d1"""
    return {d: [maxres(rs, ks, "pow", fit_constrained(rs, ks, "pow", 2, float(d), B), B),
                maxres(rs, ks, "fac", fit_constrained(rs, ks, "fac", 2, float(d), B), B)] for d in SCAN}


def alternating(rs, ks, d1):
    """eta: c0 = 1 inverse-power fits with e (-1)^k/k^p (p = 0, 1, 2), and fits to the averages of consecutive
    orders with the model averaged the same way; d1 fixed (residuals) and free (the fitted d1)"""
    out = {}
    for p in (0, 1, 2):
        alt = lambda k: (-1) ** k / k ** p
        y = [rs[k] - 1 - d1 / k for k in ks]
        c = lstsq([[1 / k ** 2, 1 / k ** 3, alt(k)] for k in ks], y)
        mr = max(abs(yy - (c[0] / k ** 2 + c[1] / k ** 3 + c[2] * alt(k))) for yy, k in zip(y, ks))
        c3 = lstsq([[1 / k, 1 / k ** 2, alt(k)] for k in ks], [rs[k] - 1 for k in ks])
        c2 = lstsq([[1 / k, 1 / k ** 2, 1 / k ** 3, alt(k)] for k in ks], [rs[k] - 1 for k in ks])
        out["alt p=%d" % p] = dict(fixed_d1=dict(d2=c[0], d3=c[1], e=c[2], maxres=mr), free_d1_d2=c3[0],
                                   free_d1_d2_d3=c2[0])
    kb = ks[:-1]
    av = lambda fn, k: (fn(k) + fn(k + 1)) / 2
    rb = {k: (rs[k] + rs[k + 1]) / 2 for k in kb}
    y = [rb[k] - 1 - d1 * av(lambda q: 1.0 / q, k) for k in kb]
    rows = [[av(lambda q: q ** -2.0, k), av(lambda q: q ** -3.0, k)] for k in kb]
    c = lstsq(rows, y)
    mr = max(abs(yy - (c[0] * r[0] + c[1] * r[1])) for yy, r in zip(y, rows))
    c2 = lstsq([[av(lambda q: 1.0 / q, k), av(lambda q: q ** -2.0, k), av(lambda q: q ** -3.0, k)] for k in kb],
               [rb[k] - 1 for k in kb])
    c3 = lstsq([[av(lambda q: 1.0 / q, k), av(lambda q: q ** -2.0, k)] for k in kb], [rb[k] - 1 for k in kb])
    out["pair averages"] = dict(fixed_d1=dict(d2=c[0], d3=c[1], maxres=mr), free_d1_d2=c3[0], free_d1_d2_d3=c2[0])
    return out


def d3_fits(d1s):
    """per N and function: ratios, fits, continuation maxima, bracket, scan (and the alternating component of eta)"""
    coef = IN.coefficients()
    out = {}
    for N in NS:
        for f in FUNCS:
            B = b_of(f, N)
            rows = LO.ratios(coef, f, N)
            rs = {k: r for k, _, _, _, r in rows}
            es = {k: max(abs(e / a), 1e-12) for k, _, e, a, _ in rows}
            ks = [k for k in sorted(rs) if k >= KMIN]
            d1 = d1s[str(N)]["d1"][f]
            fits = fit_all(rs, ks, d1, B)
            br = [fits[t]["coefs"][0] for t in BRACKET]
            r = {"N": N, "f": f, "b": B, "d1": d1, "kmin": KMIN, "kmax": ks[-1],
                 "ratios": {str(k): [rs[k], es[k]] for k in sorted(rs)}, "fits": fits,
                 "maxima": {t: maximum(model_fn(fits[t], B), ks[-1], 3000) for t in FORMS},
                 "bracket": dict(low=min(br), high=max(br), inside=min(br) <= d1 <= max(br),
                                 single=[fits["c0=1, d1 free, d2"]["coefs"][0], fits["c0=1, D1 free, D2 (fact.)"]["coefs"][0]]),
                 "scan": scan(rs, ks, B)}
            if f == "eta":
                r["alternating"] = alternating(rs, ks, d1)
                r["last"] = last_orders(rs, ks[-NLAST:], d1, B)
            out["%s N=%d" % (f, N)] = r
    return out


def last_orders(rs, ks, d1, B):
    """eta: the two continuation forms fitted on the last known orders only, past the oscillation, and their maxima"""
    fits = {}
    for model, tag in zip(("pow", "fac"), FORMS):
        co = fit_constrained(rs, ks, model, 2, d1, B)
        fn = lambda k, m=model, c=co: evaluate(k, m, c, B)
        fits[tag] = dict(c0=1.0, coefs=co, model=model, resid={k: rs[k] - fn(k) for k in ks},
                         maxres=maxres(rs, ks, model, co, B), pred={k: fn(k) for k in KPRED})
    return {"kmin": ks[0], "kmax": ks[-1], "fits": fits,
            "maxima": {t: maximum(model_fn(fits[t], B), ks[-1], 3000) for t in FORMS}}


# ---------------------------------------------------------------------------------------------- d = 1 calibration
def exact_ratios_d1(N, ex):
    """the exact d = 1 ratios r_k = coef_k/(C (-a)^k Gamma(k+b+1)/Gamma(b+1)), k = 1..80, a = 3/(N+8), with the
    exact amplitude C; {f: (ratios, d1, d2, b)}"""
    ser = IN.exact_d1_series(N)
    summ = ex["N"][str(N)]
    out = {}
    with localcontext() as ctx:
        ctx.prec = 60
        a = Dd(3) / Dd(N + 8)
        for f in FUNCS:
            key = f + "_paper"
            b = Dd(N + 4) / 2 if f != "eta" else Dd(N + 2) / 2
            est, rs = Dd(summ[key]["C"]["value"]), {}
            for k in range(1, 81):
                est = est * (-a) * (k + b)
                rs[k] = float(Dd(ser[key][k]) / est)
            if rs[60] < 0:
                rs = {k: -v for k, v in rs.items()}
            out[f] = (rs, float(summ[key]["d1"]["value"]), float(summ[key]["d2"]["value"]), float(b))
    return out


def calibration():
    """the window fits on the exact d = 1 series, N = 1..4: {f N=n: {...}}; and the exact ratios, N = 0..4"""
    ex = IN.exact_d1()
    out, ratios = {}, {}
    for N in NS_D1_RATIOS:
        er = exact_ratios_d1(N, ex)
        ratios[str(N)] = {f: {str(k): v for k, v in er[f][0].items()} for f in FUNCS}
        if N not in NS_D1:
            continue
        for f in FUNCS:
            rs, d1x, d2x, B = er[f]
            ks = list(range(WINDOW_D1[0], WINDOW_D1[1] + 1))
            c0, f1, f2 = fit_free(rs, ks)
            co = fit_constrained(rs, ks, "pow", 2, d1x, B)
            cf = fit_constrained(rs, ks, "fac", 2, d1x, B)
            free3 = fit_constrained(rs, ks, "pow", 3, None, B)
            fac3 = fit_constrained(rs, ks, "fac", 3, None, B)
            perr = {"free": {str(k): c0 * (1 + f1 / k + f2 / k ** 2) / rs[k] - 1 for k in KCAL},
                    "pow d1 exact, d2 d3": {str(k): evaluate(k, "pow", co, B) / rs[k] - 1 for k in KCAL},
                    "fac D1 exact, D2 D3": {str(k): evaluate(k, "fac", cf, B) / rs[k] - 1 for k in KCAL}}
            lo, hi = min(free3[0], fac3[0]), max(free3[0], fac3[0])
            out["%s N=%d" % (f, N)] = dict(
                N=N, f=f, b=B, window=list(WINDOW_D1), d1_exact=d1x, d2_exact=d2x, free=[c0, f1, f2], fixed=co,
                fixed_fact=cf, fixed_maxres=[maxres(rs, ks, "pow", co, B), maxres(rs, ks, "fac", cf, B)],
                d1free2=fit_constrained(rs, ks, "pow", 2, None, B), d1free3=free3, D1free_fact=fac3,
                bracket=dict(low=lo, high=hi, inside=lo <= d1x <= hi, miss=max(lo - d1x, d1x - hi, 0.0)),
                pred_err=perr)
    return out, ratios


# ------------------------------------------------------------------------------------------------------- output
def report(res):
    L = ["d = 3: the ratios of the ten-loop coefficients to their leading estimate (recomputed determinants), "
         "fitted on k >= %d" % KMIN]
    for key, r in res["d3"].items():
        L.append("\n=== %s: b = %g, computed d1 = %.6f, k = %d..%d ===" % (key, r["b"], r["d1"], r["kmin"], r["kmax"]))
        L.append("   ratios: " + "  ".join("k=%s %.6f" % (k, v[0]) for k, v in r["ratios"].items()))
        for tag, m in r["fits"].items():
            L.append("   %-38s c0 %.4f  coefs %s  max|res| %.2e%s" % (
                tag, m["c0"], " ".join("%+.4g" % x for x in m["coefs"]), m["maxres"],
                ("  r(12,20,60) %.4f %.4f %.4f" % (m["pred"][12], m["pred"][20], m["pred"][60])) if "pred" in m else ""))
        for t, mx in r["maxima"].items():
            L.append("   maximum after k = %d, %s: %s" % (r["kmax"], t, "k = %.2f, ratio %.5f" % tuple(mx) if mx else "none"))
        b = r["bracket"]
        L.append("   d1-free bracket [%.3f, %.3f]: computed %s" % (b["low"], b["high"], "inside" if b["inside"] else "OUTSIDE"))
        L.append("   scan (imposed d1: max|res| pow | fac): " + ", ".join("%s: %.1e|%.1e" % (d, *v) for d, v in r["scan"].items()))
        if "alternating" in r:
            for t, a in r["alternating"].items():
                L.append("   eta %s: d1 fixed max|res| %.1e; d1 free (d2) %.2f, (d2 d3) %.2f" % (
                    t, a["fixed_d1"]["maxres"], a["free_d1_d2"], a["free_d1_d2_d3"]))
        if "last" in r:
            la = r["last"]
            for t, m in la["fits"].items():
                mx = la["maxima"][t]
                L.append("   eta, k = %d..%d only, %-32s coefs %s  max|res| %.2e  maximum %s" % (
                    la["kmin"], la["kmax"], t, " ".join("%+.4g" % x for x in m["coefs"]), m["maxres"],
                    "k = %.2f, ratio %.5f" % tuple(mx) if mx else "none"))
    L.append("\nd = 1 calibration: the window k = %d..%d of the exact series, N = 1..4" % WINDOW_D1)
    for key, c in res["calibration"].items():
        L.append("   %-12s exact d1 %+.4f; free c0 %.4f d1 %+.3f; c0 = 1, d1 exact: max|res| %.1e | %.1e; "
                 "bracket [%.3f, %.3f] %s (miss %.3f); r_60 predicted/exact - 1: free %+.1e, pow %+.1e, fac %+.1e" % (
                     key, c["d1_exact"], c["free"][0], c["free"][1], c["fixed_maxres"][0], c["fixed_maxres"][1],
                     c["bracket"]["low"], c["bracket"]["high"], "in" if c["bracket"]["inside"] else "out",
                     c["bracket"]["miss"], c["pred_err"]["free"]["60"], c["pred_err"]["pow d1 exact, d2 d3"]["60"],
                     c["pred_err"]["fac D1 exact, D2 D3"]["60"]))
    return "\n".join(L) + "\n"


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    return x


def main(argv):
    d1path, out, quiet = IN.generated_path("d1-d3.json"), IN.generated_path("fits.json"), False
    it = iter(argv)
    for x in it:
        if x == "--d1":
            d1path = next(it)
        elif x == "--json":
            out = next(it)
        elif x == "--quiet":
            quiet = True
        else:
            raise SystemExit(__doc__)
    cal, d1ratios = calibration()
    res = {"_comment": "fits of the ten-loop large-order ratios with the computed d1 of "
                       "%s, and their calibration on the exact d = 1 series; written by instanton/fits.py"
                       % os.path.basename(d1path),
           "forms": list(FORMS), "bracket_forms": list(BRACKET),
           "d3": d3_fits(IN.load_json(d1path)["N"]), "calibration": cal, "d1_ratios": d1ratios}
    IN.write_json(out, jsonable(res))
    if not quiet:
        sys.stdout.write(report(res))


if __name__ == "__main__":
    main(sys.argv[1:])
