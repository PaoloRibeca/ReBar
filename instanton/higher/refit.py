#!/usr/bin/env python3
# refit.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# The continuation of the ten-loop large-order ratios of beta, eta_phi2 and eta (N = 0..4) with the computed
# corrections imposed: d1 alone, d1 and d2, d1 to d3, d1 to d4 (generated/d2-d3.json; d3 with the leaf
# tables, data/d3-leaf-d3.json; d4, data/d4-d3.json, with its measured kernel-table correction),
# each through the last two, three and four known orders (so that every continuation joins the known ratios) in two
# forms (inverse powers of k and the factorial series), with the maxima of the continued ratios and their values at
# chosen k; and the same procedure on the exact d = 1 series, where every correction is known, as its calibration.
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
"""refit.py -- the large-order ratios continued with d1 to d4 imposed, and the calibration in d = 1.

usage: refit.py [--json OUT] [--d2 FILE] [--d3 FILE] [--d4 FILE]     (default OUT: generated/refit-d3.json)

Forms: 'pow' r_k = 1 + d1/k + d2/k^2 + d3/k^3 + d4/k^4 + (free terms); 'fac' r_k = 1 + D1/(k+b) +
D2/((k+b)(k+b-1)) + ..., D1 = d1, D2 = d2 + b d1, D3 = d3 + (2b - 1) D2 - b^2 d1,
D4 = d4 + 3(b - 1) D3 - (3b^2 - 3b + 1) D2 + b^3 d1.  Windows (kmax the last known order): 'last2' through kmax-1, kmax
with two free terms, 'last3' through kmax-2..kmax with three, 'last4' through kmax-3..kmax with four.  Every
continuation passes through the known ratios of its window: least squares with fewer free terms than orders cannot
follow the known ratios once three large corrections are imposed, and end above the last of them; they are kept
outside the envelope ('lsq', with d1..d4 imposed where d4 is, else d1..d3), to record that misfit.  d2, d3 and d4: the
delta-delta gauge.  The errors of d4 are propagated by moving it by -+ its error (statistical, from the w^(3),
the leaf tables and the correction of the kernel table, as instanton/paper.py's d4of) and computing the envelope again
('d4_sigma': those envelopes and the largest shifts of their ends at k = 20 and of the maxima).  In d = 1 the same fits
use the exact d1 to d4 and the exact ratios of k = 8..11; their predictions at k = 12 .. 60 are compared with the exact
ratios.

'ordered': the continuations in inverse powers by the number m of fitted terms, each through the last m known orders,
m = 2 .. kmax - KLOW + 1 (with all the corrections imposed).  The prediction of the next order falls as m grows; the long
continuation is the first whose prediction changes, from m - 1, by less than twice the error propagated into it from
those of the known coefficients (in d = 1, where the series is exact, MLONG terms).  They are tested on the known
orders, by building them without the last one, two or three, and in d = 1 on the exact ratios up to k = KBR.

'band': the band of the figures, the envelope of the six continuations (all the corrections imposed) and of those
in inverse powers with more fitted terms, m = 5 .. mmax: mmax is the number of terms of the long continuation where
the predictions settle and, where they do not, all the known orders allow (kmax - KLOW + 1): 'widest', its largest
width relative to the ratio beyond the last known order, and the order at which it is reached.  In d = 3, 'withheld':
the same band built without the last s = 1, 2, 3 known orders (with the terms that the orders left allow, up to mmax; a
continuation in the factorial form is left out where the form has a pole in its window), and the distance from it of
each ratio left out, relative to the ratio (0: inside).  In d = 1: 'inside_to',
the last order up to which the exact ratios are inside the band from the first order beyond those used, and 'miss',
their largest relative distance from it at the orders up to KBAND where they are outside.
"""
import os
import sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import fits as F  # noqa: E402
import inputs as IN  # noqa: E402

KP = (12, 15, 20, 30, 60)
WINDOWS = (("last2", 2, 1), ("last3", 3, 2), ("last4", 4, 3))
SETS = ("d1", "d1d2", "d1d2d3", "d1d2d3d4")
KLOW = 3            # the first order of the ratios: the longest continuation of 'ordered' goes through KLOW .. kmax
MLONG = 6           # 'ordered' in d = 1: the fitted terms of the long continuation (the rule gives 6 for beta in d = 3)
MWITH = 6           # 'ordered': the test on withheld orders, for m = 2 .. MWITH
KBAND = 80          # 'band' in d = 1: the exact ratios are compared with the band up to this order
KBR = 60            # 'ordered' in d = 1: the deviations from the exact ratios at k = kmax + 1 .. KBR


def fixed(model, ds, B):
    """the imposed coefficients in the form's own terms"""
    if model == "pow":
        return list(ds)
    out = [ds[0]]
    if len(ds) > 1:
        out.append(ds[1] + B * ds[0])
    if len(ds) > 2:
        out.append(ds[2] + (2 * B - 1) * out[1] - B * B * ds[0])
    if len(ds) > 3:
        out.append(ds[3] + 3 * (B - 1) * out[2] - (3 * B * B - 3 * B + 1) * out[1] + B ** 3 * ds[0])
    return out


def fit(rs, ks, model, ds, nfree, B):
    fx = fixed(model, ds, B)
    nf = len(fx)
    rows = [F.terms(k, model, nf + nfree, B)[nf:] for k in ks]
    ys = [rs[k] - 1 - sum(c * t for c, t in zip(fx, F.terms(k, model, nf, B))) for k in ks]
    return fx + F.lstsq(rows, ys)


def envelope(rs, km, ds, B, exact=None):
    """the 3 windows x 2 forms with the corrections ds imposed: {window form: {...}} and the envelope"""
    fits, mx, at = {}, [], {k: [] for k in KP}
    for name, nfree, back in WINDOWS:
        ks = list(range(km - back, km + 1))
        for model in ("pow", "fac"):
            co = fit(rs, ks, model, ds, nfree, B)
            fn = lambda k, m=model, c=co: F.evaluate(k, m, c, B)
            m = F.maximum(fn, km, 3000)
            # the factorial form has poles at k = j - b, j < len(co): the residuals only where it is defined
            kr = [k for k in range(max(1, km - 5), km + 1) if model == "pow" or k + B - len(co) + 1 > 0]
            r = {"coefs": co, "window": [ks[0], ks[-1]], "max": m, "at": {str(k): fn(k) for k in KP},
                 "resid": {str(k): rs[k] - fn(k) for k in kr}}
            if exact:
                r["error_at"] = {str(k): fn(k) / exact[k] - 1 for k in KP}
            fits["%s %s" % (name, model)] = r
            if m:
                mx.append(m)
            for k in KP:
                at[k].append(fn(k))
    env = {"max_k": [min(x[0] for x in mx), max(x[0] for x in mx)] if mx else None,
           "max_r": [min(x[1] for x in mx), max(x[1] for x in mx)] if mx else None, "with_max": len(mx),
           "total": len(fits),
           "at": {str(k): [min(v), max(v)] for k, v in at.items()}}
    if exact:
        env["contains_exact"] = {str(k): min(at[k]) <= exact[k] <= max(at[k]) for k in KP}
        env["worst_error"] = {str(k): max(abs(x / exact[k] - 1) for x in at[k]) for k in KP}
    return fits, env


def d4err(e):
    """the full error of d4: statistical, from the w^(3), from the leaf tables and from the correction of the kernel
    table (as instanton/paper.py's d4of)"""
    return (e["stat"] ** 2 + e["err_w3"] ** 2 + e["leaf"] ** 2 + e["table_err"] ** 2) ** 0.5


def d4_sigma(rs, km, ds, B, err, env):
    """the envelopes with d4 (the last of ds) moved by -+ err, and the largest shifts of their ends from those of env,
    the central envelope, at k = 20 and of the maxima (None where an envelope has no maximum)"""
    out = {"error": err}
    for tag, s in (("minus", -1), ("plus", 1)):
        out[tag] = envelope(rs, km, ds[:-1] + [ds[-1] + s * err], B)[1]
    ts = ("minus", "plus")
    out["shift_at20"] = max(abs(out[t]["at"]["20"][i] - env["at"]["20"][i]) for t in ts for i in (0, 1))
    out["shift_max_r"] = (None if env["max_r"] is None or any(out[t]["max_r"] is None for t in ts) else
                          max(abs(out[t]["max_r"][i] - env["max_r"][i]) for t in ts for i in (0, 1)))
    return out


def lsq(rs, km, ds, B):
    """least squares with two free terms on the last six and the last four known orders, outside the envelope (they
    cannot follow the known ratios): 'end' is the fit minus the known ratio at the last known order"""
    out = {}
    for name, back in (("lsq6", 5), ("lsq4", 3)):
        ks = list(range(km - back, km + 1))
        for model in ("pow", "fac"):
            co = fit(rs, ks, model, ds, 2, B)
            fn = lambda k, m=model, c=co: F.evaluate(k, m, c, B)
            out["%s %s" % (name, model)] = {"coefs": co, "window": [ks[0], ks[-1]], "max": F.maximum(fn, km, 3000),
                                            "resid": {str(k): rs[k] - fn(k) for k in ks}, "end": fn(km) - rs[km]}
    return out


def ordered(rs, km, ds, B, rel=None, exact=None):
    """the continuations in inverse powers by the number m of fitted terms, each through the last m known orders, with
    the corrections ds imposed: 'next', their predictions of the order km + 1; 'change', the change of that from
    m - 1; with rel, the relative errors of the known ratios (d = 3), 'sigma', the error propagated into each
    prediction, and 'm', the first m whose prediction changes by less than twice its sigma ('status' plateau; if there
    is none, m is None and status 'none'); without rel (d = 1), m = MLONG ('fixed').  For that m: 'coefs', the values
    'at' the orders KP and the maximum.  'withheld': the continuations built without the last s = 1, 2, 3 known
    orders, minus the known ratios at the orders left out.  With the exact ratios: for each m, 'range', the least and
    the largest of continuation/exact - 1 at k = km + 1 .. KBR, 'above_to', the last order up to which it is above
    them from km + 1 on (0: at none), and 'below', whether it is below at every order; 'by_m', the coefficients for
    m = 2 .. MLONG."""
    M = km - KLOW + 1
    ev = lambda c, k: F.evaluate(k, "pow", c, B)
    build = lambda r, K, m: fit(r, list(range(K - m + 1, K + 1)), "pow", ds, m, B)
    co = {m: build(rs, km, m) for m in range(2, M + 1)}
    nxt = {m: ev(c, km + 1) for m, c in co.items()}
    out = {"next": {str(m): v for m, v in nxt.items()},
           "change": {str(m): abs(nxt[m] - nxt[m - 1]) for m in range(3, M + 1)}}
    if rel is None:
        out["m"], out["status"] = MLONG, "fixed"
    else:
        sig = {}
        for m in range(2, M + 1):
            var = 0.0
            for k in range(km - m + 1, km + 1):
                r2 = dict(rs)
                r2[k] = rs[k] * (1 + rel[k])
                var += (ev(build(r2, km, m), km + 1) - nxt[m]) ** 2
            sig[m] = var ** 0.5
        out["sigma"] = {str(m): v for m, v in sig.items()}
        ms = [m for m in range(3, M + 1) if abs(nxt[m] - nxt[m - 1]) <= 2 * sig[m]]
        out["m"], out["status"] = (ms[0], "plateau") if ms else (None, "none")
        out["by_m"] = {str(m): c for m, c in co.items()}
    # the largest number of fitted terms of the continuations of the band: where the predictions settle, that of the
    # long continuation; where they do not, all that the known orders allow
    out["mmax"] = out["m"] if out["m"] else M
    if out["m"]:
        c = co[out["m"]]
        fn = lambda k: ev(c, k)
        out.update({"coefs": c, "at": {str(k): fn(k) for k in KP}, "max": F.maximum(fn, km, 3000)})
    out["withheld"] = {}
    for s in (1, 2, 3):
        K = km - s
        out["withheld"][str(s)] = {str(m): [ev(build(rs, K, m), k) - rs[k] for k in range(K + 1, km + 1)]
                                   for m in range(2, min(K - KLOW + 1, MWITH) + 1)}
    if exact:
        ks, dev = list(range(km + 1, KBR + 1)), {}
        for m, c in co.items():
            x = [ev(c, k) / exact[k] - 1 for k in ks]
            above = 0
            for k, v in zip(ks, x):
                if v <= 0:
                    break
                above = k
            dev[str(m)] = {"range": [min(x), max(x)], "above_to": above, "below": all(v < 0 for v in x), "next": x[0]}
        out["exact"] = dev
        out["by_m"] = {str(m): c for m, c in co.items() if m <= MLONG}
    return out


def band_curves(rs, km, ds, B, mmax):
    """the continuations of the band built on the ratios up to km: the six of WINDOWS x forms and those in inverse
    powers with m = 5 .. mmax terms through the last m orders (as many as the orders from KLOW on allow); those in
    the factorial form whose window meets a pole of the form are left out (their number is returned)"""
    cs, left = [], 0
    for _, nfree, back in WINDOWS:
        for model in ("pow", "fac"):
            try:
                co = fit(rs, list(range(km - back, km + 1)), model, ds, nfree, B)
            except ZeroDivisionError:
                left += 1
                continue
            cs.append(lambda k, m=model, c=co: F.evaluate(k, m, c, B))
    for m in range(5, min(mmax, km - KLOW + 1) + 1):
        co = fit(rs, list(range(km - m + 1, km + 1)), "pow", ds, m, B)
        cs.append(lambda k, c=co: F.evaluate(k, "pow", c, B))
    return cs, left


def band(rs, km, ds, B, mmax, exact=None):
    cs, _ = band_curves(rs, km, ds, B, mmax)
    best, k = (0.0, float(km)), float(km)
    while k < 2000:
        v = [c(k) for c in cs]
        best = max(best, ((max(v) - min(v)) / min(v), k))
        k *= 1.002
    out = {"widest": list(best)}

    def dist(curves, k, r):
        v = [c(k) for c in curves]
        return max(min(v) - r, r - max(v), 0.0) / r

    if exact:
        inside, miss, run = km, (0.0, km), True
        for k in range(km + 1, KBAND + 1):
            d = dist(cs, k, exact[k])
            if d > miss[0]:
                miss = (d, k)
            if d == 0 and run:
                inside = k
            elif d > 0:
                run = False
        out.update({"inside_to": inside, "miss": list(miss)})
    else:
        out["withheld"] = {}
        for s in (1, 2, 3):
            K = km - s
            sub = {k: v for k, v in rs.items() if k <= K}
            c2, left = band_curves(sub, K, ds, B, mmax)
            out["withheld"][str(s)] = {"distance": [dist(c2, k, rs[k]) for k in range(K + 1, km + 1)], "left_out": left}
    return out


def compute(d2path=None, d3path=None, d4path=None):
    d2 = IN.load_json(d2path or IN.generated_path("d2-d3.json"))["d2"]
    d3 = IN.load_json(d3path or IN.data_path("d3-leaf-d3.json"))["N"]
    d4 = IN.load_json(d4path or IN.data_path("d4-d3.json"))["d4"]
    coef = IN.coefficients()
    out = {"d3": {}, "d1": {}}
    for f in F.FUNCS:
        for N in F.NS:
            B = F.b_of(f, N)
            rows = F.LO.ratios(coef, f, N)
            rs = {k: r for k, _, _, _, r in rows}
            rel = {k: abs(e / v) if v else 0.0 for k, v, e, _, _ in rows}
            km = max(rs)
            e = d2[str(N)][f + "_paper"]
            d3v = d3[str(N)]["dd"]["d3"][f]["value"]
            d2v = e["dd"][0]
            ds = {"d1": [e["d1"]], "d1d2": [e["d1"], d2v], "d1d2d3": [e["d1"], d2v, d3v],
                  "d1d2d3d4": [e["d1"], d2v, d3v, d4[f]["dd"][N]["value"]]}
            rec = {"b": B, "kmax": km, "d": ds[SETS[len(ds) - 1]], "ratios": {str(k): rs[k] for k in sorted(rs)}}
            for s in SETS[:len(ds)]:
                rec[s] = dict(zip(("fits", "envelope"), envelope(rs, km, ds[s], B)))
            rec["lsq"] = lsq(rs, km, ds[SETS[len(ds) - 1]], B)
            rec["ordered"] = ordered(rs, km, ds[SETS[len(ds) - 1]], B, rel)
            # the leading estimate of the next order: its predicted coefficient is the predicted ratio times this
            rec["ordered"]["estimate"] = F.LO.asymptotic(km + 1, f, N)
            rec["band"] = band(rs, km, ds[SETS[len(ds) - 1]], B, rec["ordered"]["mmax"])
            if "d1d2d3d4" in ds:
                rec["d4_sigma"] = d4_sigma(rs, km, ds["d1d2d3d4"], B, d4err(d4[f]["dd"][N]),
                                           rec["d1d2d3d4"]["envelope"])
            out["d3"]["%s N=%d" % (f, N)] = rec
    ex = IN.exact_d1()
    for N in F.NS_D1:
        er = F.exact_ratios_d1(N, ex)
        for f in F.FUNCS:
            rs, d1x, d2x, B = er[f]
            d3x = float(ex["N"][str(N)][f + "_paper"]["d3"]["value"])
            d4x = float(ex["N"][str(N)][f + "_paper"]["d4"]["value"])
            ds = {"d1": [d1x], "d1d2": [d1x, d2x], "d1d2d3": [d1x, d2x, d3x], "d1d2d3d4": [d1x, d2x, d3x, d4x]}
            rec = {"b": B, "kmax": 11, "d": ds["d1d2d3d4"]}
            for s in SETS:
                rec[s] = dict(zip(("fits", "envelope"), envelope(rs, 11, ds[s], B, rs)))
            rec["ordered"] = ordered(rs, 11, ds["d1d2d3d4"], B, None, rs)
            rec["band"] = band(rs, 11, ds["d1d2d3d4"], B, MLONG, rs)
            out["d1"]["%s N=%d" % (f, N)] = rec
    return out


def summary(res):
    L = ["d = 3: the continued ratios, envelope of %d windows x 2 forms: maxima (k range, ratio range, fits with a "
         "maximum of %d) and r(20)" % (len(WINDOWS), 2 * len(WINDOWS))]
    rng = lambda x, f: "-" if x is None else ("%s-%s" % (f, f)) % tuple(x)
    for key, rec in res["d3"].items():
        L.append("%-13s kmax %2d  %s" % (key, rec["kmax"], " ".join("d%d %+.6g" % (j + 1, x) for j, x in enumerate(rec["d"]))))
        for s in [s for s in SETS if s in rec]:
            e = rec[s]["envelope"]
            L.append("    %-7s max at k %-11s r %-13s (%d/%d)  r(20) %s" % (s, rng(e["max_k"], "%.1f"), rng(e["max_r"], "%.3f"),
                                                                        e["with_max"], e["total"], rng(e["at"]["20"], "%.3f")))
        if "d4_sigma" in rec:
            x, w = rec["d4_sigma"], rec["d1d2d3d4"]["envelope"]["at"]["20"]
            L.append("    d4 -+ %.0f: r(20) moves by up to %.1e (%.0f%% of the width of the envelope), the maxima by %s"
                     % (x["error"], x["shift_at20"], 100 * x["shift_at20"] / (w[1] - w[0]),
                        "-" if x["shift_max_r"] is None else "%.1e" % x["shift_max_r"]))
    L.append("")
    L.append("d = 1 calibration (exact series, last known order 11, exact corrections imposed): worst |predicted/exact - 1| of "
             "the %d fits at k = %s; envelope contains the exact value" % (2 * len(WINDOWS), ", ".join(map(str, KP))))
    for key, rec in res["d1"].items():
        L.append("%-13s %s" % (key, " | ".join("%s %s %s" % (s, " ".join("%.0e" % rec[s]["envelope"]["worst_error"][str(k)]
                                                                         for k in KP),
                                                           "".join("y" if rec[s]["envelope"]["contains_exact"][str(k)] else "n"
                                                                   for k in KP)) for s in SETS)))
    L.append("")
    L.append("the continuations in inverse powers by the number m of fitted terms: prediction of the next order for m = 2 .. , "
             "the long one (m, status), built without the last order minus the known ratio (m = 2, 3, ...)")
    for key, rec in res["d3"].items():
        o = rec["ordered"]
        L.append("%-13s next %s | m %s (%s) | withheld %s" % (
            key, " ".join("%.5f" % o["next"][m] for m in sorted(o["next"], key=int)), o["m"], o["status"],
            " ".join("%+.5f" % v[0] for _, v in sorted(o["withheld"]["1"].items(), key=lambda x: int(x[0])))))
    L.append("")
    L.append("the band (six continuations and the long one): widest (per cent of the ratio, at k); built without the last 1, 2, 3 "
             "orders, relative distance of the ratios left out (1e-4)")
    for key, rec in res["d3"].items():
        b = rec["band"]
        L.append("%-13s %.2f%% at %.1f | %s" % (key, 100 * b["widest"][0], b["widest"][1], " | ".join(
            "s=%s: %s%s" % (s, " ".join("%.1f" % (1e4 * x) for x in v["distance"]), " (%d left out)" % v["left_out"] if v["left_out"] else "")
            for s, v in sorted(b["withheld"].items()))))
    L.append("d = 1: widest; exact inside up to k; largest relative miss up to k = %d (at k)" % KBAND)
    for key, rec in res["d1"].items():
        b = rec["band"]
        L.append("%-13s %.2f%% at %.1f | inside to %d | miss %.1e (%d)" % (key, 100 * b["widest"][0], b["widest"][1], b["inside_to"],
                                                                         b["miss"][0], b["miss"][1]))
    L.append("")
    L.append("d = 1: continuation/exact - 1 at k = 12 .. %d for m = 2 .. %d (least, largest; above the exact ratios up to k)"
             % (KBR, MLONG))
    for key, rec in res["d1"].items():
        o = rec["ordered"]["exact"]
        L.append("%-13s %s" % (key, " | ".join("m=%s %+.1e %+.1e (%d)" % (m, o[m]["range"][0], o[m]["range"][1], o[m]["above_to"])
                                              for m in sorted(o, key=int) if int(m) <= MLONG)))
    return "\n".join(L) + "\n"


def main(argv):
    opt = lambda name, default=None: argv[argv.index(name) + 1] if name in argv else default
    res = compute(opt("--d2"), opt("--d3"), opt("--d4"))
    sys.stdout.write(summary(res))
    IN.write_json(opt("--json", IN.generated_path("refit-d3.json")), res)


if __name__ == "__main__":
    main(sys.argv[1:])
